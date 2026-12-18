# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# SPDX-License-Identifier: Apache-2.0
#
# Production-grade Atlas A2 (Ascend 910B) Scale-Out MegaMoE for DeepSeek-V4-Flash (W8A8_DYNAMIC).
#
# Supports two Scale-Out execution backends under a unified API:
#   1. `hccl_roce` (Recommended for general multi-node RoCE clusters, 2x4 / 2x8 / 4x8 / Nx8):
#        - Scale-Up (intra-node HCCS): single fused W8A8 `mega_moe` call (1 expert weight read)
#        - Scale-Out: 2 `dist.all_to_all_single` calls for BF16/INT8 (4 for mixed_crest)
#          over standard HCCL rail groups with single-packet framing `[payload | scale | ids | probs]`
#        - Wire compression modes: `"bf16"`, `"int8"` (2x RoCE compression), `"mixed_crest"`
#          (static Top-alpha Crest-factor BF16 outlier protection + INT8 bulk)
#        - Zero CPU shape reads with equal batches or a common scheduler-selected bucket
#        - Overlapped W8A8 Shared Expert on a dedicated NPU stream (only on local B tokens)
#   2. `fused_rdma` (Full-fused Ascend C A2 Scale-Out kernel via AIV Direct RDMA / Path B):
#        - Uses `tier2_f8f8:d=<D>:s=<S>:rdma` or `tier2_84f8:d=<D>:s=<S>:rdma`
#        - Supports runtime `serverRankSize` (`:s=<S>`) and in-kernel `IndependentShared`
# -----------------------------------------------------------------------------------------------------------
from dataclasses import dataclass
import math
from typing import Dict, List, Optional, Tuple

import torch
import torch.distributed as dist
import torch.nn.functional as F
import torch_npu

from .mega_moe import SymmBuffer, get_symm_buffer_for_mega_moe, mega_moe


@dataclass
class ScaleOutTopology:
    """Hierarchical Scale-Up (intra-node HCCS) x Scale-Out (cross-node RoCE) process groups."""

    rank: int
    world_size: int
    domain_size: int
    num_domains: int
    my_dom: int
    my_lane: int
    ep_group: dist.ProcessGroup
    dom_group: dist.ProcessGroup
    rail_group: dist.ProcessGroup

    @classmethod
    def build(
        cls,
        ep_group: Optional[dist.ProcessGroup] = None,
        domain_size: int = 8,
        warmup: bool = True,
    ) -> "ScaleOutTopology":
        """Create intra-domain (Scale-Up) and cross-domain rail (Scale-Out) HCCL groups."""
        if ep_group is None:
            ep_group = dist.group.WORLD
        rank = dist.get_rank(group=ep_group)
        world_size = dist.get_world_size(group=ep_group)
        if domain_size <= 0 or world_size % domain_size != 0:
            raise ValueError(
                f"world_size ({world_size}) must be divisible by domain_size ({domain_size})."
            )
        num_domains = world_size // domain_size
        my_dom = rank // domain_size
        my_lane = rank % domain_size

        # new_group takes WORLD ranks, whereas rank/my_dom above are EP-local.
        # Local synchronization lets an EP subgroup initialize independently of
        # other pipeline/replica groups. Its members must still call build in
        # the same order, outside graph capture.
        ep_ranks = dist.get_process_group_ranks(ep_group)
        backend = dist.get_backend(ep_group)
        dom_groups = [
            dist.new_group(
                ranks=ep_ranks[d * domain_size : (d + 1) * domain_size],
                backend=backend,
                use_local_synchronization=True,
            )
            for d in range(num_domains)
        ]
        rail_groups = [
            dist.new_group(
                ranks=[ep_ranks[d * domain_size + lane] for d in range(num_domains)],
                backend=backend,
                use_local_synchronization=True,
            )
            for lane in range(domain_size)
        ]
        dom_group = dom_groups[my_dom]
        rail_group = rail_groups[my_lane]

        if warmup:
            # Ensure HCCL comm handles are initialized before SymmBuffer creation
            probe = torch.ones(1, device="npu")
            dist.all_reduce(probe, group=ep_group)
            dist.all_reduce(probe, group=dom_group)
            if num_domains > 1:
                dist.all_reduce(probe, group=rail_group)
            torch.npu.synchronize()

        return cls(
            rank=rank,
            world_size=world_size,
            domain_size=domain_size,
            num_domains=num_domains,
            my_dom=my_dom,
            my_lane=my_lane,
            ep_group=ep_group,
            dom_group=dom_group,
            rail_group=rail_group,
        )


@dataclass
class LocalFallbackConfig:
    """Optional zero-CPU-sync tail-expert local fallback to further reduce Scale-Out RoCE traffic.

    Disabled by default (`enabled=False`) to preserve 100% exact native Top-K routing.
    When enabled:
      - The top `protect_topk` experts (e.g., Top-2) are NEVER modified regardless of locality.
      - For remaining tail slots (rank >= protect_topk) that target a remote domain with
        weight < `prob_thresh`, if full `router_logits` are provided and the gap to the best
        unselected local expert is < `logit_gap_thresh`, the slot is redirected to that local
        expert; otherwise if `drop_tail_without_logits` is True, the weak remote tail is masked
        out (`-1`) and local weights are renormalized.
    """

    enabled: bool = False
    protect_topk: int = 2
    prob_thresh: float = 0.08
    logit_gap_thresh: float = 0.5
    drop_tail_without_logits: bool = False


class DSV4ScaleOutMegaMoe:
    """Atlas A2 Scale-Out MegaMoE operator for DeepSeek-V4-Flash (W8A8_DYNAMIC + Shared Expert).

    Parameters
    ----------
    topology : ScaleOutTopology
        Hierarchical intra-node (`dom_group`) and cross-node (`rail_group`) topology.
    num_experts : int
        Total logical routed experts across all EP ranks (256 for DS-V4-Flash).
    top_k : int
        Number of routed experts per token (6 for DS-V4-Flash).
    hidden_size : int
        Model hidden dimension H (4096 for DS-V4-Flash).
    intermediate_size : int
        Per-expert SwiGLU intermediate dimension I (2048 for DS-V4-Flash).
    max_tokens_per_rank : int
        Maximum local token batch size B per single chunk call (larger inputs auto-chunk).
    backend : str
        `"hccl_roce"` (standard HCCL over RoCE/RDMA cross-node + intra-node MegaMoe) or
        `"fused_rdma"` (full-fused Ascend C A2 Path B / AIV RDMA kernel).
    wire_mode : str
        Cross-node compression mode:
          - For `"hccl_roce"`: `"bf16"` | `"int8"` (2x compress) | `"mixed_crest"` (Top-alpha BF16 + INT8)
          - For `"fused_rdma"`: `"f8f8"` (native INT8) | `"84f8"` (INT8 + rot-INT4) | `"bf16"`
    outlier_ratio : float
        Fraction of highest Crest-factor tokens protected in full BF16 when `wire_mode="mixed_crest"`.
    activation : str
        MoE activation function (`"swiglu"` for DS-V4-Flash).
    activation_clamp : float
        SwiGLU clamp limit (`10.0` for DS-V4-Flash).
    fallback_cfg : Optional[LocalFallbackConfig]
        Optional locality-aware tail-expert fallback configuration (disabled by default).
    """

    def __init__(
        self,
        topology: ScaleOutTopology,
        num_experts: int = 256,
        top_k: int = 6,
        hidden_size: int = 4096,
        intermediate_size: int = 2048,
        max_tokens_per_rank: int = 512,
        backend: str = "hccl_roce",
        wire_mode: str = "int8",
        outlier_ratio: float = 0.10,
        activation: str = "swiglu",
        activation_clamp: float = 10.0,
        fallback_cfg: Optional[LocalFallbackConfig] = None,
        server_rank_size: Optional[int] = None,
        cross_domain_factor: int = 1,
    ):
        if backend not in ("hccl_roce", "fused_rdma"):
            raise ValueError(f"Unsupported backend {backend!r}; expected 'hccl_roce' or 'fused_rdma'.")
        if num_experts % topology.world_size != 0:
            raise ValueError(f"num_experts ({num_experts}) must be divisible by world_size ({topology.world_size}).")

        self.topo = topology
        self.num_experts = num_experts
        self.top_k = top_k
        self.hidden_size = hidden_size
        self.intermediate_size = intermediate_size
        self.max_chunk = max_tokens_per_rank
        self.backend = backend
        self.wire_mode = wire_mode
        self.outlier_ratio = float(outlier_ratio)
        self.activation = activation
        self.activation_clamp = float(activation_clamp)
        self.fallback_cfg = fallback_cfg or LocalFallbackConfig(enabled=False)

        self.experts_per_dom = num_experts // topology.num_domains
        self.experts_per_rank = num_experts // topology.world_size
        self.shared_stream = torch.npu.Stream()
        self._buf_cache: Dict[Tuple[int, str], Dict[str, torch.Tensor]] = {}

        # Allocate SymmBuffer for the chosen Scale-Out backend
        self.sym_dom: Optional[SymmBuffer] = None
        self.sym_fused: Optional[SymmBuffer] = None

        if backend == "hccl_roce":
            if wire_mode not in ("bf16", "int8", "mixed_crest"):
                raise ValueError(
                    f"Unsupported wire_mode {wire_mode!r} for 'hccl_roce'; "
                    "expected 'bf16', 'int8', or 'mixed_crest'."
                )
            max_pool_tokens = topology.num_domains * max_tokens_per_rank
            self.sym_dom = get_symm_buffer_for_mega_moe(
                topology.dom_group,
                self.experts_per_dom,
                max_pool_tokens,
                top_k,
                hidden_size,
                intermediate_size,
                max_recv_token_num=max_pool_tokens * topology.domain_size * top_k,
                dispatch_quant_mode=2,
                dispatch_quant_out_dtype=torch.int8,
                comm_alg="",
            )
        else:
            if wire_mode not in ("f8f8", "84f8", "bf16"):
                raise ValueError(
                    f"Unsupported wire_mode {wire_mode!r} for 'fused_rdma'; "
                    "expected 'f8f8', '84f8', or 'bf16'."
                )
            alg_prefix = {"f8f8": "tier2_f8f8", "84f8": "tier2_84f8", "bf16": "tier2_bf16"}[wire_mode]
            eff_server_rank_size = topology.domain_size if server_rank_size is None else int(server_rank_size)
            # Explicit :d=<D>:s=<S>:f=<F>:rdma ensures runtime serverRankSize works for 2x4, 2x8, 4x8, and 1x8 sim.
            self.fused_comm_alg = (
                f"{alg_prefix}:d={topology.domain_size}:s={eff_server_rank_size}:f={int(cross_domain_factor)}:rdma"
            )
            self.sym_fused = get_symm_buffer_for_mega_moe(
                topology.ep_group,
                num_experts,
                max_tokens_per_rank,
                top_k,
                hidden_size,
                intermediate_size,
                max_recv_token_num=max_tokens_per_rank * topology.world_size * top_k,
                dispatch_quant_mode=2,
                dispatch_quant_out_dtype=torch.int8,
                comm_alg=self.fused_comm_alg,
            )

    # ------------------------------------------------------------------
    # Static-shape buffer cache (zero allocations during steady-state)
    # ------------------------------------------------------------------
    def _get_hccl_buffers(self, b: int) -> Dict[str, torch.Tensor]:
        key = (b, self.wire_mode)
        cached = self._buf_cache.get(key)
        if cached is not None:
            return cached

        H = self.hidden_size
        K = self.top_k
        N = self.topo.num_domains
        meta_bytes = 2 * K * 4  # [ids (4*K B) | probs (4*K B)]

        if self.wire_mode == "bf16":
            disp_pay_bytes = H * 2
            comb_row_bytes = H * 2
            b_hi = 0
        else:
            # Both "int8" and "mixed_crest" carry [x_i8 (H B) | scale_f32 (4 B)] in the bulk packet
            disp_pay_bytes = H + 4
            comb_row_bytes = H + 4
            b_hi = max(1, math.ceil(b * self.outlier_ratio)) if self.wire_mode == "mixed_crest" else 0

        disp_row_bytes = disp_pay_bytes + meta_bytes
        bufs: Dict[str, torch.Tensor] = {
            "disp_s": torch.zeros((N, b, disp_row_bytes), dtype=torch.uint8, device="npu"),
            "disp_r": torch.empty((N, b, disp_row_bytes), dtype=torch.uint8, device="npu"),
            "comb_s": torch.zeros((N, b, comb_row_bytes), dtype=torch.uint8, device="npu"),
            "comb_r": torch.empty((N, b, comb_row_bytes), dtype=torch.uint8, device="npu"),
        }
        if b_hi > 0:
            # Static outlier overlay packet: [row_idx_i32 (4B) | x_bf16 (2*H B)]
            hi_row_bytes = 4 + H * 2
            bufs["disp_hi_s"] = torch.zeros((N, b_hi, hi_row_bytes), dtype=torch.uint8, device="npu")
            bufs["disp_hi_r"] = torch.empty((N, b_hi, hi_row_bytes), dtype=torch.uint8, device="npu")
            bufs["comb_hi_s"] = torch.zeros((N, b_hi, hi_row_bytes), dtype=torch.uint8, device="npu")
            bufs["comb_hi_r"] = torch.empty((N, b_hi, hi_row_bytes), dtype=torch.uint8, device="npu")

        bufs["disp_pay_bytes"] = disp_pay_bytes  # type: ignore[assignment]
        bufs["b_hi"] = b_hi  # type: ignore[assignment]
        self._buf_cache[key] = bufs
        return bufs

    # ------------------------------------------------------------------
    # Optional Locality-Aware Tail-Expert Fallback (Zero CPU Sync)
    # ------------------------------------------------------------------
    def _apply_local_fallback(
        self,
        ids: torch.Tensor,
        probs: torch.Tensor,
        router_logits: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        cfg = self.fallback_cfg
        if not cfg.enabled or self.topo.num_domains <= 1:
            return ids, probs

        my_dom = self.topo.my_dom
        e_dom = self.experts_per_dom
        loc_lo = my_dom * e_dom
        loc_hi = loc_lo + e_dom

        # Sort slots by descending prob so Top-`protect_topk` are guaranteed protected
        order = torch.argsort(probs, dim=-1, descending=True)
        sorted_ids = torch.gather(ids, 1, order)
        sorted_probs = torch.gather(probs, 1, order)

        k_idx = torch.arange(self.top_k, device=ids.device).unsqueeze(0)
        is_tail = k_idx >= cfg.protect_topk
        is_remote = (sorted_ids >= 0) & ((sorted_ids < loc_lo) | (sorted_ids >= loc_hi))
        cand_mask = is_tail & is_remote & (sorted_probs < cfg.prob_thresh)

        if router_logits is not None:
            # Find best unselected local expert per token
            b = ids.size(0)
            local_logits = router_logits[:, loc_lo:loc_hi].float().clone()
            # Mask out already-selected local experts
            sel_local_mask = (sorted_ids >= loc_lo) & (sorted_ids < loc_hi)
            sel_local_idx = torch.where(sel_local_mask, sorted_ids - loc_lo, torch.zeros_like(sorted_ids))
            neg_inf = torch.full_like(sorted_probs, -1e9, dtype=torch.float32)
            local_logits.scatter_(1, sel_local_idx.long(), torch.where(sel_local_mask, neg_inf, local_logits.gather(1, sel_local_idx.long())))
            alt_vals, alt_local_rel = local_logits.topk(self.top_k, dim=-1)
            alt_global_ids = (alt_local_rel + loc_lo).to(torch.int32)

            safe_ids = sorted_ids.clamp(min=0).long()
            rem_logits = torch.gather(router_logits.float(), 1, safe_ids)
            gap_ok = (rem_logits - alt_vals) < cfg.logit_gap_thresh
            replace_mask = cand_mask & gap_ok
            new_ids = torch.where(replace_mask, alt_global_ids, sorted_ids)
            return new_ids, sorted_probs

        if cfg.drop_tail_without_logits:
            new_ids = torch.where(cand_mask, torch.full_like(sorted_ids, -1), sorted_ids)
            new_probs = torch.where(cand_mask, torch.zeros_like(sorted_probs), sorted_probs)
            # Renormalize to preserve total routing weight mass
            orig_sum = sorted_probs.sum(dim=-1, keepdim=True).clamp(min=1e-6)
            new_sum = new_probs.sum(dim=-1, keepdim=True).clamp(min=1e-6)
            new_probs = new_probs * (orig_sum / new_sum)
            return new_ids, new_probs

        return ids, probs

    # ------------------------------------------------------------------
    # Crest-Factor Outlier Selection (Zero CPU Sync, Static Shape)
    # ------------------------------------------------------------------
    @staticmethod
    def _select_crest_outliers(x_bf16: torch.Tensor, b_hi: int) -> Tuple[torch.Tensor, torch.Tensor]:
        """Select the `b_hi` rows with highest Crest factor = max(|x|) / RMS(x)."""
        xf = x_bf16.float()
        max_abs = xf.abs().amax(dim=-1)
        rms = torch.sqrt(xf.square().mean(dim=-1) + 1e-8)
        crest = max_abs / rms
        _, hi_idx = torch.topk(crest, k=b_hi, dim=0, largest=True, sorted=False)
        return hi_idx.to(torch.int32), x_bf16.index_select(0, hi_idx)

    # ------------------------------------------------------------------
    # Standalone W8A8 Shared Expert (overlapped with Scale-Out RoCE)
    # ------------------------------------------------------------------
    def _shared_ffn_w8a8(
        self,
        x_bf16: torch.Tensor,
        shared_w1: torch.Tensor,
        shared_w2: torch.Tensor,
        shared_s1: torch.Tensor,
        shared_s2: torch.Tensor,
    ) -> torch.Tensor:
        x_q, x_sc = torch_npu.npu_dynamic_quant(x_bf16)
        mm1 = torch_npu.npu_quant_matmul(x_q, shared_w1, shared_s1, pertoken_scale=x_sc, output_dtype=torch.bfloat16)
        gate, up = mm1.chunk(2, dim=-1)
        if self.activation_clamp < 1e30:
            gate = gate.clamp(-self.activation_clamp, self.activation_clamp)
            up = up.clamp(-self.activation_clamp, self.activation_clamp)
        act = (F.silu(gate.float()) * up.float()).to(torch.bfloat16)
        act_q, act_sc = torch_npu.npu_dynamic_quant(act)
        return torch_npu.npu_quant_matmul(act_q, shared_w2, shared_s2, pertoken_scale=act_sc, output_dtype=torch.bfloat16)

    # ------------------------------------------------------------------
    # Core Chunk Forward: Backend A (HCCL-over-RoCE Scale-Out)
    # ------------------------------------------------------------------
    def _forward_chunk_hccl_roce(
        self,
        x_c: torch.Tensor,
        ids_c: torch.Tensor,
        probs_c: torch.Tensor,
        w1_list: List[torch.Tensor],
        w2_list: List[torch.Tensor],
        s1_list: List[torch.Tensor],
        s2_list: List[torch.Tensor],
        shared_weights: Optional[Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]] = None,
    ) -> torch.Tensor:
        b = x_c.size(0)
        H = self.hidden_size
        K = self.top_k
        N = self.topo.num_domains
        my_dom = self.topo.my_dom
        e_dom = self.experts_per_dom

        # Launch local W8A8 Shared Expert asynchronously on dedicated stream (only B local tokens!)
        y_shared: Optional[torch.Tensor] = None
        if shared_weights is not None:
            cur_stream = torch.npu.current_stream()
            self.shared_stream.wait_stream(cur_stream)
            with torch.npu.stream(self.shared_stream):
                y_shared = self._shared_ffn_w8a8(x_c, *shared_weights)

        # Single-domain fast path (no Scale-Out traffic needed)
        if N == 1:
            y_out, _ = mega_moe(
                x_c,
                ids_c,
                probs_c,
                w1_list,
                w2_list,
                self.sym_dom,
                l1_weights_sf=s1_list,
                l2_weights_sf=s2_list,
                activation=self.activation,
                activation_clamp=self.activation_clamp,
            )
            if y_shared is not None:
                torch.npu.current_stream().wait_stream(self.shared_stream)
                y_out = (y_out.float() + y_shared.float()).to(torch.bfloat16)
            return y_out

        bufs = self._get_hccl_buffers(b)
        disp_s = bufs["disp_s"]
        disp_r = bufs["disp_r"]
        comb_s = bufs["comb_s"]
        comb_r = bufs["comb_r"]
        disp_pay_bytes = int(bufs["disp_pay_bytes"])  # type: ignore[arg-type]
        b_hi = int(bufs["b_hi"])  # type: ignore[arg-type]
        id_bytes = K * 4

        # 1) Pre-encode local x once (shared across all N-1 remote domains)
        if self.wire_mode == "bf16":
            x_pay_u8 = x_c.view(torch.uint8).view(b, H * 2)
        else:
            xq, xsc = torch_npu.npu_dynamic_quant(x_c)
            x_pay_u8 = torch.cat(
                [xq.view(torch.uint8).view(b, H), xsc.view(torch.uint8).view(b, 4)],
                dim=1,
            )

        # 2) Vectorized domain split & single-packet packing for all N domains
        valid = ids_c >= 0
        dom_of_id = ids_c // e_dom
        loc_mask = valid & (dom_of_id == my_dom)
        loc_e = torch.where(loc_mask, ids_c - my_dom * e_dom, torch.full_like(ids_c, -1))
        loc_p = torch.where(loc_mask, probs_c, torch.zeros_like(probs_c))

        for d in range(N):
            if d == my_dom:
                continue
            rem_mask = valid & (dom_of_id == d)
            rem_e = torch.where(rem_mask, ids_c - d * e_dom, torch.full_like(ids_c, -1))
            rem_p = torch.where(rem_mask, probs_c, torch.zeros_like(probs_c))
            dst = disp_s[d]
            dst[:, :disp_pay_bytes].copy_(x_pay_u8)
            dst[:, disp_pay_bytes : disp_pay_bytes + id_bytes].copy_(rem_e.view(torch.uint8).view(b, id_bytes))
            dst[:, disp_pay_bytes + id_bytes :].copy_(rem_p.view(torch.uint8).view(b, id_bytes))

        # Optional Crest-factor BF16 outlier overlay (static shape, zero CPU sync)
        if b_hi > 0:
            hi_idx, hi_x = self._select_crest_outliers(x_c, b_hi)
            hi_pack = torch.cat(
                [hi_idx.view(torch.uint8).view(b_hi, 4), hi_x.view(torch.uint8).view(b_hi, H * 2)],
                dim=1,
            )
            disp_hi_s = bufs["disp_hi_s"]
            disp_hi_r = bufs["disp_hi_r"]
            for d in range(N):
                if d != my_dom:
                    disp_hi_s[d].copy_(hi_pack)

        # 3) HCCL Call #1 (Scale-Out RoCE Dispatch across all N nodes)
        dist.all_to_all_single(disp_r, disp_s, group=self.topo.rail_group)
        if b_hi > 0:
            dist.all_to_all_single(disp_hi_r, disp_hi_s, group=self.topo.rail_group)

        # 4) Unpack received remote domains and assemble single intra-domain pool [N * B, H]
        pool_x_parts = [x_c]
        pool_e_parts = [loc_e]
        pool_p_parts = [loc_p]
        remote_doms = [d for d in range(N) if d != my_dom]

        for d in remote_doms:
            src = disp_r[d]
            if self.wire_mode == "bf16":
                rx = src[:, : H * 2].contiguous().view(torch.bfloat16).view(b, H)
            else:
                rx_q = src[:, :H].contiguous().view(torch.int8)
                rx_sc = src[:, H : H + 4].contiguous().view(torch.float32).view(b, 1)
                rx = (rx_q.to(torch.float32) * rx_sc).to(torch.bfloat16)
                if b_hi > 0:
                    hi_src = disp_hi_r[d]
                    r_hi_idx = hi_src[:, :4].contiguous().view(torch.int32).view(b_hi).long()
                    r_hi_x = hi_src[:, 4:].contiguous().view(torch.bfloat16).view(b_hi, H)
                    rx.index_copy_(0, r_hi_idx, r_hi_x)
            r_ids = src[:, disp_pay_bytes : disp_pay_bytes + id_bytes].contiguous().view(torch.int32).view(b, K)
            r_probs = src[:, disp_pay_bytes + id_bytes :].contiguous().view(torch.float32).view(b, K)
            pool_x_parts.append(rx)
            pool_e_parts.append(r_ids)
            pool_p_parts.append(r_probs)

        # 5) Single Intra-Domain Scale-Up W8A8 MegaMoe Call (reads expert weights ONCE!)
        pool_y, _ = mega_moe(
            torch.cat(pool_x_parts, dim=0),
            torch.cat(pool_e_parts, dim=0),
            torch.cat(pool_p_parts, dim=0),
            w1_list,
            w2_list,
            self.sym_dom,
            l1_weights_sf=s1_list,
            l2_weights_sf=s2_list,
            activation=self.activation,
            activation_clamp=self.activation_clamp,
        )

        # 6) Pack remote proxy outputs for HCCL Call #2 (Scale-Out RoCE Combine)
        if b_hi > 0:
            comb_hi_s = bufs["comb_hi_s"]
            comb_hi_r = bufs["comb_hi_r"]

        for slot_i, d in enumerate(remote_doms):
            y_proxy = pool_y[(slot_i + 1) * b : (slot_i + 2) * b]
            cdst = comb_s[d]
            if self.wire_mode == "bf16":
                cdst[:, : H * 2].copy_(y_proxy.view(torch.uint8).view(b, H * 2))
            else:
                yq, ysc = torch_npu.npu_dynamic_quant(y_proxy)
                cdst[:, :H].copy_(yq.view(torch.uint8).view(b, H))
                cdst[:, H : H + 4].copy_(ysc.view(torch.uint8).view(b, 4))
                if b_hi > 0:
                    hi_idx, hi_y = self._select_crest_outliers(y_proxy, b_hi)
                    comb_hi_s[d][:, :4].copy_(hi_idx.view(torch.uint8).view(b_hi, 4))
                    comb_hi_s[d][:, 4:].copy_(hi_y.view(torch.uint8).view(b_hi, H * 2))

        dist.all_to_all_single(comb_r, comb_s, group=self.topo.rail_group)
        if b_hi > 0:
            dist.all_to_all_single(comb_hi_r, comb_hi_s, group=self.topo.rail_group)

        # 7) Reduce local + all remote domain partial outputs in FP32
        acc = pool_y[:b].float()
        for d in remote_doms:
            csrc = comb_r[d]
            if self.wire_mode == "bf16":
                ry = csrc[:, : H * 2].contiguous().view(torch.bfloat16).view(b, H).float()
            else:
                ry_q = csrc[:, :H].contiguous().view(torch.int8)
                ry_sc = csrc[:, H : H + 4].contiguous().view(torch.float32).view(b, 1)
                ry = ry_q.to(torch.float32) * ry_sc
                if b_hi > 0:
                    hi_csrc = comb_hi_r[d]
                    r_hi_idx = hi_csrc[:, :4].contiguous().view(torch.int32).view(b_hi).long()
                    r_hi_y = hi_csrc[:, 4:].contiguous().view(torch.bfloat16).view(b_hi, H).float()
                    ry.index_copy_(0, r_hi_idx, r_hi_y)
            acc.add_(ry)

        if y_shared is not None:
            torch.npu.current_stream().wait_stream(self.shared_stream)
            acc.add_(y_shared.float())

        return acc.to(torch.bfloat16)

    # ------------------------------------------------------------------
    # Core Chunk Forward: Backend B (Full-Fused Ascend C A2 Scale-Out RDMA)
    # ------------------------------------------------------------------
    def _forward_chunk_fused_rdma(
        self,
        x_c: torch.Tensor,
        ids_c: torch.Tensor,
        probs_c: torch.Tensor,
        w1_list: List[torch.Tensor],
        w2_list: List[torch.Tensor],
        s1_list: List[torch.Tensor],
        s2_list: List[torch.Tensor],
        shared_weights_kernel: Optional[Tuple[List[torch.Tensor], List[torch.Tensor], List[torch.Tensor], List[torch.Tensor]]] = None,
    ) -> torch.Tensor:
        assert self.sym_fused is not None
        self.sym_fused.comm_alg = self.fused_comm_alg
        kwargs = {}
        if shared_weights_kernel is not None:
            sw1_l, sw2_l, ss1_l, ss2_l = shared_weights_kernel
            kwargs.update(
                shared_l1_weights=sw1_l,
                shared_l2_weights=sw2_l,
                shared_l1_weights_sf=ss1_l,
                shared_l2_weights_sf=ss2_l,
            )
        y_out, _ = mega_moe(
            x_c,
            ids_c,
            probs_c,
            w1_list,
            w2_list,
            self.sym_fused,
            l1_weights_sf=s1_list,
            l2_weights_sf=s2_list,
            activation=self.activation,
            activation_clamp=self.activation_clamp,
            **kwargs,
        )
        return y_out

    # ------------------------------------------------------------------
    # Public Forward API (handles arbitrary batch sizes & uneven EP ranks)
    # ------------------------------------------------------------------
    def forward(
        self,
        x: torch.Tensor,
        topk_ids: torch.Tensor,
        topk_weights: torch.Tensor,
        w1_list: List[torch.Tensor],
        w2_list: List[torch.Tensor],
        s1_list: List[torch.Tensor],
        s2_list: List[torch.Tensor],
        *,
        shared_weights: Optional[Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]] = None,
        shared_weights_kernel: Optional[Tuple[List[torch.Tensor], List[torch.Tensor], List[torch.Tensor], List[torch.Tensor]]] = None,
        router_logits: Optional[torch.Tensor] = None,
        align_batch_across_ep: bool = False,
        batch_size_per_rank: Optional[int] = None,
    ) -> torch.Tensor:
        """Execute Scale-Out W8A8 MegaMoE across arbitrary batch sizes.

        Note: Set `align_batch_across_ep=False` (default) when all EP ranks already have
        equal batch size B (e.g., DP-padded or ACLGraph static buckets) for ZERO CPU syncs.
        Alternatively supply the same positive `batch_size_per_rank` on every EP
        rank to pad uneven inputs to a scheduler-selected bucket without a CPU read.
        """
        b_local = x.size(0)
        x_bf16 = x.to(torch.bfloat16).contiguous()
        ids_i32 = topk_ids.to(torch.int32).contiguous()
        probs_f32 = topk_weights.to(torch.float32).contiguous()

        if self.fallback_cfg.enabled:
            ids_i32, probs_f32 = self._apply_local_fallback(ids_i32, probs_f32, router_logits)

        if batch_size_per_rank is not None:
            if batch_size_per_rank < 1 or b_local > batch_size_per_rank:
                raise ValueError(
                    f"batch_size_per_rank ({batch_size_per_rank}) must be positive "
                    f"and cover the local batch ({b_local})."
                )
            b_max = batch_size_per_rank
        elif align_batch_across_ep:
            if torch.npu.is_current_stream_capturing():
                raise RuntimeError(
                    "Dynamic EP batch alignment requires a CPU read outside graph capture; "
                    "provide a common batch_size_per_rank for static graph buckets."
                )
            b_max_t = torch.tensor([b_local], dtype=torch.int32, device="npu")
            dist.all_reduce(b_max_t, op=dist.ReduceOp.MAX, group=self.topo.ep_group)
            b_max = max(int(b_max_t.item()), 1)
        else:
            b_max = max(b_local, 1)

        if b_local < b_max:
            pad = b_max - b_local
            x_bf16 = torch.cat([x_bf16, torch.zeros((pad, self.hidden_size), dtype=torch.bfloat16, device="npu")], dim=0)
            ids_i32 = torch.cat([ids_i32, torch.full((pad, self.top_k), -1, dtype=torch.int32, device="npu")], dim=0)
            probs_f32 = torch.cat([probs_f32, torch.zeros((pad, self.top_k), dtype=torch.float32, device="npu")], dim=0)

        outs: List[torch.Tensor] = []
        for s0 in range(0, b_max, self.max_chunk):
            s1 = min(s0 + self.max_chunk, b_max)
            xc, ic, pc = x_bf16[s0:s1], ids_i32[s0:s1], probs_f32[s0:s1]
            if self.backend == "hccl_roce":
                yc = self._forward_chunk_hccl_roce(xc, ic, pc, w1_list, w2_list, s1_list, s2_list, shared_weights)
            else:
                yc = self._forward_chunk_fused_rdma(
                    xc, ic, pc, w1_list, w2_list, s1_list, s2_list, shared_weights_kernel
                )
            outs.append(yc)

        y = outs[0] if len(outs) == 1 else torch.cat(outs, dim=0)
        return y[:b_local]


def patch_vllm_ascend_dsv4_scaleout(
    domain_size: int = 8,
    backend: str = "hccl_roce",
    wire_mode: str = "int8",
    max_tokens_per_rank: int = 512,
    outlier_ratio: float = 0.10,
    fallback_cfg: Optional[LocalFallbackConfig] = None,
    static_batch_size_per_rank: Optional[int] = None,
) -> DSV4ScaleOutMegaMoe:
    """Drop-in vLLM-Ascend patch routing `AscendW8A8DynamicFusedMoEMethod.apply` to `DSV4ScaleOutMegaMoe`.

    Handles:
      - Both `AlltoAllCommImpl` (DP+EP sharded input) and `AllGatherCommImpl` (TP replicated input)
      - `FusedExpertsResult` return contract
      - Per-layer `FRACTAL_NZ` weight unbind & `npu_trans_quant_param` scale caching
      - Optional INT8 input dequantization via `layer.ascend_pertoken_scale`

    AllGather inputs derive a common bucket from their replicated shape. For
    sharded DP inputs, supply `static_batch_size_per_rank` for graph capture;
    otherwise eager execution retains dynamic alignment for uneven EP batches.
    """
    if static_batch_size_per_rank is not None and static_batch_size_per_rank < 1:
        raise ValueError("static_batch_size_per_rank must be positive.")
    from vllm.distributed import get_ep_group
    from vllm_ascend.ops.fused_moe.moe_comm_method import AllGatherCommImpl, FusedExpertsResult
    from vllm_ascend.ops.fused_moe.routed_experts import _EXTRA_CTX
    from vllm_ascend.quantization.methods.w8a8.w8a8_dynamic import AscendW8A8DynamicFusedMoEMethod

    ep_dev_grp = get_ep_group().device_group
    topo = ScaleOutTopology.build(ep_group=ep_dev_grp, domain_size=domain_size, warmup=True)
    runner = DSV4ScaleOutMegaMoe(
        topology=topo,
        max_tokens_per_rank=max_tokens_per_rank,
        backend=backend,
        wire_mode=wire_mode,
        outlier_ratio=outlier_ratio,
        fallback_cfg=fallback_cfg,
    )

    def _get_layer_views(layer):
        cached = getattr(layer, "_dsv4_scaleout_megamoe_cache", None)
        if cached is not None:
            return cached
        w1_list = list(layer.w13_weight.data.unbind(dim=0))
        w2_list = list(layer.w2_weight.data.unbind(dim=0))
        s1_list = [
            torch_npu.npu_trans_quant_param(s.to(torch.float32).contiguous())
            for s in layer.w13_weight_scale_fp32.unbind(dim=0)
        ]
        s2_list = [
            torch_npu.npu_trans_quant_param(s.to(torch.float32).contiguous())
            for s in layer.w2_weight_scale.to(torch.float32).unbind(dim=0)
        ]
        cached = (w1_list, w2_list, s1_list, s2_list)
        layer._dsv4_scaleout_megamoe_cache = cached
        return cached

    def _patched_apply(
        self_method,
        layer,
        x,
        topk_weights=None,
        topk_ids=None,
        shared_experts=None,
        shared_experts_input=None,
        *args,
        **kwargs,
    ):
        w1_l, w2_l, s1_l, s2_l = _get_layer_views(layer)
        if x.dtype == torch.int8 and getattr(layer, "ascend_pertoken_scale", None) is not None:
            x_bf16_full = (x.to(torch.float32) * layer.ascend_pertoken_scale.view(-1, 1)).to(torch.bfloat16).contiguous()
        else:
            x_bf16_full = x.to(torch.bfloat16).contiguous()

        is_allgather = isinstance(_EXTRA_CTX.moe_comm_method, AllGatherCommImpl)
        if is_allgather:
            t_total = x_bf16_full.size(0)
            chunk = max((t_total + topo.world_size - 1) // topo.world_size, 1)
            start = min(topo.rank * chunk, t_total)
            end = min(start + chunk, t_total)
            x_in = x_bf16_full[start:end]
            ids_in = topk_ids[start:end]
            probs_in = topk_weights[start:end]
            y_local = runner.forward(
                x_in, ids_in, probs_in, w1_l, w2_l, s1_l, s2_l, batch_size_per_rank=chunk
            )
            out = torch.zeros((t_total, x_bf16_full.size(1)), dtype=torch.bfloat16, device=x.device)
            if end > start:
                out[start:end].copy_(y_local)
        else:
            out = runner.forward(
                x_bf16_full, topk_ids, topk_weights, w1_l, w2_l, s1_l, s2_l,
                align_batch_across_ep=static_batch_size_per_rank is None,
                batch_size_per_rank=static_batch_size_per_rank,
            )
        return FusedExpertsResult(routed_out=out)

    AscendW8A8DynamicFusedMoEMethod.apply = _patched_apply
    return runner
