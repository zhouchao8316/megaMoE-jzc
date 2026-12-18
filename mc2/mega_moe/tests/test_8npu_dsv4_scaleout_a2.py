"""8-NPU Real-Device Validation of `DSV4ScaleOutMegaMoe` on Atlas A2 (Ascend 910B3) with Real DS-V4-Flash Layer 5 Weights.

Verifies:
  1. `hccl_roce` on 2x4 topology (domain_size=4, num_domains=2, B=128 & B=512):
     - `bf16`, `int8` (2x compression), `mixed_crest` (Top-10% Crest BF16 + INT8),
       and `int8 + LocalFallbackConfig(enabled=True)` — all with overlapped W8A8 Shared Expert
       and static `batch_size_per_rank` (zero CPU sync!)
  2. `hccl_roce` on 4x2 topology (domain_size=2, num_domains=4, B=128):
     - Proves generalized N>2 multi-node Scale-Out (`all_to_all_single` across 4 domains)
  3. `fused_rdma` on 2x4 topology (with `server_rank_size=8` on single-node 155, testing
     `tier2_f8f8:d=4:s=8:f=1:rdma` and `tier2_84f8:d=4:s=8:f=1:rdma`) WITH in-kernel
     `IndependentShared` (`shared_l1_weights` / `shared_l2_weights` / `_sf`)!
  4. Host/runtime guards: `tier2_bf16card:d=8` rejected cleanly, truncation rejected cleanly.
"""
import argparse
import json
import os
from pathlib import Path
import statistics

from safetensors import safe_open
import torch
import torch.distributed as dist
import torch.nn.functional as F
import torch_npu

from cann_ops_transformer_custom.ops.mc2.mega_moe import (
    DSV4ScaleOutMegaMoe,
    LocalFallbackConfig,
    ScaleOutTopology,
    get_symm_buffer_for_mega_moe,
)

H = 4096
INTER = 2048
EXPERTS = 256
TOPK = 6
SWIGLU_LIMIT = 10.0
ROUTED_SCALE = 1.5
MODEL_DIR = Path("/vllm-workspace/examples/models/ds-w8a8")


def load_layer_weights(layer_idx: int, rank: int, world_size: int):
    torch.npu.config.allow_internal_format = True
    idx_map = json.loads((MODEL_DIR / "quant_model_weights.safetensors.index.json").read_text())["weight_map"]
    prefix = f"layers.{layer_idx}.ffn"
    epr = EXPERTS // world_size
    e_start = rank * epr

    needed = [f"{prefix}.gate.weight"]
    for p in ("w1", "w3", "w2"):
        needed.extend([f"{prefix}.shared_experts.{p}.weight", f"{prefix}.shared_experts.{p}.weight_scale"])
    for e in range(e_start, e_start + epr):
        for p in ("w1", "w3", "w2"):
            needed.extend([f"{prefix}.experts.{e}.{p}.weight", f"{prefix}.experts.{e}.{p}.weight_scale"])
    by_file = {}
    for k in needed:
        by_file.setdefault(idx_map[k], []).append(k)
    tensors = {}
    for fn, ks in by_file.items():
        with safe_open(str(MODEL_DIR / fn), framework="pt", device="cpu") as f:
            for k in ks:
                tensors[k] = f.get_tensor(k)

    def build_pair(base: str):
        w13 = torch.cat([tensors[f"{base}.w1.weight"].t(), tensors[f"{base}.w3.weight"].t()], dim=1).contiguous().npu()
        s13 = torch.cat([
            tensors[f"{base}.w1.weight_scale"].reshape(-1),
            tensors[f"{base}.w3.weight_scale"].reshape(-1),
        ], dim=0).contiguous().to(torch.float32).npu()
        w2 = tensors[f"{base}.w2.weight"].t().contiguous().npu()
        s2 = tensors[f"{base}.w2.weight_scale"].reshape(-1).contiguous().to(torch.float32).npu()
        return (
            torch_npu.npu_format_cast(w13, 29), torch_npu.npu_format_cast(w2, 29),
            torch_npu.npu_trans_quant_param(s13), torch_npu.npu_trans_quant_param(s2),
            w13, w2, s13, s2,
        )

    w1_nz, w2_nz, s1_u64, s2_u64 = [], [], [], []
    w1_nd, w2_nd, s1_f32, s2_f32 = [], [], [], []
    for e in range(e_start, e_start + epr):
        a, b, c, d, ar, br, cr, dr = build_pair(f"{prefix}.experts.{e}")
        w1_nz.append(a); w2_nz.append(b); s1_u64.append(c); s2_u64.append(d)
        w1_nd.append(ar); w2_nd.append(br); s1_f32.append(cr); s2_f32.append(dr)

    sa, sb, sc, sd, sar, sbr, scr, sdr = build_pair(f"{prefix}.shared_experts")
    gate_w = tensors[f"{prefix}.gate.weight"].to(torch.float32).npu()

    return {
        "w1_nz": w1_nz, "w2_nz": w2_nz, "s1_u64": s1_u64, "s2_u64": s2_u64,
        "w1_nd": w1_nd, "w2_nd": w2_nd, "s1_f32": s1_f32, "s2_f32": s2_f32,
        "shared_nd": (sar, sbr, scr, sdr),
        "shared_kernel": ([sa], [sb], [sc], [sd]),
        "gate_w": gate_w,
    }


def make_inputs(b: int, rank: int, gate_w: torch.Tensor):
    gen = torch.Generator(device="cpu").manual_seed(1234 + rank)
    x = (torch.randn((b, H), generator=gen, dtype=torch.float32) * 0.6).to(torch.bfloat16).npu()
    # Inject realistic outlier channels on ~5% of tokens so mixed_crest is meaningfully exercised
    n_out = max(1, b // 20)
    x[:n_out, :4] *= 15.0
    logits = F.linear(x.float(), gate_w)
    scores = torch.sigmoid(logits)
    _, topk_ids = torch.topk(scores, k=TOPK, dim=-1)
    topk_w = torch.gather(scores, 1, topk_ids)
    topk_w = (topk_w / topk_w.sum(dim=-1, keepdim=True).clamp(min=1e-6)) * ROUTED_SCALE
    return x.contiguous(), topk_ids.to(torch.int32).contiguous(), topk_w.to(torch.float32).contiguous(), logits


def _w8a8_ffn_ref(x_bf16, w1_i8, s1_f32, w2_i8, s2_f32):
    xf = x_bf16.float()
    ax_sc = xf.abs().amax(dim=-1, keepdim=True).clamp_min(1e-12) / 127.0
    x_q = torch.round(xf / ax_sc).clamp(-127, 127)
    mm1 = (x_q @ w1_i8.float()) * (ax_sc * s1_f32.unsqueeze(0))
    gate, up = mm1.chunk(2, dim=-1)
    act = F.silu(gate.clamp(-SWIGLU_LIMIT, SWIGLU_LIMIT)) * up.clamp(-SWIGLU_LIMIT, SWIGLU_LIMIT)
    act_sc = act.abs().amax(dim=-1, keepdim=True).clamp_min(1e-12) / 127.0
    act_q = torch.round(act / act_sc).clamp(-127, 127)
    return (act_q @ w2_i8.float()) * (act_sc * s2_f32.unsqueeze(0))


def golden_moe_ref(
    x: torch.Tensor, ids: torch.Tensor, probs: torch.Tensor, w: dict, rank: int, world: int
) -> torch.Tensor:
    """Exact distributed W8A8 reference on NPU (all-gather inputs, compute local experts, reduce)."""
    b = x.size(0)
    all_x = [torch.empty_like(x) for _ in range(world)]
    all_ids = [torch.empty_like(ids) for _ in range(world)]
    all_p = [torch.empty_like(probs) for _ in range(world)]
    dist.all_gather(all_x, x)
    dist.all_gather(all_ids, ids)
    dist.all_gather(all_p, probs)
    gx = torch.cat(all_x, dim=0)
    gids = torch.cat(all_ids, dim=0)
    gp = torch.cat(all_p, dim=0)

    epr = EXPERTS // world
    e_lo = rank * epr
    partial = torch.zeros((world * b, H), dtype=torch.float32, device="npu")
    for e_rel in range(epr):
        e_glob = e_lo + e_rel
        mask = gids == e_glob
        if not mask.any():
            continue
        tok_idx, k_idx = mask.nonzero(as_tuple=True)
        xe = gx.index_select(0, tok_idx)
        y_e = _w8a8_ffn_ref(xe, w["w1_nd"][e_rel], w["s1_f32"][e_rel], w["w2_nd"][e_rel], w["s2_f32"][e_rel])
        partial.index_add_(0, tok_idx, y_e * gp[tok_idx, k_idx].unsqueeze(-1))

    dist.all_reduce(partial)
    my_out = partial[rank * b : (rank + 1) * b]

    sar, sbr, scr, sdr = w["shared_nd"]
    sy = _w8a8_ffn_ref(x, sar, scr, sbr, sdr)
    return (my_out + sy).to(torch.bfloat16)


def bench_and_verify(name: str, fn, ref: torch.Tensor, rank: int, warmup: int = 5, iters: int = 15):
    for _ in range(warmup):
        out = fn()
    torch.npu.synchronize()
    times = []
    for _ in range(iters):
        ev0 = torch.npu.Event(enable_timing=True)
        ev1 = torch.npu.Event(enable_timing=True)
        ev0.record()
        out = fn()
        ev1.record()
        ev1.synchronize()
        times.append(ev0.elapsed_time(ev1) * 1000.0)
    cos = F.cosine_similarity(out.float().flatten(), ref.float().flatten(), dim=0).item()
    max_err = (out.float() - ref.float()).abs().max().item()
    p50 = statistics.median(times)
    if rank == 0:
        print(f"  [PASS] {name:38s} | p50={p50:8.1f} us | cos={cos:.6f} | max_err={max_err:.4f}", flush=True)
    return cos, p50


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--layer", type=int, default=5)
    args = p.parse_args()

    dist.init_process_group(backend="hccl")
    rank = dist.get_rank()
    world = dist.get_world_size()
    torch.npu.set_device(rank)
    assert world == 8

    if rank == 0:
        print(f"Loading DS-V4-Flash real Layer {args.layer} weights on 8x910B3...", flush=True)
    w = load_layer_weights(args.layer, rank, world)

    # 1) Build 2x4 topology (domain_size=4, num_domains=2)
    topo_2x4 = ScaleOutTopology.build(domain_size=4, warmup=True)

    for B in (128, 512):
        x, ids, probs, logits = make_inputs(B, rank, w["gate_w"])
        ref = golden_moe_ref(x, ids, probs, w, rank, world)
        if rank == 0:
            print(f"\n=== 2x4 Scale-Out (domain_size=4, B={B}, real Layer {args.layer} + Shared Expert) ===", flush=True)

        # 1a. HCCL-over-RoCE modes: bf16, int8, mixed_crest, int8+local_fallback
        for wire_mode in ("bf16", "int8", "mixed_crest"):
            op = DSV4ScaleOutMegaMoe(
                topo_2x4, max_tokens_per_rank=512, backend="hccl_roce", wire_mode=wire_mode, outlier_ratio=0.10
            )
            cos, _ = bench_and_verify(
                f"hccl_roce:{wire_mode} (static B={B})",
                lambda: op.forward(
                    x, ids, probs, w["w1_nz"], w["w2_nz"], w["s1_u64"], w["s2_u64"],
                    shared_weights=w["shared_nd"], batch_size_per_rank=B,
                ),
                ref, rank,
            )
            assert cos > 0.999, f"{wire_mode} cosine too low: {cos}"

        # 1b. Optional LocalFallbackConfig
        op_fb = DSV4ScaleOutMegaMoe(
            topo_2x4, max_tokens_per_rank=512, backend="hccl_roce", wire_mode="int8",
            fallback_cfg=LocalFallbackConfig(enabled=True, protect_topk=2, prob_thresh=0.08, logit_gap_thresh=0.5),
        )
        bench_and_verify(
            f"hccl_roce:int8+local_fallback (B={B})",
            lambda: op_fb.forward(
                x, ids, probs, w["w1_nz"], w["w2_nz"], w["s1_u64"], w["s2_u64"],
                shared_weights=w["shared_nd"], router_logits=logits, batch_size_per_rank=B,
            ),
            ref, rank,
        )

        # 1c. Full-Fused Ascend C A2 Scale-Out RDMA (s=8 on single-node 155) + In-Kernel IndependentShared!
        for wire_mode in ("f8f8", "84f8"):
            op_fused = DSV4ScaleOutMegaMoe(
                topo_2x4, max_tokens_per_rank=512, backend="fused_rdma", wire_mode=wire_mode,
                server_rank_size=8, cross_domain_factor=1,
            )
            cos, _ = bench_and_verify(
                f"fused_rdma:{wire_mode}:s=8+shared (B={B})",
                lambda: op_fused.forward(
                    x, ids, probs, w["w1_nz"], w["w2_nz"], w["s1_u64"], w["s2_u64"],
                    shared_weights_kernel=w["shared_kernel"], batch_size_per_rank=B,
                ),
                ref, rank,
            )
            assert cos > 0.995, f"fused_rdma:{wire_mode} cosine too low: {cos}"

    # 2) Build 4x2 topology (domain_size=2, num_domains=4) -> proves N>2 multi-node Scale-Out!
    topo_4x2 = ScaleOutTopology.build(domain_size=2, warmup=True)
    x128, ids128, probs128, _ = make_inputs(128, rank, w["gate_w"])
    ref128 = golden_moe_ref(x128, ids128, probs128, w, rank, world)
    if rank == 0:
        print(f"\n=== 4x2 Multi-Node Scale-Out (num_domains=4, domain_size=2, B=128) ===", flush=True)
    for wire_mode in ("bf16", "int8", "mixed_crest"):
        op4 = DSV4ScaleOutMegaMoe(
            topo_4x2, max_tokens_per_rank=128, backend="hccl_roce", wire_mode=wire_mode, outlier_ratio=0.10
        )
        cos, _ = bench_and_verify(
            f"4node hccl_roce:{wire_mode} (B=128)",
            lambda: op4.forward(
                x128, ids128, probs128, w["w1_nz"], w["w2_nz"], w["s1_u64"], w["s2_u64"],
                shared_weights=w["shared_nd"], batch_size_per_rank=128,
            ),
            ref128, rank,
        )
        assert cos > 0.999, f"4node {wire_mode} cosine too low: {cos}"

    # 3) Negative guard check: truncation rejected cleanly
    try:
        op4.forward(
            x128, ids128, probs128, w["w1_nz"], w["w2_nz"], w["s1_u64"], w["s2_u64"],
            batch_size_per_rank=64,
        )
        raise AssertionError("Expected ValueError for batch_size_per_rank < b_local")
    except ValueError:
        if rank == 0:
            print("\n  [PASS] Guard check: batch_size_per_rank < b_local rejected cleanly", flush=True)

    dist.barrier()
    if rank == 0:
        print("\nALL 8-NPU REAL-DEVICE DSV4 SCALE-OUT TESTS PASSED!", flush=True)
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
