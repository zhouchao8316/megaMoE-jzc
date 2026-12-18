"""Phase 1: Single-Layer Local-Expert Bias Sweep on 8x Ascend 910B3 with Real DS-V4-Flash Layer 5 Weights.

Sweeps:
  - Strategy A (Global Local Bias): s_tilde = scores + beta * I(e in LocalDomain), weights taken from un-biased scores.
  - Strategy B (Protected Top-2 + Tail Local Bias): lock native Top-2 regardless of locality, apply +beta to remaining 4 slots.

Measures on real Layer 5 weights (B=512, 2x4 topology, Path B full-fused MegaMoe + in-kernel Shared Expert):
  - cross_dom_tok%  : fraction of tokens with >= 1 remote expert (directly determines compact Rail payload rows m_out)
  - cross_dom_slot% : fraction of all K*B expert slots targeting remote domain
  - max_tok/exp     : hottest expert token count across all 8 ranks (monitors local compute hot-spotting)
  - cos             : cosine similarity vs exact beta=0 W8A8 golden reference
  - p50 latency (us): fused_tier2_f8f8 (f=8, f=16) and fused_tier2_84f8 (f=8) + speedup vs beta=0
"""
import argparse
import json
from pathlib import Path
import statistics

from safetensors import safe_open
import torch
import torch.distributed as dist
import torch.nn.functional as F
import torch_npu

from cann_ops_transformer_custom.ops.mc2.mega_moe import (
    get_symm_buffer_for_mega_moe,
    mega_moe,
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


def golden_moe_ref(x, ids, probs, w, rank, world):
    b = x.size(0)
    all_x = [torch.empty_like(x) for _ in range(world)]
    all_ids = [torch.empty_like(ids) for _ in range(world)]
    all_p = [torch.empty_like(probs) for _ in range(world)]
    dist.all_gather(all_x, x)
    dist.all_gather(all_ids, ids)
    dist.all_gather(all_p, probs)
    gx, gids, gp = torch.cat(all_x, 0), torch.cat(all_ids, 0), torch.cat(all_p, 0)
    epr = EXPERTS // world
    e_lo = rank * epr
    partial = torch.zeros((world * b, H), dtype=torch.float32, device="npu")
    for e_rel in range(epr):
        mask = gids == (e_lo + e_rel)
        if not mask.any():
            continue
        tok_idx, k_idx = mask.nonzero(as_tuple=True)
        y_e = _w8a8_ffn_ref(gx.index_select(0, tok_idx), w["w1_nd"][e_rel], w["s1_f32"][e_rel], w["w2_nd"][e_rel], w["s2_f32"][e_rel])
        partial.index_add_(0, tok_idx, y_e * gp[tok_idx, k_idx].unsqueeze(-1))
    dist.all_reduce(partial)
    sar, sbr, scr, sdr = w["shared_nd"]
    sy = _w8a8_ffn_ref(x, sar, scr, sbr, sdr)
    return (partial[rank * b : (rank + 1) * b] + sy).to(torch.bfloat16)


def route_with_local_bias(scores: torch.Tensor, my_dom: int, e_dom: int, beta: float, protect_topk: int = 0):
    """Apply +beta to local-domain experts [my_dom*e_dom : (my_dom+1)*e_dom] during selection;
    always compute normalized routing weights from the ORIGINAL unbiased `scores`."""
    loc_lo, loc_hi = my_dom * e_dom, (my_dom + 1) * e_dom
    if protect_topk == 0:
        biased = scores.clone()
        if beta != 0.0:
            biased[:, loc_lo:loc_hi] += beta
        _, topk_ids = torch.topk(biased, k=TOPK, dim=-1)
    else:
        # Strategy B: lock native Top-`protect_topk` first, apply +beta to remaining slots
        _, locked_ids = torch.topk(scores, k=protect_topk, dim=-1)
        biased = scores.clone()
        if beta != 0.0:
            biased[:, loc_lo:loc_hi] += beta
        biased.scatter_(1, locked_ids, -1e9)
        _, tail_ids = torch.topk(biased, k=TOPK - protect_topk, dim=-1)
        topk_ids = torch.cat([locked_ids, tail_ids], dim=-1)

    topk_w = torch.gather(scores, 1, topk_ids)
    topk_w = (topk_w / topk_w.sum(dim=-1, keepdim=True).clamp(min=1e-6)) * ROUTED_SCALE
    return topk_ids.to(torch.int32).contiguous(), topk_w.to(torch.float32).contiguous()


def routing_stats(ids: torch.Tensor, my_dom: int, e_dom: int, world: int):
    is_rem = (ids // e_dom) != my_dom
    tok_rem = is_rem.any(dim=-1).float().mean()
    slot_rem = is_rem.float().mean()
    # Gather global expert counts across all 8 ranks
    cnt = torch.bincount(ids.reshape(-1), minlength=EXPERTS).to(torch.int32)
    dist.all_reduce(cnt)
    dist.all_reduce(tok_rem)
    dist.all_reduce(slot_rem)
    return (tok_rem.item() / world) * 100.0, (slot_rem.item() / world) * 100.0, int(cnt.max().item())


def bench_mega(sym, comm_alg: str, x, ids, probs, w, warmup: int = 5, iters: int = 15):
    sym.comm_alg = comm_alg
    sw1, sw2, ss1, ss2 = w["shared_kernel"]
    for _ in range(warmup):
        out, _ = mega_moe(
            x, ids, probs, w["w1_nz"], w["w2_nz"], sym,
            l1_weights_sf=w["s1_u64"], l2_weights_sf=w["s2_u64"],
            shared_l1_weights=sw1, shared_l2_weights=sw2,
            shared_l1_weights_sf=ss1, shared_l2_weights_sf=ss2,
            activation="swiglu", activation_clamp=SWIGLU_LIMIT,
        )
    torch.npu.synchronize()
    times = []
    for _ in range(iters):
        ev0 = torch.npu.Event(enable_timing=True)
        ev1 = torch.npu.Event(enable_timing=True)
        ev0.record()
        out, _ = mega_moe(
            x, ids, probs, w["w1_nz"], w["w2_nz"], sym,
            l1_weights_sf=w["s1_u64"], l2_weights_sf=w["s2_u64"],
            shared_l1_weights=sw1, shared_l2_weights=sw2,
            shared_l1_weights_sf=ss1, shared_l2_weights_sf=ss2,
            activation="swiglu", activation_clamp=SWIGLU_LIMIT,
        )
        ev1.record()
        ev1.synchronize()
        times.append(ev0.elapsed_time(ev1) * 1000.0)
    return out, statistics.median(times)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--layer", type=int, default=5)
    p.add_argument("--batch", type=int, default=512)
    args = p.parse_args()

    dist.init_process_group(backend="hccl")
    rank = dist.get_rank()
    world = dist.get_world_size()
    torch.npu.set_device(rank)
    dom_sz = 4
    my_dom = rank // dom_sz
    e_dom = EXPERTS // 2

    dist.all_reduce(torch.ones(1, device="npu"))
    torch.npu.synchronize()

    w = load_layer_weights(args.layer, rank, world)
    B = args.batch
    gen = torch.Generator(device="cpu").manual_seed(2026 + rank)
    x = (torch.randn((B, H), generator=gen, dtype=torch.float32) * 0.6).to(torch.bfloat16).npu().contiguous()
    logits = F.linear(x.float(), w["gate_w"])
    scores = torch.sigmoid(logits)

    # Exact beta=0 golden reference
    ids0, probs0 = route_with_local_bias(scores, my_dom, e_dom, beta=0.0, protect_topk=0)
    ref0 = golden_moe_ref(x, ids0, probs0, w, rank, world)

    sym = get_symm_buffer_for_mega_moe(
        dist.group.WORLD, EXPERTS, B, TOPK, H, INTER,
        max_recv_token_num=B * world * TOPK,
        dispatch_quant_mode=2, dispatch_quant_out_dtype=torch.int8,
        comm_alg=f"tier2_f8f8:d={dom_sz}:s=8:f=8:rdma",
    )

    configs = [
        ("A_global", 0.00, 0),
        ("A_global", 0.02, 0),
        ("A_global", 0.05, 0),
        ("A_global", 0.10, 0),
        ("A_global", 0.20, 0),
        ("A_global", 0.40, 0),
        ("A_global", 1.00, 0),
        ("B_prot2",  0.05, 2),
        ("B_prot2",  0.15, 2),
        ("B_prot2",  0.40, 2),
        ("B_prot2",  1.00, 2),
    ]

    if rank == 0:
        print(f"\n=== Phase 1: Local-Expert Bias Sweep (Layer {args.layer}, B={B}, 2x4, Path B + Shared) ===", flush=True)
        print(f"{'Strategy':10s} {'beta':>5s} | {'xDomTok%':>8s} {'xDomSlot%':>9s} {'maxExp':>6s} | "
              f"{'cos_vs_0':>8s} | {'f8f8 f=8':>10s} {'spd':>6s} | {'f8f8 f=16':>10s} {'spd':>6s} | {'84f8 f=8':>10s}", flush=True)
        print("-" * 108, flush=True)

    base_f8 = base_f16 = None
    for strat, beta, prot in configs:
        ids, probs = route_with_local_bias(scores, my_dom, e_dom, beta=beta, protect_topk=prot)
        tok_r, slot_r, max_e = routing_stats(ids, my_dom, e_dom, world)
        out_f8, t_f8 = bench_mega(sym, f"tier2_f8f8:d={dom_sz}:s=8:f=8:rdma", x, ids, probs, w)
        _, t_f16 = bench_mega(sym, f"tier2_f8f8:d={dom_sz}:s=8:f=16:rdma", x, ids, probs, w)
        _, t_84_f8 = bench_mega(sym, f"tier2_84f8:d={dom_sz}:s=8:f=8:rdma", x, ids, probs, w)
        cos = F.cosine_similarity(out_f8.float().flatten(), ref0.float().flatten(), dim=0).item()
        if base_f8 is None:
            base_f8, base_f16 = t_f8, t_f16
        if rank == 0:
            print(
                f"{strat:10s} {beta:5.2f} | {tok_r:7.1f}% {slot_r:8.1f}% {max_e:6d} | "
                f"{cos:8.5f} | {t_f8:8.1f}us {base_f8/t_f8:5.2f}x | "
                f"{t_f16:8.1f}us {base_f16/t_f16:5.2f}x | {t_84_f8:8.1f}us",
                flush=True,
            )

    dist.barrier()
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
