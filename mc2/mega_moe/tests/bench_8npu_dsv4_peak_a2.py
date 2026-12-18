"""Peak Performance Re-Benchmark of DS-V4-Flash A2 MegaMoE on 8x Ascend 910B3 (Real Layer 5 + Shared Expert).

Compares side-by-side with freshly compiled OPP (`:d=4:s=8:f={1,8,16}:rdma`, 10 warmup + 30 timed iters):
  1. flat            : 8-card flat W8A8 MegaMoE + in-kernel Shared Expert (baseline)
  2. tier2_bf16:rdma : Two-Tier BF16 Path B + in-kernel Shared Expert
  3. tier2_f8f8:rdma : Two-Tier Native INT8 Path B + in-kernel Shared Expert (lossless sweet spot)
  4. tier2_84f8:rdma : Two-Tier INT8 + rot-INT4 Path B + in-kernel Shared Expert (peak speed)

Reports p50 (us), p95 (us), speedup vs flat, 8-card aggregate throughput (k tok/s), and cos vs golden.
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


def bench_one(sym, comm_alg: str, x, ids, probs, w, warmup: int = 10, iters: int = 30):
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
    times.sort()
    p50 = statistics.median(times)
    p95 = times[int(0.95 * (len(times) - 1))]
    return out, p50, p95


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--layer", type=int, default=5)
    args = p.parse_args()

    dist.init_process_group(backend="hccl")
    rank = dist.get_rank()
    world = dist.get_world_size()
    torch.npu.set_device(rank)
    dom_sz = 4

    dist.all_reduce(torch.ones(1, device="npu"))
    torch.npu.synchronize()

    w = load_layer_weights(args.layer, rank, world)

    # Separate SymmBuffers for flat vs tier2 (zero offset aliasing)
    sym_flat = get_symm_buffer_for_mega_moe(
        dist.group.WORLD, EXPERTS, 512, TOPK, H, INTER,
        max_recv_token_num=512 * world * TOPK,
        dispatch_quant_mode=2, dispatch_quant_out_dtype=torch.int8,
        comm_alg=f"flat:d={dom_sz}:s=8:f=1",
    )
    sym_t2 = get_symm_buffer_for_mega_moe(
        dist.group.WORLD, EXPERTS, 512, TOPK, H, INTER,
        max_recv_token_num=512 * world * TOPK,
        dispatch_quant_mode=2, dispatch_quant_out_dtype=torch.int8,
        comm_alg=f"tier2_f8f8:d={dom_sz}:s=8:f=1:rdma",
    )

    for B in (128, 512):
        gen = torch.Generator(device="cpu").manual_seed(2026 + rank)
        x = (torch.randn((B, H), generator=gen, dtype=torch.float32) * 0.6).to(torch.bfloat16).npu().contiguous()
        scores = torch.sqrt(F.softplus(F.linear(x.float(), w["gate_w"])).clamp_min(1e-20))
        _, topk_ids = torch.topk(scores, k=TOPK, dim=-1)
        topk_w = torch.gather(scores, 1, topk_ids)
        topk_w = (topk_w / topk_w.sum(dim=-1, keepdim=True).clamp(min=1e-6)) * ROUTED_SCALE
        ids = topk_ids.to(torch.int32).contiguous()
        probs = topk_w.to(torch.float32).contiguous()
        ref = golden_moe_ref(x, ids, probs, w, rank, world)

        if rank == 0:
            print(f"\n=== Peak MegaMoE Re-Benchmark (Real Layer {args.layer} + Shared, B={B}/rank = {B*world} total, 2x4) ===", flush=True)
            print(f"{'Factor':>6s} | {'Mode':18s} | {'p50 (us)':>10s} | {'p95 (us)':>10s} | {'Speedup':>8s} | {'8-NPU ktok/s':>12s} | {'cos':>8s}", flush=True)
            print("-" * 88, flush=True)

        for f_val in (1, 8, 16):
            modes = [
                ("flat",            sym_flat, f"flat:d={dom_sz}:s=8:f={f_val}"),
                ("tier2_bf16:rdma", sym_t2,   f"tier2_bf16:d={dom_sz}:s=8:f={f_val}:rdma"),
                ("tier2_f8f8:rdma", sym_t2,   f"tier2_f8f8:d={dom_sz}:s=8:f={f_val}:rdma"),
                ("tier2_84f8:rdma", sym_t2,   f"tier2_84f8:d={dom_sz}:s=8:f={f_val}:rdma"),
            ]
            flat_p50 = None
            for mname, sym, alg in modes:
                out, p50, p95 = bench_one(sym, alg, x, ids, probs, w)
                cos = F.cosine_similarity(out.float().flatten(), ref.float().flatten(), dim=0).item()
                if flat_p50 is None:
                    flat_p50 = p50
                ktok_s = (B * world) / (p50 * 1e-3)  # tokens per ms = ktok/s
                if rank == 0:
                    print(
                        f"  f={f_val:<2d} | {mname:18s} | {p50:10.1f} | {p95:10.1f} | "
                        f"{flat_p50/p50:7.2f}x | {ktok_s:12.1f} | {cos:8.5f}",
                        flush=True,
                    )

    dist.barrier()
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
