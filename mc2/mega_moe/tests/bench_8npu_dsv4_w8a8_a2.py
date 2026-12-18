"""Eight-rank Ascend 910B3 (Atlas A2) DS-V4-Flash W8A8 + Fused Shared Expert MegaMoe benchmark & verification.

Shape: DeepSeek-V4-Flash-DSpark (H=4096, I=2048, E=256, K=6, n_shared=1, swiglu_limit=10.0, W8A8_DYNAMIC).
Run with:
    source /workspace/megamoe_custom_opp/build-dsv4-w8a8/env.sh
    python -m torch.distributed.run --standalone --nproc_per_node=8 bench_8npu_dsv4_w8a8_a2.py
"""
import argparse
from importlib import import_module
import json
import math
import os
from pathlib import Path
import statistics

import torch
import torch.distributed as dist
import torch.nn.functional as F
import torch_npu


WORLD = 8
DOMAIN = 4
H = 4096
INTER = 2048
EXPERTS = 256
TOPK = 6
SWIGLU_LIMIT = 10.0
MIB = 1024 ** 2

MODES = ("flat", "tier2_bf16", "tier2_84f8", "tier2_84f8:rdma", "tier2_f8f8:rdma")


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--batches", nargs="+", type=int, default=[8, 32, 128, 512])
    p.add_argument("--factors", nargs="+", type=int, default=[1, 8])
    p.add_argument("--modes", nargs="+", default=list(MODES))
    p.add_argument("--warmup", type=int, default=3)
    p.add_argument("--iters", type=int, default=12)
    p.add_argument("--stress", type=int, default=50)
    p.add_argument("--no-shared", action="store_true", help="Disable fused shared expert for A/B isolation")
    p.add_argument("--output", type=Path, default=None)
    return p.parse_args()


def quantize_weight_per_channel(w_fp32: torch.Tensor):
    """Symmetric per-channel INT8 weight quantization along dim=0 (K dim), shape [K, N]."""
    max_abs = w_fp32.abs().amax(dim=0).clamp_min(1e-8)
    scale = (max_abs / 127.0).to(torch.float32)
    w_i8 = torch.round(w_fp32 / scale.unsqueeze(0)).clamp(-127, 127).to(torch.int8)
    return w_i8, scale


def make_w8a8_weights(rank: int, use_shared: bool):
    torch.npu.config.allow_internal_format = True
    rng = torch.Generator().manual_seed(20261203 + rank)
    e_local = EXPERTS // WORLD
    w1_list, w2_list, s1_list, s2_list = [], [], [], []
    w1_ref, w2_ref, s1_ref, s2_ref = [], [], [], []

    for _ in range(e_local):
        raw1 = torch.randn(H, 2 * INTER, generator=rng) / math.sqrt(H)
        raw2 = torch.randn(INTER, H, generator=rng) / math.sqrt(INTER)
        q1, sc1 = quantize_weight_per_channel(raw1)
        q2, sc2 = quantize_weight_per_channel(raw2)
        q1_npu = q1.npu()
        q2_npu = q2.npu()
        w1_list.append(torch_npu.npu_format_cast(q1_npu, 29))
        w2_list.append(torch_npu.npu_format_cast(q2_npu, 29))
        s1_list.append(torch_npu.npu_trans_quant_param(sc1.npu()))
        s2_list.append(torch_npu.npu_trans_quant_param(sc2.npu()))
        w1_ref.append(q1_npu)
        w2_ref.append(q2_npu)
        s1_ref.append(sc1.npu())
        s2_ref.append(sc2.npu())

    shared = None
    shared_ref = None
    if use_shared:
        srng = torch.Generator().manual_seed(20269999)
        sraw1 = torch.randn(H, 2 * INTER, generator=srng) / math.sqrt(H)
        sraw2 = torch.randn(INTER, H, generator=srng) / math.sqrt(INTER)
        sq1, ssc1 = quantize_weight_per_channel(sraw1)
        sq2, ssc2 = quantize_weight_per_channel(sraw2)
        sq1_npu = sq1.npu()
        sq2_npu = sq2.npu()
        shared = (
            [torch_npu.npu_format_cast(sq1_npu, 29)],
            [torch_npu.npu_format_cast(sq2_npu, 29)],
            [torch_npu.npu_trans_quant_param(ssc1.npu())],
            [torch_npu.npu_trans_quant_param(ssc2.npu())],
        )
        shared_ref = (sq1_npu, sq2_npu, ssc1.npu(), ssc2.npu())

    return (w1_list, w2_list, s1_list, s2_list), (w1_ref, w2_ref, s1_ref, s2_ref), shared, shared_ref


def make_inputs(b: int, source: int, variant: int):
    rng = torch.Generator().manual_seed(42000 + b * 131 + source + variant * 700001)
    x = torch.randn(b, H, generator=rng).to(torch.bfloat16)
    scores, ids = torch.randn(b, EXPERTS, generator=rng).topk(TOPK, dim=1)
    probs = (scores.softmax(dim=1) * 1.5).to(torch.float32)
    return x, ids.to(torch.int32), probs


def w8a8_ffn_ref(x_bf16: torch.Tensor, w1_i8: torch.Tensor, s1_f32: torch.Tensor,
                 w2_i8: torch.Tensor, s2_f32: torch.Tensor) -> torch.Tensor:
    """Reference W8A8_DYNAMIC FFN with SwiGLU clamp=10.0."""
    xf = x_bf16.float()
    ax_sc = xf.abs().amax(dim=-1, keepdim=True).clamp_min(1e-12) / 127.0
    x_q = torch.round(xf / ax_sc).clamp(-127, 127)
    mm1 = (x_q @ w1_i8.float()) * (ax_sc * s1_f32.unsqueeze(0))
    gate, up = mm1.chunk(2, dim=-1)
    gate = gate.clamp(-SWIGLU_LIMIT, SWIGLU_LIMIT)
    up = up.clamp(-SWIGLU_LIMIT, SWIGLU_LIMIT)
    act = F.silu(gate) * up
    act_sc = act.abs().amax(dim=-1, keepdim=True).clamp_min(1e-12) / 127.0
    act_q = torch.round(act / act_sc).clamp(-127, 127)
    mm2 = (act_q @ w2_i8.float()) * (act_sc * s2_f32.unsqueeze(0))
    return mm2


def compute_reference(b: int, rank: int, ref_weights, shared_ref, variant: int):
    w1_ref, w2_ref, s1_ref, s2_ref = ref_weights
    e_local = EXPERTS // WORLD
    mine = None
    ref_out = None
    local_counts = torch.zeros(EXPERTS, dtype=torch.int64)

    for src in range(WORLD):
        x, ids, probs = make_inputs(b, src, variant)
        local_counts += torch.bincount(ids.flatten().long(), minlength=EXPERTS)
        if src == rank:
            mine = (x.npu(), ids.npu(), probs.npu())
        x_npu = x.npu()
        ids_npu = ids.npu()
        probs_npu = probs.npu()
        partial = torch.zeros((b, H), dtype=torch.float32, device="npu")
        for e in range(e_local):
            rows, slots = (ids_npu == rank * e_local + e).nonzero(as_tuple=True)
            if rows.numel() == 0:
                continue
            y_e = w8a8_ffn_ref(x_npu.index_select(0, rows), w1_ref[e], s1_ref[e], w2_ref[e], s2_ref[e])
            p = probs_npu[rows, slots].unsqueeze(1)
            partial.index_add_(0, rows, y_e * p)
        dist.all_reduce(partial)
        if src == rank:
            if shared_ref is not None:
                sq1, sq2, ssc1, ssc2 = shared_ref
                y_sh = w8a8_ffn_ref(x_npu, sq1, ssc1, sq2, ssc2)
                partial = partial + y_sh.bfloat16().float()
            ref_out = partial

    exp_counts = local_counts.chunk(WORLD)[rank].to(torch.int32).npu()
    return mine, exp_counts, ref_out


def format_comm_alg(mode: str, factor: int) -> str:
    if ":" in mode:
        base, rest = mode.split(":", 1)
        return f"{base}:d={DOMAIN}:f={factor}:{rest}"
    if mode == "flat" and factor == 1:
        return ""
    return f"{mode}:d={DOMAIN}:f={factor}"


def main():
    args = parse_args()
    rank = int(os.environ.get("RANK", 0))
    local_rank = int(os.environ.get("LOCAL_RANK", rank))
    torch.npu.set_device(local_rank)
    dist.init_process_group(backend="hccl")
    assert dist.get_world_size() == WORLD
    dist.all_reduce(torch.ones(1, device="npu"))  # Force HCCL comm handle init before SymmBuffer
    torch.npu.synchronize()

    mod = import_module("cann_ops_transformer_custom.ops.mc2.mega_moe.mega_moe")
    use_shared = not args.no_shared
    weights, ref_weights, shared, shared_ref = make_w8a8_weights(rank, use_shared)
    w1_list, w2_list, s1_list, s2_list = weights

    max_b = max(args.batches)
    max_recv = max_b * WORLD * TOPK
    # Separate SymmBuffers for Tier-2 and Flat so flat's offsetA (10MB) never overwrites Tier-2's offsetIntraSync (10MB)
    sym_buf_t2 = mod.get_symm_buffer_for_mega_moe(
        dist.group.WORLD, EXPERTS, max_b, TOPK, H, INTER,
        max_recv_token_num=max_recv,
        dispatch_quant_mode=2,
        dispatch_quant_out_dtype=torch.int8,
        comm_alg=f"tier2_bf16:d={DOMAIN}:f=1",
    )
    sym_buf_flat = mod.get_symm_buffer_for_mega_moe(
        dist.group.WORLD, EXPERTS, max_b, TOPK, H, INTER,
        max_recv_token_num=max_recv,
        dispatch_quant_mode=2,
        dispatch_quant_out_dtype=torch.int8,
        comm_alg="",
    )
    if rank == 0:
        print(f"DS-V4-Flash W8A8 (H={H}, I={INTER}, E={EXPERTS}, K={TOPK}, shared={int(use_shared)}, "
              f"swiglu_limit={SWIGLU_LIMIT}) | SymmBuf_T2={sym_buf_t2.ccl_buffer_size // MIB}MB "
              f"SymmBuf_Flat={sym_buf_flat.ccl_buffer_size // MIB}MB (max_b={max_b})")

    results = []
    for b in args.batches:
        (x, ids, probs), exp_counts, ref_y = compute_reference(b, rank, ref_weights, shared_ref, variant=0)
        (x1, ids1, probs1), exp_counts1, ref_y1 = compute_reference(b, rank, ref_weights, shared_ref, variant=1)

        def invoke(x_in, ids_in, probs_in, comm_alg: str, is_flat: bool):
            sb = sym_buf_flat if is_flat else sym_buf_t2
            sb.comm_alg = comm_alg
            kwargs = dict(
                l1_weights_sf=s1_list,
                l2_weights_sf=s2_list,
                activation="swiglu",
                activation_clamp=SWIGLU_LIMIT,
            )
            if use_shared:
                kwargs["shared_l1_weights"] = shared[0]
                kwargs["shared_l2_weights"] = shared[1]
                kwargs["shared_l1_weights_sf"] = shared[2]
                kwargs["shared_l2_weights_sf"] = shared[3]
            return mod.mega_moe(x_in, ids_in, probs_in, w1_list, w2_list, sb, **kwargs)

        for f in args.factors:
            for mode in args.modes:
                alg = format_comm_alg(mode, f)
                is_flat = (mode == "flat")
                y0, c0 = invoke(x, ids, probs, alg, is_flat)
                torch.npu.synchronize()
                cnt_ok = bool(torch.equal(c0, exp_counts))
                finite_ok = bool(torch.isfinite(y0.float()).all())
                cos0 = float(F.cosine_similarity(y0.float().flatten(), ref_y.flatten(), dim=0).item())
                rel0 = float(((y0.float() - ref_y).norm() / ref_y.norm().clamp_min(1e-8)).item())

                stress_ok = cnt_ok and finite_ok
                min_cos = cos0
                for step in range(args.stress):
                    if step % 2 == 0:
                        ys, cs = invoke(x, ids, probs, alg, is_flat)
                        ec, ry = exp_counts, ref_y
                    else:
                        ys, cs = invoke(x1, ids1, probs1, alg, is_flat)
                        ec, ry = exp_counts1, ref_y1
                    if step == args.stress - 1:
                        torch.npu.synchronize()
                        c_step = float(F.cosine_similarity(ys.float().flatten(), ry.flatten(), dim=0).item())
                        min_cos = min(min_cos, c_step)
                        stress_ok = stress_ok and bool(torch.equal(cs, ec)) and bool(torch.isfinite(ys.float()).all())

                t_stat = torch.tensor([min_cos, rel0, 1.0 if stress_ok else 0.0], device="npu", dtype=torch.float32)
                dist.all_reduce(t_stat, op=dist.ReduceOp.MIN)
                g_cos = float(t_stat[0].item())
                g_ok = t_stat[2].item() > 0.5

                for _ in range(args.warmup):
                    invoke(x, ids, probs, alg, is_flat)
                torch.npu.synchronize()
                dist.barrier()

                samples_us = []
                for _ in range(args.iters):
                    ev0 = torch.npu.Event(enable_timing=True)
                    ev1 = torch.npu.Event(enable_timing=True)
                    ev0.record()
                    invoke(x, ids, probs, alg, is_flat)
                    ev1.record()
                    torch.npu.synchronize()
                    samples_us.append(ev0.elapsed_time(ev1) * 1000.0)
                med_us = statistics.median(samples_us)
                t_lat = torch.tensor([med_us], device="npu", dtype=torch.float32)
                dist.all_reduce(t_lat, op=dist.ReduceOp.MAX)
                max_med_us = float(t_lat[0].item())

                rec = {
                    "B": b, "f": f, "mode": mode, "comm_alg": alg,
                    "shared": use_shared, "cos": round(g_cos, 6),
                    "rel_err": round(rel0, 5), "stress_ok": g_ok,
                    "us": round(max_med_us, 1),
                }
                results.append(rec)
                if rank == 0:
                    print(f"B={b:4d} f={f} | {mode:16s} | us={max_med_us:8.1f} | cos={g_cos:.6f} "
                          f"rel={rel0:.5f} | stress{args.stress}={'PASS' if g_ok else 'FAIL'}", flush=True)

    if rank == 0 and args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(results, indent=2))
        print(f"Saved results to {args.output}")

    dist.destroy_process_group()


if __name__ == "__main__":
    main()
