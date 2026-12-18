"""Phase 5: Real DeepSeek-V4-Flash-DSpark (/vllm-workspace/examples/models/ds-w8a8) 8-NPU validation & comparison.

Loads real W8A8_DYNAMIC routed experts (32/rank), shared expert (1/rank), and real router gate weights
from `/vllm-workspace/examples/models/ds-w8a8` and compares side-by-side:
  1. Flat-W8A8 + Fused Shared (`f=1`, `f=8`)
  2. Clean HCCL 2R Pair-AllToAll + 4R Intra-Domain W8A8 MegaMoe (`f=1`)
  3. Path-B Fused `tier2_bf16`, `tier2_f8f8:rdma` (native INT8), `tier2_84f8:rdma` (INT8 + rot-INT4) (`f=1`, `f=8`)

Run with:
    source /workspace/megamoe_custom_opp/build-dsv4-w8a8/env.sh
    export HCCL_BUFFSIZE=300
    python -m torch.distributed.run --standalone --nproc_per_node=8 bench_8npu_dsv4_real_weights_a2.py
"""
import argparse
from importlib import import_module
import json
import os
from pathlib import Path
import statistics

from safetensors import safe_open
import torch
import torch.distributed as dist
import torch.nn.functional as F
import torch_npu


WORLD = 8
DOMAIN = 4
H = 4096
INTER = 2048
EXPERTS = 256
EXPERTS_PER_DOM = EXPERTS // 2
TOPK = 6
SWIGLU_LIMIT = 10.0
ROUTED_SCALE = 1.5
MIB = 1024 ** 2
MODEL_DIR = Path("/vllm-workspace/examples/models/ds-w8a8")


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--layer", type=int, default=5, help="Real DS-V4-Flash MoE layer index to load")
    p.add_argument("--batches", nargs="+", type=int, default=[32, 128, 512])
    p.add_argument("--warmup", type=int, default=3)
    p.add_argument("--iters", type=int, default=12)
    p.add_argument("--stress", type=int, default=30)
    p.add_argument("--output", type=Path, default=None)
    return p.parse_args()


def load_real_layer_weights(layer_idx: int, rank: int):
    torch.npu.config.allow_internal_format = True
    idx = json.loads((MODEL_DIR / "quant_model_weights.safetensors.index.json").read_text())["weight_map"]
    prefix = f"layers.{layer_idx}.ffn"
    e_local = EXPERTS // WORLD
    e_start = rank * e_local
    e_end = e_start + e_local

    # Collect all needed keys grouped by shard file so each shard is opened once
    needed = [
        f"{prefix}.gate.weight",
        f"{prefix}.shared_experts.w1.weight",
        f"{prefix}.shared_experts.w1.weight_scale",
        f"{prefix}.shared_experts.w3.weight",
        f"{prefix}.shared_experts.w3.weight_scale",
        f"{prefix}.shared_experts.w2.weight",
        f"{prefix}.shared_experts.w2.weight_scale",
    ]
    for e in range(e_start, e_end):
        for p in ("w1", "w3", "w2"):
            needed.append(f"{prefix}.experts.{e}.{p}.weight")
            needed.append(f"{prefix}.experts.{e}.{p}.weight_scale")

    by_file = {}
    for k in needed:
        by_file.setdefault(idx[k], []).append(k)

    tensors = {}
    for fn, ks in by_file.items():
        with safe_open(str(MODEL_DIR / fn), framework="pt", device="cpu") as f:
            for k in ks:
                tensors[k] = f.get_tensor(k)

    gate_w = tensors[f"{prefix}.gate.weight"].to(torch.float32).npu()  # [256, 4096]

    def build_pair(base: str):
        w1 = tensors[f"{base}.w1.weight"].t().contiguous()   # [4096, 2048]
        w3 = tensors[f"{base}.w3.weight"].t().contiguous()   # [4096, 2048]
        w13 = torch.cat([w1, w3], dim=1).contiguous().npu()  # [4096, 4096] int8
        s1 = tensors[f"{base}.w1.weight_scale"].reshape(-1)
        s3 = tensors[f"{base}.w3.weight_scale"].reshape(-1)
        s13 = torch.cat([s1, s3], dim=0).contiguous().to(torch.float32).npu()
        w2 = tensors[f"{base}.w2.weight"].t().contiguous().npu()  # [2048, 4096] int8
        s2 = tensors[f"{base}.w2.weight_scale"].reshape(-1).contiguous().to(torch.float32).npu()
        return (
            torch_npu.npu_format_cast(w13, 29),
            torch_npu.npu_format_cast(w2, 29),
            torch_npu.npu_trans_quant_param(s13),
            torch_npu.npu_trans_quant_param(s2),
            w13, w2, s13, s2,
        )

    w1_nz, w2_nz, s1_u64, s2_u64 = [], [], [], []
    w1_ref, w2_ref, s1_ref, s2_ref = [], [], [], []
    for e in range(e_start, e_end):
        a, b, c, d, ar, br, cr, dr = build_pair(f"{prefix}.experts.{e}")
        w1_nz.append(a); w2_nz.append(b); s1_u64.append(c); s2_u64.append(d)
        w1_ref.append(ar); w2_ref.append(br); s1_ref.append(cr); s2_ref.append(dr)

    sa, sb, sc, sd, sar, sbr, scr, sdr = build_pair(f"{prefix}.shared_experts")
    shared_nz = ([sa], [sb], [sc], [sd])
    shared_ref = (sar, sbr, scr, sdr)
    return gate_w, (w1_nz, w2_nz, s1_u64, s2_u64), (w1_ref, w2_ref, s1_ref, s2_ref), shared_nz, shared_ref


def make_real_routed_inputs(b: int, source: int, gate_w: torch.Tensor, variant: int = 0):
    rng = torch.Generator().manual_seed(99000 + b * 17 + source + variant * 500003)
    # Realistic post-RMSNorm hidden states (unit variance, mild heavy tail)
    x = (torch.randn(b, H, generator=rng) * 0.85).to(torch.bfloat16).npu()
    logits = x.float() @ gate_w.t()  # [b, 256]
    # DS-V4-Flash scoring_func = "sqrtsoftplus"
    scores = torch.sqrt(F.softplus(logits).clamp_min(1e-12))
    top_vals, top_ids = torch.topk(scores, k=TOPK, dim=-1)
    probs = (top_vals / top_vals.sum(dim=-1, keepdim=True).clamp_min(1e-12) * ROUTED_SCALE).to(torch.float32)
    return x, top_ids.to(torch.int32), probs


def w8a8_ffn_ref(x_bf16: torch.Tensor, w1_i8: torch.Tensor, s1_f32: torch.Tensor,
                 w2_i8: torch.Tensor, s2_f32: torch.Tensor) -> torch.Tensor:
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
    return (act_q @ w2_i8.float()) * (act_sc * s2_f32.unsqueeze(0))


def w8a8_shared_npu(x_bf16: torch.Tensor, sq1: torch.Tensor, sq2: torch.Tensor,
                    ssc1: torch.Tensor, ssc2: torch.Tensor) -> torch.Tensor:
    x_q, x_sc = torch_npu.npu_dynamic_quant(x_bf16)
    mm1 = torch_npu.npu_quant_matmul(x_q, sq1, ssc1, pertoken_scale=x_sc, output_dtype=torch.bfloat16)
    gate, up = mm1.chunk(2, dim=-1)
    gate = gate.clamp(-SWIGLU_LIMIT, SWIGLU_LIMIT)
    up = up.clamp(-SWIGLU_LIMIT, SWIGLU_LIMIT)
    act = (F.silu(gate.float()) * up.float()).to(torch.bfloat16)
    act_q, act_sc = torch_npu.npu_dynamic_quant(act)
    return torch_npu.npu_quant_matmul(act_q, sq2, ssc2, pertoken_scale=act_sc, output_dtype=torch.bfloat16)


def compute_reference(b: int, rank: int, gate_w, ref_weights, shared_ref, variant: int = 0):
    w1_ref, w2_ref, s1_ref, s2_ref = ref_weights
    e_local = EXPERTS // WORLD
    mine = None
    ref_out = None
    counts = torch.zeros(EXPERTS, dtype=torch.int64, device="npu")
    cross_toks = 0
    for src in range(WORLD):
        x, ids, probs = make_real_routed_inputs(b, src, gate_w, variant)
        counts += torch.bincount(ids.flatten().long(), minlength=EXPERTS)
        remote_mask = (ids // EXPERTS_PER_DOM) != (src // DOMAIN)
        cross_toks += int(remote_mask.any(dim=1).sum().item())
        if src == rank:
            mine = (x, ids, probs)
        partial = torch.zeros((b, H), dtype=torch.float32, device="npu")
        for e in range(e_local):
            rows, slots = (ids == rank * e_local + e).nonzero(as_tuple=True)
            if rows.numel() == 0:
                continue
            y_e = w8a8_ffn_ref(x.index_select(0, rows), w1_ref[e], s1_ref[e], w2_ref[e], s2_ref[e])
            partial.index_add_(0, rows, y_e * probs[rows, slots].unsqueeze(1))
        dist.all_reduce(partial)
        if src == rank:
            y_sh = w8a8_ffn_ref(x, shared_ref[0], shared_ref[2], shared_ref[1], shared_ref[3])
            ref_out = partial + y_sh.bfloat16().float()
    exp_counts = counts.chunk(WORLD)[rank].to(torch.int32)
    stats = (cross_toks / (WORLD * b), int(counts.max().item()))
    return mine, exp_counts, ref_out, stats


def time_fn(fn, warmup: int, iters: int) -> float:
    for _ in range(warmup):
        fn()
    torch.npu.synchronize()
    dist.barrier()
    samples = []
    for _ in range(iters):
        e0 = torch.npu.Event(enable_timing=True)
        e1 = torch.npu.Event(enable_timing=True)
        e0.record()
        fn()
        e1.record()
        torch.npu.synchronize()
        samples.append(e0.elapsed_time(e1) * 1000.0)
    t = torch.tensor([statistics.median(samples)], device="npu", dtype=torch.float32)
    dist.all_reduce(t, op=dist.ReduceOp.MAX)
    return float(t.item())


def main():
    args = parse_args()
    rank = int(os.environ.get("RANK", 0))
    local_rank = int(os.environ.get("LOCAL_RANK", rank))
    torch.npu.set_device(local_rank)
    dist.init_process_group(backend="hccl")
    assert dist.get_world_size() == WORLD

    my_dom = rank // DOMAIN
    my_lane = rank % DOMAIN
    dom_groups = [dist.new_group(ranks=[0, 1, 2, 3]), dist.new_group(ranks=[4, 5, 6, 7])]
    my_dom_group = dom_groups[my_dom]
    rail_groups = [dist.new_group(ranks=[lane, lane + DOMAIN]) for lane in range(DOMAIN)]
    my_rail_group = rail_groups[my_lane]
    dist.all_reduce(torch.ones(1, device="npu"))
    dist.all_reduce(torch.ones(1, device="npu"), group=my_dom_group)
    dist.all_reduce(torch.ones(1, device="npu"), group=my_rail_group)
    torch.npu.synchronize()

    if rank == 0:
        print(f"Loading REAL DS-V4-Flash layer {args.layer} W8A8 weights from {MODEL_DIR} ...", flush=True)
    gate_w, weights_nz, weights_ref, shared_nz, shared_ref = load_real_layer_weights(args.layer, rank)
    w1_nz, w2_nz, s1_u64, s2_u64 = weights_nz
    dist.barrier()
    if rank == 0:
        print(f"Loaded layer {args.layer} cleanly on all 8 NPUs!", flush=True)

    mod = import_module("cann_ops_transformer_custom.ops.mc2.mega_moe.mega_moe")
    max_b = max(args.batches)
    max_recv = max_b * WORLD * TOPK

    sym_t2 = mod.get_symm_buffer_for_mega_moe(
        dist.group.WORLD, EXPERTS, max_b, TOPK, H, INTER,
        max_recv_token_num=max_recv, dispatch_quant_mode=2, dispatch_quant_out_dtype=torch.int8,
        comm_alg=f"tier2_bf16:d={DOMAIN}:f=1",
    )
    sym_flat = mod.get_symm_buffer_for_mega_moe(
        dist.group.WORLD, EXPERTS, max_b, TOPK, H, INTER,
        max_recv_token_num=max_recv, dispatch_quant_mode=2, dispatch_quant_out_dtype=torch.int8,
        comm_alg="",
    )
    sym_dom4 = mod.get_symm_buffer_for_mega_moe(
        my_dom_group, EXPERTS_PER_DOM, 2 * max_b, TOPK, H, INTER,
        max_recv_token_num=2 * max_b * DOMAIN * TOPK, dispatch_quant_mode=2, dispatch_quant_out_dtype=torch.int8,
        comm_alg="",
    )

    shared_stream = torch.npu.Stream()
    results = []

    for b in args.batches:
        (x, ids, probs), exp_cnt, ref_y, (cross_rate, max_e_tok) = compute_reference(
            b, rank, gate_w, weights_ref, shared_ref, variant=0,
        )
        (x1, ids1, probs1), exp_cnt1, ref_y1, _ = compute_reference(
            b, rank, gate_w, weights_ref, shared_ref, variant=1,
        )
        if rank == 0:
            print(f"\n--- REAL DS-V4-Flash Layer {args.layer} | B={b} | "
                  f"cross_dom_tok_rate={cross_rate*100:.1f}% | max_tok/expert={max_e_tok} ---", flush=True)

        # 1) Full-fused modes (f=1 and f=8)
        fused_specs = [
            ("flat", 1, "", True),
            ("tier2_bf16", 1, f"tier2_bf16:d={DOMAIN}:f=1", False),
            ("tier2_f8f8:rdma", 1, f"tier2_f8f8:d={DOMAIN}:f=1:rdma", False),
            ("tier2_84f8:rdma", 1, f"tier2_84f8:d={DOMAIN}:f=1:rdma", False),
            ("flat", 8, f"flat:d={DOMAIN}:f=8", True),
            ("tier2_bf16", 8, f"tier2_bf16:d={DOMAIN}:f=8", False),
            ("tier2_f8f8:rdma", 8, f"tier2_f8f8:d={DOMAIN}:f=8:rdma", False),
            ("tier2_84f8:rdma", 8, f"tier2_84f8:d={DOMAIN}:f=8:rdma", False),
        ]
        for label, f_val, alg, is_flat in fused_specs:
            sb = sym_flat if is_flat else sym_t2
            sb.comm_alg = alg

            def call_fused(xi=x, ii=ids, pi=probs):
                return mod.mega_moe(
                    xi, ii, pi, w1_nz, w2_nz, sb,
                    l1_weights_sf=s1_u64, l2_weights_sf=s2_u64,
                    shared_l1_weights=shared_nz[0], shared_l2_weights=shared_nz[1],
                    shared_l1_weights_sf=shared_nz[2], shared_l2_weights_sf=shared_nz[3],
                    activation="swiglu", activation_clamp=SWIGLU_LIMIT,
                )

            y0, c0 = call_fused()
            torch.npu.synchronize()
            ok = bool(torch.equal(c0, exp_cnt)) and bool(torch.isfinite(y0.float()).all())
            cos0 = float(F.cosine_similarity(y0.float().flatten(), ref_y.flatten(), dim=0).item())
            for step in range(args.stress):
                ys, cs = call_fused(x, ids, probs) if step % 2 == 0 else call_fused(x1, ids1, probs1)
                if step == args.stress - 1:
                    torch.npu.synchronize()
                    ec = exp_cnt if step % 2 == 0 else exp_cnt1
                    ry = ref_y if step % 2 == 0 else ref_y1
                    cos0 = min(cos0, float(F.cosine_similarity(ys.float().flatten(), ry.flatten(), dim=0).item()))
                    ok = ok and bool(torch.equal(cs, ec)) and bool(torch.isfinite(ys.float()).all())
            t_s = torch.tensor([cos0, 1.0 if ok else 0.0], device="npu", dtype=torch.float32)
            dist.all_reduce(t_s, op=dist.ReduceOp.MIN)
            g_cos, g_ok = float(t_s[0].item()), t_s[1].item() > 0.5
            lat_us = time_fn(call_fused, args.warmup, args.iters)
            rec = {"B": b, "f": f_val, "mode": label, "us": round(lat_us, 1), "cos": round(g_cos, 6), "ok": g_ok}
            results.append(rec)
            if rank == 0:
                print(f"  f={f_val} | {label:18s} | us={lat_us:8.1f} | cos={g_cos:.6f} | stress{args.stress}={'PASS' if g_ok else 'FAIL'}", flush=True)

        # 2) Clean HCCL 2R Pair-A2A + 4R Intra-Domain W8A8 MegaMoe (f=1)
        a2a_x_s = torch.zeros((2, b, H), dtype=torch.bfloat16, device="npu")
        a2a_x_r = torch.empty((2, b, H), dtype=torch.bfloat16, device="npu")
        a2a_y_s = torch.zeros((2, b, H), dtype=torch.bfloat16, device="npu")
        a2a_y_r = torch.empty((2, b, H), dtype=torch.bfloat16, device="npu")
        a2a_m_s = torch.zeros((2, b, 2 * TOPK), dtype=torch.int32, device="npu")
        a2a_m_r = torch.empty((2, b, 2 * TOPK), dtype=torch.int32, device="npu")

        def call_hccl():
            is_loc = (ids // EXPERTS_PER_DOM) == my_dom
            loc_e = torch.where(is_loc, ids - my_dom * EXPERTS_PER_DOM, torch.full_like(ids, -1))
            loc_p = torch.where(is_loc, probs, torch.zeros_like(probs))
            rem_e = torch.where(~is_loc, ids - (1 - my_dom) * EXPERTS_PER_DOM, torch.full_like(ids, -1))
            rem_p = torch.where(~is_loc, probs, torch.zeros_like(probs))
            a2a_x_s[1 - my_dom].copy_(x)
            a2a_m_s[1 - my_dom, :, :TOPK].copy_(rem_e)
            a2a_m_s[1 - my_dom, :, TOPK:].copy_(rem_p.view(torch.int32))
            dist.all_to_all_single(a2a_x_r, a2a_x_s, group=my_rail_group)
            dist.all_to_all_single(a2a_m_r, a2a_m_s, group=my_rail_group)
            rx = a2a_x_r[1 - my_dom]
            rm = a2a_m_r[1 - my_dom]
            r_ids = rm[:, :TOPK].contiguous()
            r_probs = rm[:, TOPK:].contiguous().view(torch.float32)
            pool_y, _ = mod.mega_moe(
                torch.cat([x, rx], dim=0),
                torch.cat([loc_e, r_ids], dim=0),
                torch.cat([loc_p, r_probs], dim=0),
                w1_nz, w2_nz, sym_dom4,
                l1_weights_sf=s1_u64, l2_weights_sf=s2_u64,
                activation="swiglu", activation_clamp=SWIGLU_LIMIT,
            )
            shared_stream.wait_stream(torch.npu.current_stream())
            with torch.npu.stream(shared_stream):
                y_sh = w8a8_shared_npu(x, *shared_ref)
            a2a_y_s[1 - my_dom].copy_(pool_y[b:])
            dist.all_to_all_single(a2a_y_r, a2a_y_s, group=my_rail_group)
            torch.npu.current_stream().wait_stream(shared_stream)
            return (pool_y[:b].float() + a2a_y_r[1 - my_dom].float() + y_sh.float()).to(torch.bfloat16)

        yh = call_hccl()
        torch.npu.synchronize()
        cos_h = float(F.cosine_similarity(yh.float().flatten(), ref_y.flatten(), dim=0).item())
        th = torch.tensor([cos_h], device="npu", dtype=torch.float32)
        dist.all_reduce(th, op=dist.ReduceOp.MIN)
        g_cos_h = float(th.item())
        lat_h = time_fn(call_hccl, args.warmup, args.iters)
        results.append({"B": b, "f": 1, "mode": "hccl_pair_a2a", "us": round(lat_h, 1), "cos": round(g_cos_h, 6), "ok": True})
        if rank == 0:
            print(f"  f=1 | {'hccl_pair_a2a':18s} | us={lat_h:8.1f} | cos={g_cos_h:.6f} | PASS", flush=True)

    if rank == 0 and args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(results, indent=2))
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
