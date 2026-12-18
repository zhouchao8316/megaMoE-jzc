#!/usr/bin/env python3
"""
Real Multi-Node Atlas A5 (Ascend950 / arch35) MegaMoE DS-V4 Benchmark & Lowering Sweep.

Designed for REAL physical multi-server topologies (URMA / UBX / UBoE, no slow-net simulation):
  1. Verifies physical cross-server topology (topo_type in {1:URMA, 2:UBX, 3:UBoE}, server_num >= 2).
  2. Measures pure kernel empty-shell latency via NPUGraph + all-pad(-1) (with & without Shared Expert).
  3. Sweeps b_local = 1, 2, 4, 8, 16, 32, 64, 128, 256, 512 under NPUGraph (5 trials, max-rank critical path).
  4. On `server_dedup_autolower*`, stresses 20x alternating Prefill(b=256, 2-hop server_dedup) <->
     Decode(b=1 NPUGraph, auto-lowered 1-hop direct) on ONE shared SymmBuffer to verify zero deadlock/NaN.
  5. Saves reference outputs for numerical accuracy check (--summarize-dir compares all arms vs direct_bf16
     and prints the empirically optimal MEGAMOE_A5_SERVER_DEDUP_LOWER_MAX_BS crossover).
"""

import argparse
import json
import os
import statistics
from importlib import import_module
from pathlib import Path

import torch
import torch.distributed as dist
import torch.nn.functional as F


TOPO_NAMES = {0: "MTE(intra-supernode)", 1: "URMA", 2: "UBX", 3: "UBoE"}


def load_mega_moe_module():
    for mod_name in (
        "cann_ops_transformer_custom.ops.mc2.mega_moe.mega_moe",
        "cann_ops_transformer.ops.mc2.mega_moe.mega_moe",
    ):
        try:
            return import_module(mod_name), mod_name
        except ImportError:
            continue
    raise ImportError(
        "Could not import mega_moe from cann_ops_transformer_custom or cann_ops_transformer. "
        "Make sure OPP set_env.bash is sourced and torch_extension is installed."
    )


def make_mxfp8_weight_and_scale(out_dim: int, in_dim: int, weight_format: str, seed: int):
    import torch_npu

    assert in_dim % 64 == 0, f"in_dim ({in_dim}) must be divisible by 64 for A5 MXFP8 K64 scale pairs."
    g = torch.Generator(device="cpu")
    g.manual_seed(seed)
    w_f32 = torch.randn((out_dim, in_dim), generator=g, dtype=torch.float32).clamp_(-1.0, 1.0)
    w_fp8 = w_f32.to("npu").to(torch.float8_e4m3fn).contiguous()
    if weight_format == "nz":
        w_fp8 = torch_npu.npu_format_cast(w_fp8, 29)

    if not hasattr(torch, "float8_e8m0fnu"):
        raise RuntimeError("PyTorch build lacks torch.float8_e8m0fnu required for A5 MXFP8 weight scales.")
    # IEEE E8M0 raw byte 121 = 2^(121-127) = 2^-6 = 0.015625 (strictly finite, avoids any dot-product overflow)
    sf_u8 = torch.full((out_dim, in_dim // 64, 2), 121, dtype=torch.uint8, device="npu")
    sf_e8m0 = sf_u8.view(torch.float8_e8m0fnu).contiguous()
    return w_fp8, sf_e8m0


def bench_npugraph_multi(fn, warmup: int = 10, iters: int = 60, trials: int = 5):
    s = torch.npu.Stream()
    s.wait_stream(torch.npu.current_stream())
    with torch.npu.stream(s):
        for _ in range(warmup):
            fn()
    torch.npu.current_stream().wait_stream(s)
    torch.npu.synchronize()
    dist.barrier()

    g = torch.npu.NPUGraph()
    with torch.npu.graph(g):
        fn()
    torch.npu.synchronize()
    dist.barrier()

    for _ in range(5):
        g.replay()
    torch.npu.synchronize()
    dist.barrier()

    world = dist.get_world_size()
    vals = []
    for _ in range(trials):
        dist.barrier()
        e0 = torch.npu.Event(enable_timing=True)
        e1 = torch.npu.Event(enable_timing=True)
        e0.record()
        for _ in range(iters):
            g.replay()
        e1.record()
        e1.synchronize()
        us = e0.elapsed_time(e1) * 1000.0 / iters
        t = torch.tensor([us], dtype=torch.float32, device="npu")
        all_t = [torch.zeros(1, dtype=torch.float32, device="npu") for _ in range(world)]
        dist.all_gather(all_t, t)
        vals.append(max(x.item() for x in all_t))
    return round(statistics.mean(vals), 1), round(statistics.stdev(vals) if len(vals) > 1 else 0.0, 1)


def summarize_results(out_dir: Path):
    arms = [
        "direct_bf16",
        "direct_fp8",
        "server_dedup_nolower",
        "server_dedup_autolower",
        "server_dedup_autolower_fp8",
    ]
    loaded = {}
    for a in arms:
        p = out_dir / f"a5_{a}.json"
        if p.exists():
            loaded[a] = json.loads(p.read_text())

    if not loaded:
        print(f"No result JSONs found in {out_dir}")
        return

    any_meta = next(iter(loaded.values()))["meta"]
    print("\n" + "=" * 92)
    print(
        f"A5 Multi-Node MegaMoE Summary | SoC={any_meta['soc_name']} | EP={any_meta['ep_world_size']} "
        f"({any_meta['server_num']} servers x {any_meta['rank_num_per_server']} ranks) | "
        f"topo={any_meta['topo_name']} | fmt={any_meta['weight_format']}"
    )
    print("=" * 92)

    present = [a for a in arms if a in loaded]
    hdr = f"{'Case / b_local':<20s} | " + " | ".join(f"{a:>24s}" for a in present)
    print(hdr)
    print("-" * len(hdr))

    for shell_key in ("shell_noshared", "shell_shared"):
        row = f"{shell_key:<20s} | "
        cells = []
        for a in present:
            v = loaded[a]["shell_us"].get(shell_key)
            cells.append(f"{v[0]:7.1f} +- {v[1]:4.1f} us" if v else f"{'N/A':>24s}")
        print(row + " | ".join(f"{c:>24s}" for c in cells))

    all_bs = sorted({int(k) for a in present for k in loaded[a]["blocal_us"].keys()})
    for b in all_bs:
        row = f"{f'b_local={b}':<20s} | "
        cells = []
        for a in present:
            v = loaded[a]["blocal_us"].get(str(b))
            cells.append(f"{v[0]:7.1f} +- {v[1]:4.1f} us" if v else f"{'N/A':>24s}")
        print(row + " | ".join(f"{c:>24s}" for c in cells))

    if "direct_bf16" in loaded and "server_dedup_nolower" in loaded:
        rec_lower = 0
        for b in all_bs:
            d_us = loaded["direct_bf16"]["blocal_us"].get(str(b), [1e9])[0]
            s_us = loaded["server_dedup_nolower"]["blocal_us"].get(str(b), [1e9])[0]
            if d_us < s_us:
                rec_lower = b
        print(
            f"\n>>> Empirical Crossover (1-hop direct_bf16 vs 2-hop server_dedup_nolower): "
            f"1-hop direct wins up to b_local={rec_lower} -> "
            f"Recommended MEGAMOE_A5_SERVER_DEDUP_LOWER_MAX_BS={rec_lower}"
        )

    if "direct_fp8" in loaded and "server_dedup_nolower" in loaded:
        rec_fp8 = 0
        for b in all_bs:
            d_us = loaded["direct_fp8"]["blocal_us"].get(str(b), [1e9])[0]
            s_us = loaded["server_dedup_nolower"]["blocal_us"].get(str(b), [1e9])[0]
            if d_us < s_us:
                rec_fp8 = b
        print(
            f">>> Empirical Crossover (1-hop direct_fp8 vs 2-hop server_dedup_nolower): "
            f"1-hop FP8 Combine wins up to b_local={rec_fp8} "
            f"(use MEGAMOE_A5_SERVER_DEDUP_LOWER_MAX_BS={rec_fp8} MEGAMOE_A5_LOWER_COMBINE_QUANT_MODE=4)"
        )

    print("\n=== Numerical Accuracy vs direct_bf16 (rank 0) ===")
    for b in (1, 16, 256):
        ref_pt = out_dir / f"acc_direct_bf16_b{b}.pt"
        if not ref_pt.exists():
            continue
        ref = torch.load(ref_pt).float()
        for a in present:
            if a == "direct_bf16":
                continue
            cand_pt = out_dir / f"acc_{a}_b{b}.pt"
            if not cand_pt.exists():
                continue
            y = torch.load(cand_pt).float()
            cos = F.cosine_similarity(ref.flatten(), y.flatten(), dim=0).item()
            rel = (y - ref).norm().item() / max(ref.norm().item(), 1e-6)
            mx = (y - ref).abs().max().item()
            bad = bool(torch.isnan(y).any().item() or torch.isinf(y).any().item())
            print(f"  b_local={b:<4d} {a:<27s}: cos={cos:.6f} rel_l2={rel:.5f} max_abs={mx:.4f} nan_inf={bad}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--arm",
        choices=[
            "direct_bf16",
            "direct_fp8",
            "server_dedup_nolower",
            "server_dedup_autolower",
            "server_dedup_autolower_fp8",
        ],
        default="server_dedup_autolower",
    )
    parser.add_argument("--hidden", type=int, default=4096)
    parser.add_argument("--inter", type=int, default=2048)
    parser.add_argument("--experts", type=int, default=256)
    parser.add_argument("--topk", type=int, default=6)
    parser.add_argument("--max-bs", type=int, default=512)
    parser.add_argument("--bs-list", type=str, default="1,2,4,8,16,32,64,128,256,512")
    parser.add_argument("--weight-format", choices=["nd", "nz"], default="nz")
    parser.add_argument("--no-shared", action="store_true")
    parser.add_argument("--trials", type=int, default=5)
    parser.add_argument("--out-dir", type=str, default="/tmp/a5_megamoe_sweep")
    parser.add_argument("--summarize-only", action="store_true")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    if args.summarize_only:
        summarize_results(out_dir)
        return

    import torch_npu  # noqa: F401

    # Configure A5 Host Tiling lowering env vars BEFORE any operator call in this process
    if args.arm == "server_dedup_nolower":
        os.environ["MEGAMOE_A5_SERVER_DEDUP_LOWER_MAX_BS"] = "0"
        os.environ.pop("MEGAMOE_A5_LOWER_COMBINE_QUANT_MODE", None)
        combine_comm_mode, combine_quant_mode = 2, 0
    elif args.arm == "server_dedup_autolower":
        os.environ.setdefault("MEGAMOE_A5_SERVER_DEDUP_LOWER_MAX_BS", "16")
        os.environ["MEGAMOE_A5_LOWER_COMBINE_QUANT_MODE"] = "0"
        combine_comm_mode, combine_quant_mode = 2, 0
    elif args.arm == "server_dedup_autolower_fp8":
        os.environ.setdefault("MEGAMOE_A5_SERVER_DEDUP_LOWER_MAX_BS", "32")
        os.environ["MEGAMOE_A5_LOWER_COMBINE_QUANT_MODE"] = "4"
        combine_comm_mode, combine_quant_mode = 2, 0
    elif args.arm == "direct_fp8":
        combine_comm_mode, combine_quant_mode = 0, 4
    else:  # direct_bf16
        combine_comm_mode, combine_quant_mode = 0, 0

    dist.init_process_group(backend="hccl")
    rank = dist.get_rank()
    world = dist.get_world_size()
    local_rank = int(os.environ.get("LOCAL_RANK", rank % max(torch.npu.device_count(), 1)))
    torch.npu.set_device(local_rank)
    torch.npu.config.allow_internal_format = True
    dist.all_reduce(torch.ones(1, device="npu"))
    torch.npu.synchronize()

    soc_name = torch.npu.get_device_name()
    mod, mod_path = load_mega_moe_module()

    H, INTER, EXPERTS, TOPK = args.hidden, args.inter, args.experts, args.topk
    assert EXPERTS % world == 0, f"EXPERTS ({EXPERTS}) must be divisible by world_size ({world})"
    epr = EXPERTS // world
    bs_list = [int(x) for x in args.bs_list.split(",") if x.strip() and int(x) <= args.max_bs]

    w1, s1, w2, s2 = [], [], [], []
    for e in range(epr):
        we1, se1 = make_mxfp8_weight_and_scale(2 * INTER, H, args.weight_format, 1000 + rank * 100 + e)
        we2, se2 = make_mxfp8_weight_and_scale(H, INTER, args.weight_format, 5000 + rank * 100 + e)
        w1.append(we1)
        s1.append(se1)
        w2.append(we2)
        s2.append(se2)

    sw1, ss1 = make_mxfp8_weight_and_scale(2 * INTER, H, args.weight_format, 9001)
    sw2, ss2 = make_mxfp8_weight_and_scale(H, INTER, args.weight_format, 9002)
    kw_sh = (
        {}
        if args.no_shared
        else {
            "shared_l1_weights": [sw1],
            "shared_l2_weights": [sw2],
            "shared_l1_weights_sf": [ss1],
            "shared_l2_weights_sf": [ss2],
        }
    )

    sym = mod.get_symm_buffer_for_mega_moe(
        dist.group.WORLD,
        EXPERTS,
        args.max_bs,
        TOPK,
        H,
        INTER,
        max_recv_token_num=0,
        dispatch_quant_mode=4,
        dispatch_quant_out_dtype=torch.float8_e4m3fn,
        combine_quant_mode=combine_quant_mode,
        combine_comm_mode=combine_comm_mode,
        topk_weights_type=0,
    )

    topo_type = int(getattr(sym, "topo_type", -1))
    ranks_per_srv = int(getattr(sym, "rank_num_per_server", world) or world)
    server_num = (world + ranks_per_srv - 1) // ranks_per_srv
    topo_name = TOPO_NAMES.get(topo_type, f"UNKNOWN({topo_type})")

    if rank == 0:
        print(
            f"\n[A5 INIT arm={args.arm}] soc={soc_name} | mod={mod_path} | EP={world} "
            f"({server_num} servers x {ranks_per_srv} ranks/server) | topo_type={topo_type} ({topo_name}) | "
            f"ccl_buf={sym.ccl_buffer_size // (1024 * 1024)} MB | combine_comm={combine_comm_mode} "
            f"combine_quant={combine_quant_mode} | lower_env={os.environ.get('MEGAMOE_A5_SERVER_DEDUP_LOWER_MAX_BS', 'default(16)')}",
            flush=True,
        )
        if server_num <= 1 or topo_type == 0:
            print(
                "[WARN] Detected single-server / MTE topology (server_num <= 1 or topo_type == 0)! "
                "For real cross-server URMA/UBoE testing, launch torchrun across >= 2 physical A5 nodes.",
                flush=True,
            )

    result = {
        "arm": args.arm,
        "meta": {
            "soc_name": soc_name,
            "ep_world_size": world,
            "rank_num_per_server": ranks_per_srv,
            "server_num": server_num,
            "topo_type": topo_type,
            "topo_name": topo_name,
            "ccl_buffer_mb": sym.ccl_buffer_size // (1024 * 1024),
            "weight_format": args.weight_format,
            "lower_max_bs_env": os.environ.get("MEGAMOE_A5_SERVER_DEDUP_LOWER_MAX_BS", "16"),
            "lower_combine_quant_env": os.environ.get("MEGAMOE_A5_LOWER_COMBINE_QUANT_MODE", "0"),
        },
        "shell_us": {},
        "blocal_us": {},
    }

    # 1) Pure Empty-Shell Diagnostic (b_local=1, all topk_ids = -1)
    x_pad = torch.randn((1, H), dtype=torch.bfloat16, device="npu")
    ids_pad = torch.full((1, TOPK), -1, dtype=torch.int32, device="npu")
    probs_pad = torch.full((1, TOPK), 1.0 / TOPK, dtype=torch.float32, device="npu")

    result["shell_us"]["shell_noshared"] = list(
        bench_npugraph_multi(
            lambda: mod.mega_moe(
                x_pad,
                ids_pad,
                probs_pad,
                w1,
                w2,
                sym,
                l1_weights_sf=s1,
                l2_weights_sf=s2,
                activation="swiglu",
                num_max_tokens_per_rank=1,
            ),
            iters=80,
            trials=args.trials,
        )
    )
    if kw_sh:
        result["shell_us"]["shell_shared"] = list(
            bench_npugraph_multi(
                lambda: mod.mega_moe(
                    x_pad,
                    ids_pad,
                    probs_pad,
                    w1,
                    w2,
                    sym,
                    l1_weights_sf=s1,
                    l2_weights_sf=s2,
                    activation="swiglu",
                    num_max_tokens_per_rank=1,
                    **kw_sh,
                ),
                iters=80,
                trials=args.trials,
            )
        )

    # 2) Full b_local Sweep (passing per-step num_max_tokens_per_rank=b_loc on the shared max_bs SymmBuffer!)
    for b_loc in bs_list:
        g_cpu = torch.Generator(device="cpu")
        g_cpu.manual_seed(777 + rank + b_loc * 100)
        x = torch.randn((b_loc, H), generator=g_cpu, dtype=torch.float32).to("npu").to(torch.bfloat16).contiguous()
        # Sample distinct top-K experts per token (required by A5 URMA bitmask contract)
        scores = torch.rand((b_loc, EXPERTS), generator=g_cpu, dtype=torch.float32)
        _, ids_cpu = torch.topk(scores, k=TOPK, dim=-1)
        ids = ids_cpu.to(torch.int32).to("npu").contiguous()
        probs = torch.full((b_loc, TOPK), 1.0 / TOPK, dtype=torch.float32, device="npu")

        iters = 80 if b_loc <= 16 else (40 if b_loc <= 128 else 20)
        m_us, sd_us = bench_npugraph_multi(
            lambda: mod.mega_moe(
                x,
                ids,
                probs,
                w1,
                w2,
                sym,
                l1_weights_sf=s1,
                l2_weights_sf=s2,
                activation="swiglu",
                num_max_tokens_per_rank=b_loc,
                **kw_sh,
            ),
            iters=iters,
            trials=args.trials,
        )
        result["blocal_us"][str(b_loc)] = [m_us, sd_us]

        if b_loc in (1, 16, 256):
            y_out, _ = mod.mega_moe(
                x,
                ids,
                probs,
                w1,
                w2,
                sym,
                l1_weights_sf=s1,
                l2_weights_sf=s2,
                activation="swiglu",
                num_max_tokens_per_rank=b_loc,
                **kw_sh,
            )
            torch.npu.synchronize()
            has_bad = bool(torch.isnan(y_out).any().item() or torch.isinf(y_out).any().item())
            result.setdefault("nan_inf", {})[str(b_loc)] = has_bad
            if rank == 0:
                torch.save(y_out.cpu(), out_dir / f"acc_{args.arm}_b{b_loc}.pt")

    # 3) Shared-SymmBuffer 20x Alternating Prefill(b=min(256,max_bs)) <-> Decode(b=1 NPUGraph) Stress Test
    if args.arm.startswith("server_dedup_autolower"):
        b_pre = min(256, args.max_bs)
        g_p = torch.Generator(device="cpu").manual_seed(4242 + rank)
        xp = torch.randn((b_pre, H), generator=g_p, dtype=torch.float32).to("npu").to(torch.bfloat16).contiguous()
        _, ip_cpu = torch.topk(torch.rand((b_pre, EXPERTS), generator=g_p), k=TOPK, dim=-1)
        ip = ip_cpu.to(torch.int32).to("npu").contiguous()
        pp = torch.full((b_pre, TOPK), 1.0 / TOPK, dtype=torch.float32, device="npu")

        g_d = torch.Generator(device="cpu").manual_seed(1313 + rank)
        xd = torch.randn((1, H), generator=g_d, dtype=torch.float32).to("npu").to(torch.bfloat16).contiguous()
        _, id_cpu = torch.topk(torch.rand((1, EXPERTS), generator=g_d), k=TOPK, dim=-1)
        idd = id_cpu.to(torch.int32).to("npu").contiguous()
        pd = torch.full((1, TOPK), 1.0 / TOPK, dtype=torch.float32, device="npu")

        for _ in range(3):
            mod.mega_moe(xd, idd, pd, w1, w2, sym, l1_weights_sf=s1, l2_weights_sf=s2, activation="swiglu", num_max_tokens_per_rank=1, **kw_sh)
        torch.npu.synchronize()
        dist.barrier()

        gd = torch.npu.NPUGraph()
        with torch.npu.graph(gd):
            yd, _ = mod.mega_moe(xd, idd, pd, w1, w2, sym, l1_weights_sf=s1, l2_weights_sf=s2, activation="swiglu", num_max_tokens_per_rank=1, **kw_sh)
        torch.npu.synchronize()
        dist.barrier()

        for _ in range(20):
            yp, _ = mod.mega_moe(xp, ip, pp, w1, w2, sym, l1_weights_sf=s1, l2_weights_sf=s2, activation="swiglu", num_max_tokens_per_rank=b_pre, **kw_sh)
            gd.replay()
        torch.npu.synchronize()
        dist.barrier()
        result["alt_stress_20x_nan_inf"] = bool(
            torch.isnan(yd).any().item() or torch.isnan(yp).any().item() or torch.isinf(yd).any().item() or torch.isinf(yp).any().item()
        )

    if rank == 0:
        out_path = out_dir / f"a5_{args.arm}.json"
        out_path.write_text(json.dumps(result, indent=2))
        print(
            f"[A5 DONE arm={args.arm}] shell={result['shell_us']} | blocal={ {k: v[0] for k, v in result['blocal_us'].items()} } "
            f"| alt_nan={result.get('alt_stress_20x_nan_inf', 'N/A')}",
            flush=True,
        )

    sym.destroy()
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
