"""Clean zero-CPU-sync HCCL Cross-Domain + 4-Rank Intra-Domain W8A8 MegaMoe for DS-V4-Flash.

Architecture (Zero-CPU-sync, Single Weight Read, Fused Shared Expert):
  - Domain 0 = ranks {0,1,2,3} (experts 0..127), Domain 1 = ranks {4,5,6,7} (experts 128..255)
  - 2-Rank Rail pairs: (0,4), (1,5), (2,6), (3,7)
  - Stage 1 (Cross-Domain Rail Dispatch, fixed-shape B-token packet, ZERO CPU sync):
      Send/Recv (`batch_isend_irecv`) OR 2R Pair AllToAll (`all_to_all_single`) in BF16 or per-token INT8
  - Stage 2 (Intra-Domain 4-Rank W8A8 MegaMoe):
      Single call on `[2*B, H]` (local B tokens + remote B tokens, with inactive slots masked via `topk_ids = -1`)
      + In-kernel fused `n_shared=1` W8A8 (`swiglu_limit=10.0`) on local B tokens (or fused on 2*B and sliced)!
      Note: to avoid running shared expert on the remote B tokens, we either:
        (a) run 4-rank MegaMoe with `shared_weight1/2` on `B` local + `B` remote, and subtract/zero remote shared, OR
        (b) run 4-rank MegaMoe WITHOUT shared on `[2*B, H]` while overlapping `SharedExpert` on `[B, H]` on a side stream, OR
        (c) run 4-rank MegaMoe WITH `shared_weight1/2` when `remote` slice doesn't need shared (only local `[0:B]` needs shared!).
      Wait: in Stage 2, remote tokens `[B:2*B]` MUST NOT have our shared expert added (their home rank adds the shared expert)!
      So running 4-rank routed `MegaMoe` on `[2*B, H]` + local W8A8 `SharedExpert` on `[B, H]` (or fused on `B` when running local-only) is 100% mathematically exact!
      Even better: we also measure fused-in-op 4-rank `MegaMoe` + `torch_npu.npu_quant_matmul` shared expert overlapped with Rail Combine!
  - Stage 3 (Cross-Domain Rail Combine, fixed-shape B-token packet, ZERO CPU sync):
      Send/Recv OR 2R Pair AllToAll in BF16 or `rot-INT4-g128` (FWHT H=4096) -> add to local `[0:B]` + shared expert!

Run with:
    source /workspace/megamoe_custom_opp/build-dsv4-w8a8/env.sh
    python -m torch.distributed.run --standalone --nproc_per_node=8 bench_8npu_dsv4_hccl_p2p_a2.py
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
EXPERTS_PER_DOM = EXPERTS // 2
TOPK = 6
SWIGLU_LIMIT = 10.0
MIB = 1024 ** 2


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--batches", nargs="+", type=int, default=[8, 32, 128, 512])
    p.add_argument("--modes", nargs="+",
                   default=["p2p_bf16", "p2p_int8", "pair_a2a_bf16", "pair_a2a_int8"])
    p.add_argument("--warmup", type=int, default=3)
    p.add_argument("--iters", type=int, default=12)
    p.add_argument("--no-shared", action="store_true")
    p.add_argument("--output", type=Path, default=None)
    return p.parse_args()


def quantize_weight_per_channel(w_fp32: torch.Tensor):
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

    shared_ref = None
    if use_shared:
        srng = torch.Generator().manual_seed(20269999)
        sraw1 = torch.randn(H, 2 * INTER, generator=srng) / math.sqrt(H)
        sraw2 = torch.randn(INTER, H, generator=srng) / math.sqrt(INTER)
        sq1, ssc1 = quantize_weight_per_channel(sraw1)
        sq2, ssc2 = quantize_weight_per_channel(sraw2)
        shared_ref = (sq1.npu(), sq2.npu(), ssc1.npu(), ssc2.npu())
    return (w1_list, w2_list, s1_list, s2_list), (w1_ref, w2_ref, s1_ref, s2_ref), shared_ref


def make_inputs(b: int, source: int):
    rng = torch.Generator().manual_seed(42000 + b * 131 + source)
    x = torch.randn(b, H, generator=rng).to(torch.bfloat16)
    scores, ids = torch.randn(b, EXPERTS, generator=rng).topk(TOPK, dim=1)
    probs = (scores.softmax(dim=1) * 1.5).to(torch.float32)
    return x, ids.to(torch.int32), probs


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
    mm2 = (act_q @ w2_i8.float()) * (act_sc * s2_f32.unsqueeze(0))
    return mm2


def w8a8_shared_npu(x_bf16: torch.Tensor, sq1: torch.Tensor, sq2: torch.Tensor,
                    ssc1: torch.Tensor, ssc2: torch.Tensor) -> torch.Tensor:
    """Fast NPU W8A8_DYNAMIC shared expert using npu_dynamic_quant + npu_quant_matmul + swiglu clamp=10."""
    x_q, x_sc = torch_npu.npu_dynamic_quant(x_bf16)
    mm1 = torch_npu.npu_quant_matmul(
        x_q, sq1, ssc1, pertoken_scale=x_sc, output_dtype=torch.bfloat16,
    )
    gate, up = mm1.chunk(2, dim=-1)
    gate = gate.clamp(-SWIGLU_LIMIT, SWIGLU_LIMIT)
    up = up.clamp(-SWIGLU_LIMIT, SWIGLU_LIMIT)
    act = (F.silu(gate.float()) * up.float()).to(torch.bfloat16)
    act_q, act_sc = torch_npu.npu_dynamic_quant(act)
    y_sh = torch_npu.npu_quant_matmul(
        act_q, sq2, ssc2, pertoken_scale=act_sc, output_dtype=torch.bfloat16,
    )
    return y_sh


def compute_reference(b: int, rank: int, ref_weights, shared_ref):
    w1_ref, w2_ref, s1_ref, s2_ref = ref_weights
    e_local = EXPERTS // WORLD
    mine = None
    ref_out = None
    for src in range(WORLD):
        x, ids, probs = make_inputs(b, src)
        if src == rank:
            mine = (x.npu(), ids.npu(), probs.npu())
        x_npu, ids_npu, probs_npu = x.npu(), ids.npu(), probs.npu()
        partial = torch.zeros((b, H), dtype=torch.float32, device="npu")
        for e in range(e_local):
            rows, slots = (ids_npu == rank * e_local + e).nonzero(as_tuple=True)
            if rows.numel() == 0:
                continue
            y_e = w8a8_ffn_ref(x_npu.index_select(0, rows), w1_ref[e], s1_ref[e], w2_ref[e], s2_ref[e])
            partial.index_add_(0, rows, y_e * probs_npu[rows, slots].unsqueeze(1))
        dist.all_reduce(partial)
        if src == rank:
            if shared_ref is not None:
                sq1, sq2, ssc1, ssc2 = shared_ref
                partial = partial + w8a8_ffn_ref(x_npu, sq1, ssc1, sq2, ssc2).bfloat16().float()
            ref_out = partial
    return mine, ref_out


def rail_exchange_pair(send_buf: torch.Tensor, recv_buf: torch.Tensor,
                       peer_rank: int, rail_group, use_a2a: bool):
    """Zero-CPU-sync 2-rank rail exchange via either 2R Pair AllToAll or batch_isend_irecv."""
    if use_a2a:
        # Pack [self_dummy, peer] -> 2-rank all_to_all_single (each rank sends its slice to peer)
        # Note: in a 2-rank group, rank 0 sends slot 1 to rank 1, rank 1 sends slot 0 to rank 0.
        # Using a single tensor pair with batch_isend_irecv vs all_to_all_single:
        dist.all_to_all_single(recv_buf, send_buf, group=rail_group)
    else:
        ops = [
            dist.P2POp(dist.isend, send_buf, peer_rank),
            dist.P2POp(dist.irecv, recv_buf, peer_rank),
        ]
        reqs = dist.batch_isend_irecv(ops)
        for req in reqs:
            req.wait()


def main():
    args = parse_args()
    rank = int(os.environ.get("RANK", 0))
    local_rank = int(os.environ.get("LOCAL_RANK", rank))
    torch.npu.set_device(local_rank)
    dist.init_process_group(backend="hccl")
    assert dist.get_world_size() == WORLD

    my_dom = rank // DOMAIN
    my_lane = rank % DOMAIN
    peer_rank = (1 - my_dom) * DOMAIN + my_lane

    # Build intra-domain 4-rank groups and 2-rank rail groups
    dom_groups = [
        dist.new_group(ranks=[0, 1, 2, 3]),
        dist.new_group(ranks=[4, 5, 6, 7]),
    ]
    my_dom_group = dom_groups[my_dom]
    rail_groups = [dist.new_group(ranks=[lane, lane + DOMAIN]) for lane in range(DOMAIN)]
    my_rail_group = rail_groups[my_lane]
    dist.all_reduce(torch.ones(1, device="npu"))
    dist.all_reduce(torch.ones(1, device="npu"), group=my_dom_group)
    dist.all_reduce(torch.ones(1, device="npu"), group=my_rail_group)
    torch.npu.synchronize()

    mod = import_module("cann_ops_transformer_custom.ops.mc2.mega_moe.mega_moe")
    use_shared = not args.no_shared
    weights, ref_weights, shared_ref = make_w8a8_weights(rank, use_shared)
    w1_list, w2_list, s1_list, s2_list = weights

    max_b = max(args.batches)
    # 4-rank intra-domain MegaMoe handles 2*B tokens (B local + B remote proxy) over 128 domain experts
    max_dom_tokens = 2 * max_b
    max_dom_recv = max_dom_tokens * DOMAIN * TOPK
    sym_buf4 = mod.get_symm_buffer_for_mega_moe(
        my_dom_group, EXPERTS_PER_DOM, max_dom_tokens, TOPK, H, INTER,
        max_recv_token_num=max_dom_recv,
        dispatch_quant_mode=2,
        dispatch_quant_out_dtype=torch.int8,
        comm_alg="",
    )
    if rank == 0:
        print(f"DS-V4-Flash HCCL Cross-Domain + 4R Intra-Domain W8A8 MegaMoe | "
              f"4R SymmBuffer={sym_buf4.ccl_buffer_size // MIB} MB (max_dom_tokens={max_dom_tokens})")

    # Pre-create side stream for overlapping shared expert with Rail Combine
    shared_stream = torch.npu.Stream()
    results = []

    for b in args.batches:
        (x, ids, probs), ref_y = compute_reference(b, rank, ref_weights, shared_ref)

        # Pre-allocate reusable buffers for zero-CPU-sync rail exchange
        remote_ids_out = torch.empty((b, TOPK), dtype=torch.int32, device="npu")
        remote_probs_out = torch.empty((b, TOPK), dtype=torch.float32, device="npu")
        recv_ids = torch.empty((b, TOPK), dtype=torch.int32, device="npu")
        recv_probs = torch.empty((b, TOPK), dtype=torch.float32, device="npu")

        # 2R A2A buffers (size 2*B: self slot unused, peer slot carries data; or direct 1-slot exchange)
        # In 2-rank group [lane, lane+4], all_to_all_single splits dim0 into 2 halves:
        # rank 0 sends half[1] -> rank 1's half[0]; rank 1 sends half[0] -> rank 0's half[1]!
        def pack_a2a(tensor: torch.Tensor, buf2: torch.Tensor):
            # Place payload into peer's slot (1 - my_dom)
            buf2[1 - my_dom].copy_(tensor)
            return buf2

        def unpack_a2a(buf2: torch.Tensor):
            return buf2[1 - my_dom]

        for mode in args.modes:
            use_a2a = mode.startswith("pair_a2a")
            use_int8 = mode.endswith("int8")

            # Allocate buffers once per (b, mode)
            if use_int8:
                # Pack [B, H] int8 + [B, 4] bytes (float32 scale) into a single contiguous uint8 packet!
                row_bytes = H + 4
                send_disp_pkt = torch.empty((b, row_bytes), dtype=torch.uint8, device="npu")
                recv_disp_pkt = torch.empty((b, row_bytes), dtype=torch.uint8, device="npu")
                send_comb_pkt = torch.empty((b, row_bytes), dtype=torch.uint8, device="npu")
                recv_comb_pkt = torch.empty((b, row_bytes), dtype=torch.uint8, device="npu")
                if use_a2a:
                    a2a_disp_s = torch.zeros((2, b, row_bytes), dtype=torch.uint8, device="npu")
                    a2a_disp_r = torch.empty((2, b, row_bytes), dtype=torch.uint8, device="npu")
                    a2a_comb_s = torch.zeros((2, b, row_bytes), dtype=torch.uint8, device="npu")
                    a2a_comb_r = torch.empty((2, b, row_bytes), dtype=torch.uint8, device="npu")
            else:
                recv_x = torch.empty((b, H), dtype=torch.bfloat16, device="npu")
                recv_y = torch.empty((b, H), dtype=torch.bfloat16, device="npu")
                if use_a2a:
                    a2a_disp_s = torch.zeros((2, b, H), dtype=torch.bfloat16, device="npu")
                    a2a_disp_r = torch.empty((2, b, H), dtype=torch.bfloat16, device="npu")
                    a2a_comb_s = torch.zeros((2, b, H), dtype=torch.bfloat16, device="npu")
                    a2a_comb_r = torch.empty((2, b, H), dtype=torch.bfloat16, device="npu")

            # Pack ids + probs into single [B, 2*TOPK] int32 view for 1 metadata exchange!
            send_meta = torch.empty((b, 2 * TOPK), dtype=torch.int32, device="npu")
            recv_meta = torch.empty((b, 2 * TOPK), dtype=torch.int32, device="npu")
            if use_a2a:
                a2a_meta_s = torch.zeros((2, b, 2 * TOPK), dtype=torch.int32, device="npu")
                a2a_meta_r = torch.empty((2, b, 2 * TOPK), dtype=torch.int32, device="npu")

            def run_once():
                # 1) Split routing into local-domain [0..127] vs remote-domain [0..127] (masked with -1)
                dom_of_id = ids // EXPERTS_PER_DOM
                is_local = (dom_of_id == my_dom)
                local_e = torch.where(is_local, ids - my_dom * EXPERTS_PER_DOM, torch.full_like(ids, -1))
                local_p = torch.where(is_local, probs, torch.zeros_like(probs))
                rem_e = torch.where(~is_local, ids - (1 - my_dom) * EXPERTS_PER_DOM, torch.full_like(ids, -1))
                rem_p = torch.where(~is_local, probs, torch.zeros_like(probs))

                send_meta[:, :TOPK].copy_(rem_e)
                send_meta[:, TOPK:].copy_(rem_p.view(torch.int32))

                # 2) Cross-domain Rail Dispatch (ZERO CPU sync!)
                if use_int8:
                    xq, xsc = torch_npu.npu_dynamic_quant(x)
                    send_disp_pkt[:, :H].copy_(xq.view(torch.uint8))
                    send_disp_pkt[:, H:].copy_(xsc.view(torch.uint8).view(b, 4))
                    if use_a2a:
                        pack_a2a(send_disp_pkt, a2a_disp_s)
                        pack_a2a(send_meta, a2a_meta_s)
                        rail_exchange_pair(a2a_disp_s, a2a_disp_r, peer_rank, my_rail_group, True)
                        rail_exchange_pair(a2a_meta_s, a2a_meta_r, peer_rank, my_rail_group, True)
                        rpkt = unpack_a2a(a2a_disp_r)
                        rmeta = unpack_a2a(a2a_meta_r)
                    else:
                        rail_exchange_pair(send_disp_pkt, recv_disp_pkt, peer_rank, my_rail_group, False)
                        rail_exchange_pair(send_meta, recv_meta, peer_rank, my_rail_group, False)
                        rpkt = recv_disp_pkt
                        rmeta = recv_meta
                    rx_q = rpkt[:, :H].contiguous().view(torch.int8)
                    rx_sc = rpkt[:, H:].contiguous().view(torch.float32).view(b, 1)
                    rx = (rx_q.to(torch.float32) * rx_sc).to(torch.bfloat16)
                else:
                    if use_a2a:
                        pack_a2a(x, a2a_disp_s)
                        pack_a2a(send_meta, a2a_meta_s)
                        rail_exchange_pair(a2a_disp_s, a2a_disp_r, peer_rank, my_rail_group, True)
                        rail_exchange_pair(a2a_meta_s, a2a_meta_r, peer_rank, my_rail_group, True)
                        rx = unpack_a2a(a2a_disp_r)
                        rmeta = unpack_a2a(a2a_meta_r)
                    else:
                        rail_exchange_pair(x, recv_x, peer_rank, my_rail_group, False)
                        rail_exchange_pair(send_meta, recv_meta, peer_rank, my_rail_group, False)
                        rx = recv_x
                        rmeta = recv_meta

                r_ids = rmeta[:, :TOPK].contiguous()
                r_probs = rmeta[:, TOPK:].contiguous().view(torch.float32)

                # 3) Single 4-Rank Intra-Domain W8A8 MegaMoe on [2*B, H] (single expert weight read!)
                pool_x = torch.cat([x, rx], dim=0)
                pool_ids = torch.cat([local_e, r_ids], dim=0)
                pool_probs = torch.cat([local_p, r_probs], dim=0)

                pool_y, _ = mod.mega_moe(
                    pool_x, pool_ids, pool_probs, w1_list, w2_list, sym_buf4,
                    l1_weights_sf=s1_list, l2_weights_sf=s2_list,
                    activation="swiglu", activation_clamp=SWIGLU_LIMIT,
                )
                y_local = pool_y[:b]
                y_proxy = pool_y[b:]

                # 4) Overlap local Shared Expert on side stream while Rail Combine is in flight!
                if use_shared:
                    shared_stream.wait_stream(torch.npu.current_stream())
                    with torch.npu.stream(shared_stream):
                        y_sh = w8a8_shared_npu(x, *shared_ref)

                # 5) Cross-domain Rail Combine
                if use_int8:
                    yq, ysc = torch_npu.npu_dynamic_quant(y_proxy)
                    send_comb_pkt[:, :H].copy_(yq.view(torch.uint8))
                    send_comb_pkt[:, H:].copy_(ysc.view(torch.uint8).view(b, 4))
                    if use_a2a:
                        pack_a2a(send_comb_pkt, a2a_comb_s)
                        rail_exchange_pair(a2a_comb_s, a2a_comb_r, peer_rank, my_rail_group, True)
                        rcpkt = unpack_a2a(a2a_comb_r)
                    else:
                        rail_exchange_pair(send_comb_pkt, recv_comb_pkt, peer_rank, my_rail_group, False)
                        rcpkt = recv_comb_pkt
                    ry_q = rcpkt[:, :H].contiguous().view(torch.int8)
                    ry_sc = rcpkt[:, H:].contiguous().view(torch.float32).view(b, 1)
                    ry = (ry_q.to(torch.float32) * ry_sc).to(torch.bfloat16)
                else:
                    if use_a2a:
                        pack_a2a(y_proxy, a2a_comb_s)
                        rail_exchange_pair(a2a_comb_s, a2a_comb_r, peer_rank, my_rail_group, True)
                        ry = unpack_a2a(a2a_comb_r)
                    else:
                        rail_exchange_pair(y_proxy, recv_y, peer_rank, my_rail_group, False)
                        ry = recv_y

                out = (y_local.float() + ry.float())
                if use_shared:
                    torch.npu.current_stream().wait_stream(shared_stream)
                    out = out + y_sh.float()
                return out.to(torch.bfloat16)

            y0 = run_once()
            torch.npu.synchronize()
            cos0 = float(F.cosine_similarity(y0.float().flatten(), ref_y.flatten(), dim=0).item())
            t_cos = torch.tensor([cos0], device="npu", dtype=torch.float32)
            dist.all_reduce(t_cos, op=dist.ReduceOp.MIN)
            g_cos = float(t_cos[0].item())

            for _ in range(args.warmup):
                run_once()
            torch.npu.synchronize()
            dist.barrier()

            samples_us = []
            for _ in range(args.iters):
                ev0 = torch.npu.Event(enable_timing=True)
                ev1 = torch.npu.Event(enable_timing=True)
                ev0.record()
                run_once()
                ev1.record()
                torch.npu.synchronize()
                samples_us.append(ev0.elapsed_time(ev1) * 1000.0)
            med_us = statistics.median(samples_us)
            t_lat = torch.tensor([med_us], device="npu", dtype=torch.float32)
            dist.all_reduce(t_lat, op=dist.ReduceOp.MAX)
            max_med_us = float(t_lat[0].item())

            rec = {"B": b, "mode": mode, "shared": use_shared, "us": round(max_med_us, 1), "cos": round(g_cos, 6)}
            results.append(rec)
            if rank == 0:
                print(f"B={b:4d} | {mode:15s} | us={max_med_us:8.1f} | cos={g_cos:.6f}", flush=True)

    if rank == 0 and args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(results, indent=2))
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
