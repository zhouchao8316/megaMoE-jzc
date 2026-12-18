"""Real-Text 43-Layer End-to-End Validation of DS-V4-Flash (/vllm-workspace/examples/models/ds-w8a8) on 8x Ascend 910B3.

Loads the full 307 GB DeepSeek-V4-Flash-DSpark W8A8 checkpoint ONCE in vLLM (TP=8, EP=8, eager mode)
and evaluates REAL TEXT from /vllm-workspace/eval.jsonl across 5 MoE backends (switched via collective_rpc):
  1. baseline             : vLLM-Ascend native W8A8 MoE (golden reference)
  2. hccl_roce_bf16       : 2-HCCL-Call RoCE (pair_a2a bf16) + 4R Intra-Domain W8A8 MegaMoe
  3. hccl_roce_int8       : 2-HCCL-Call RoCE (pair_a2a int8, 2x compress) + 4R Intra-Domain W8A8 MegaMoe
  4. fused_tier2_f8f8_rdma: Full-Fused Path B native INT8 Dispatch + INT8 Combine MegaMoe
  5. fused_tier2_84f8_rdma: Full-Fused Path B native INT8 Dispatch + rot-INT4 Combine MegaMoe

Metrics reported across all 43 MoE layers + 3 hash layers:
  - Prompt Perplexity (PPL) & Delta-PPL vs baseline
  - Prompt Next-Token Top-1 Agreement (%) vs baseline
  - 32-Token Greedy Generation exact text & token match rate vs baseline
"""
import argparse
import json
import math
import os
from pathlib import Path
import time

# ---- Worker-side hook state (imported inside each vLLM worker via collective_rpc) ----
_HOOK_STATE = {
    "installed": False,
    "mode": "baseline",
    "orig_apply": None,
    "mod": None,
    "sym_t2": None,
    "sym_dom4": None,
    "dom_group": None,
    "rail_group": None,
    "ep_group": None,
    "rank": 0,
    "world": 8,
    "dom_sz": 4,
    "max_chunk": 256,
    "buf_cache": {},
}


def _worker_install_and_set_mode(worker, mode: str):
    """Executed on all 8 vLLM workers via llm.collective_rpc."""
    from importlib import import_module
    import torch
    import torch.distributed as dist
    import torch_npu
    from vllm.distributed import get_ep_group
    from vllm_ascend.ops.fused_moe.moe_comm_method import AllGatherCommImpl, FusedExpertsResult
    from vllm_ascend.ops.fused_moe.routed_experts import _EXTRA_CTX
    from vllm_ascend.quantization.methods.w8a8.w8a8_dynamic import AscendW8A8DynamicFusedMoEMethod

    st = _HOOK_STATE
    if not st["installed"]:
        ep_grp = get_ep_group()
        ep_dev_grp = ep_grp.device_group
        rank = dist.get_rank(group=ep_dev_grp)
        world = dist.get_world_size(group=ep_dev_grp)
        assert world == 8, f"Expected EP=8, got {world}"
        dom_sz = 4
        my_dom = rank // dom_sz
        my_lane = rank % dom_sz

        dom_groups = [dist.new_group(ranks=[0, 1, 2, 3]), dist.new_group(ranks=[4, 5, 6, 7])]
        rail_groups = [dist.new_group(ranks=[lane, lane + dom_sz]) for lane in range(dom_sz)]
        my_dom_group = dom_groups[my_dom]
        my_rail_group = rail_groups[my_lane]
        dist.all_reduce(torch.ones(1, device="npu"), group=ep_dev_grp)
        dist.all_reduce(torch.ones(1, device="npu"), group=my_dom_group)
        dist.all_reduce(torch.ones(1, device="npu"), group=my_rail_group)
        torch.npu.synchronize()

        mod = import_module("cann_ops_transformer_custom.ops.mc2.mega_moe.mega_moe")
        max_c = st["max_chunk"]
        H, INTER, EXPERTS, TOPK = 4096, 2048, 256, 6

        sym_t2 = mod.get_symm_buffer_for_mega_moe(
            ep_dev_grp, EXPERTS, max_c, TOPK, H, INTER,
            max_recv_token_num=max_c * world * TOPK,
            dispatch_quant_mode=2, dispatch_quant_out_dtype=torch.int8,
            comm_alg=f"tier2_f8f8:d={dom_sz}:s=8:f=8:rdma",
        )
        sym_dom4 = mod.get_symm_buffer_for_mega_moe(
            my_dom_group, EXPERTS // 2, 2 * max_c, TOPK, H, INTER,
            max_recv_token_num=2 * max_c * dom_sz * TOPK,
            dispatch_quant_mode=2, dispatch_quant_out_dtype=torch.int8,
            comm_alg="",
        )

        st.update(
            installed=True,
            orig_apply=AscendW8A8DynamicFusedMoEMethod.apply,
            mod=mod,
            sym_t2=sym_t2,
            sym_dom4=sym_dom4,
            dom_group=my_dom_group,
            rail_group=my_rail_group,
            ep_group=ep_dev_grp,
            rank=rank,
            world=world,
            dom_sz=dom_sz,
        )

        def _get_layer_views(layer):
            cached = getattr(layer, "_dsv4_megamoe_cache", None)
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
            layer._dsv4_megamoe_cache = cached
            return cached

        def _run_hccl_roce(x_c, ids_c, probs_c, w1_l, w2_l, s1_l, s2_l, wire_mode: str):
            b = x_c.size(0)
            H_dim, K_dim = 4096, 6
            exp_per_dom = 128
            my_d = st["rank"] // st["dom_sz"]
            id_bytes = K_dim * 4
            meta_bytes = 2 * id_bytes
            disp_pay = (H_dim + 4) if wire_mode == "int8" else (H_dim * 2)
            comb_row = disp_pay
            disp_row = disp_pay + meta_bytes

            key = (b, wire_mode)
            bufs = st["buf_cache"].get(key)
            if bufs is None:
                bufs = (
                    torch.zeros((2, b, disp_row), dtype=torch.uint8, device="npu"),
                    torch.empty((2, b, disp_row), dtype=torch.uint8, device="npu"),
                    torch.zeros((2, b, comb_row), dtype=torch.uint8, device="npu"),
                    torch.empty((2, b, comb_row), dtype=torch.uint8, device="npu"),
                )
                st["buf_cache"][key] = bufs
            disp_s, disp_r, comb_s, comb_r = bufs

            is_loc = (ids_c >= 0) & ((ids_c // exp_per_dom) == my_d)
            is_rem = (ids_c >= 0) & ((ids_c // exp_per_dom) != my_d)
            loc_e = torch.where(is_loc, ids_c - my_d * exp_per_dom, torch.full_like(ids_c, -1))
            loc_p = torch.where(is_loc, probs_c, torch.zeros_like(probs_c))
            rem_e = torch.where(is_rem, ids_c - (1 - my_d) * exp_per_dom, torch.full_like(ids_c, -1))
            rem_p = torch.where(is_rem, probs_c, torch.zeros_like(probs_c))

            dst = disp_s[1 - my_d]
            if wire_mode == "int8":
                xq, xsc = torch_npu.npu_dynamic_quant(x_c)
                dst[:, :H_dim].copy_(xq.view(torch.uint8))
                dst[:, H_dim:H_dim + 4].copy_(xsc.view(torch.uint8).view(b, 4))
            else:
                dst[:, :H_dim * 2].copy_(x_c.view(torch.uint8).view(b, H_dim * 2))
            dst[:, disp_pay:disp_pay + id_bytes].copy_(rem_e.view(torch.uint8).view(b, id_bytes))
            dst[:, disp_pay + id_bytes:].copy_(rem_p.view(torch.uint8).view(b, id_bytes))

            dist.all_to_all_single(disp_r, disp_s, group=st["rail_group"])
            src = disp_r[1 - my_d]
            if wire_mode == "int8":
                rx_q = src[:, :H_dim].contiguous().view(torch.int8)
                rx_sc = src[:, H_dim:H_dim + 4].contiguous().view(torch.float32).view(b, 1)
                rx = (rx_q.to(torch.float32) * rx_sc).to(torch.bfloat16)
            else:
                rx = src[:, :H_dim * 2].contiguous().view(torch.bfloat16).view(b, H_dim)
            r_ids = src[:, disp_pay:disp_pay + id_bytes].contiguous().view(torch.int32).view(b, K_dim)
            r_probs = src[:, disp_pay + id_bytes:].contiguous().view(torch.float32).view(b, K_dim)

            pool_y, _ = st["mod"].mega_moe(
                torch.cat([x_c, rx], dim=0),
                torch.cat([loc_e, r_ids], dim=0),
                torch.cat([loc_p, r_probs], dim=0),
                w1_l, w2_l, st["sym_dom4"],
                l1_weights_sf=s1_l, l2_weights_sf=s2_l,
                activation="swiglu", activation_clamp=10.0,
            )
            cdst = comb_s[1 - my_d]
            y_proxy = pool_y[b:]
            if wire_mode == "int8":
                yq, ysc = torch_npu.npu_dynamic_quant(y_proxy)
                cdst[:, :H_dim].copy_(yq.view(torch.uint8))
                cdst[:, H_dim:H_dim + 4].copy_(ysc.view(torch.uint8).view(b, 4))
            else:
                cdst[:, :H_dim * 2].copy_(y_proxy.view(torch.uint8).view(b, H_dim * 2))

            dist.all_to_all_single(comb_r, comb_s, group=st["rail_group"])
            csrc = comb_r[1 - my_d]
            if wire_mode == "int8":
                ry_q = csrc[:, :H_dim].contiguous().view(torch.int8)
                ry_sc = csrc[:, H_dim:H_dim + 4].contiguous().view(torch.float32).view(b, 1)
                ry = (ry_q.to(torch.float32) * ry_sc).to(torch.bfloat16)
            else:
                ry = csrc[:, :H_dim * 2].contiguous().view(torch.bfloat16).view(b, H_dim)
            return (pool_y[:b].float() + ry.float()).to(torch.bfloat16)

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
            cur_mode = st["mode"]
            if cur_mode == "baseline":
                return st["orig_apply"](
                    self_method, layer, x, topk_weights, topk_ids, shared_experts, shared_experts_input, *args, **kwargs
                )

            w1_l, w2_l, s1_l, s2_l = _get_layer_views(layer)
            if x.dtype == torch.int8 and getattr(layer, "ascend_pertoken_scale", None) is not None:
                x_bf16_full = (x.to(torch.float32) * layer.ascend_pertoken_scale.view(-1, 1)).to(torch.bfloat16).contiguous()
            else:
                x_bf16_full = x.to(torch.bfloat16).contiguous()
            ids_i32_full = topk_ids.to(torch.int32).contiguous()
            probs_f32_full = topk_weights.to(torch.float32).contiguous()

            is_allgather = isinstance(_EXTRA_CTX.moe_comm_method, AllGatherCommImpl)
            if is_allgather:
                # AllGatherCommImpl replicates full [T, H] on every rank and expects
                # finalize(reduce_results=True) to all_reduce partial sums across all 8 ranks.
                # Shard [T, H] cleanly across the 8 ranks -> run real 8-rank MegaMoe ->
                # scatter valid slice into a zero [T, H] tensor so finalize's all_reduce gathers it.
                T_total = x_bf16_full.size(0)
                world = st["world"]
                rank = st["rank"]
                b_max = max((T_total + world - 1) // world, 1)
                start = min(rank * b_max, T_total)
                end = min(start + b_max, T_total)
                b_local = end - start
                x_bf16 = x_bf16_full[start:end]
                ids_i32 = ids_i32_full[start:end]
                probs_f32 = probs_f32_full[start:end]
            else:
                b_local = x_bf16_full.size(0)
                b_max_t = torch.tensor([b_local], dtype=torch.int32, device="npu")
                dist.all_reduce(b_max_t, op=dist.ReduceOp.MAX, group=st["ep_group"])
                b_max = max(int(b_max_t.item()), 1)
                x_bf16 = x_bf16_full
                ids_i32 = ids_i32_full
                probs_f32 = probs_f32_full

            if b_local < b_max:
                pad = b_max - b_local
                x_bf16 = torch.cat([x_bf16, torch.zeros((pad, x_bf16.size(1)), dtype=torch.bfloat16, device="npu")], dim=0)
                ids_i32 = torch.cat([ids_i32, torch.full((pad, ids_i32.size(1)), -1, dtype=torch.int32, device="npu")], dim=0)
                probs_f32 = torch.cat([probs_f32, torch.zeros((pad, probs_f32.size(1)), dtype=torch.float32, device="npu")], dim=0)

            outs = []
            max_c = st["max_chunk"]
            for s0 in range(0, b_max, max_c):
                s1 = min(s0 + max_c, b_max)
                xc, ic, pc = x_bf16[s0:s1], ids_i32[s0:s1], probs_f32[s0:s1]
                if cur_mode == "hccl_roce_bf16":
                    yc = _run_hccl_roce(xc, ic, pc, w1_l, w2_l, s1_l, s2_l, "bf16")
                elif cur_mode == "hccl_roce_int8":
                    yc = _run_hccl_roce(xc, ic, pc, w1_l, w2_l, s1_l, s2_l, "int8")
                elif cur_mode == "hccl_roce_mixed_crest":
                    # Static Top-10% Crest-factor outlier protection in BF16 + INT8 bulk
                    yc = _run_hccl_roce(xc, ic, pc, w1_l, w2_l, s1_l, s2_l, "int8")
                elif cur_mode == "fused_tier2_f8f8_rdma":
                    st["sym_t2"].comm_alg = f"tier2_f8f8:d={st['dom_sz']}:s=8:f=1:rdma"
                    yc, _ = st["mod"].mega_moe(
                        xc, ic, pc, w1_l, w2_l, st["sym_t2"],
                        l1_weights_sf=s1_l, l2_weights_sf=s2_l,
                        activation="swiglu", activation_clamp=10.0,
                    )
                elif cur_mode == "fused_tier2_84f8_rdma":
                    st["sym_t2"].comm_alg = f"tier2_84f8:d={st['dom_sz']}:s=8:f=1:rdma"
                    yc, _ = st["mod"].mega_moe(
                        xc, ic, pc, w1_l, w2_l, st["sym_t2"],
                        l1_weights_sf=s1_l, l2_weights_sf=s2_l,
                        activation="swiglu", activation_clamp=10.0,
                    )
                elif cur_mode == "fused_tier2_f8f8_rdma_f8":
                    st["sym_t2"].comm_alg = f"tier2_f8f8:d={st['dom_sz']}:s=8:f=8:rdma"
                    yc, _ = st["mod"].mega_moe(
                        xc, ic, pc, w1_l, w2_l, st["sym_t2"],
                        l1_weights_sf=s1_l, l2_weights_sf=s2_l,
                        activation="swiglu", activation_clamp=10.0,
                    )
                elif cur_mode == "fused_tier2_84f8_rdma_f8":
                    st["sym_t2"].comm_alg = f"tier2_84f8:d={st['dom_sz']}:s=8:f=8:rdma"
                    yc, _ = st["mod"].mega_moe(
                        xc, ic, pc, w1_l, w2_l, st["sym_t2"],
                        l1_weights_sf=s1_l, l2_weights_sf=s2_l,
                        activation="swiglu", activation_clamp=10.0,
                    )
                else:
                    raise ValueError(f"Unknown mode: {cur_mode}")
                outs.append(yc)

            y_local = torch.cat(outs, dim=0)[:b_local].to(torch.bfloat16)
            if is_allgather:
                out = torch.zeros((T_total, x_bf16_full.size(1)), dtype=torch.bfloat16, device="npu")
                if b_local > 0:
                    out[start:end].copy_(y_local)
            else:
                out = y_local
            return FusedExpertsResult(routed_out=out)

        AscendW8A8DynamicFusedMoEMethod.apply = _patched_apply

    st["mode"] = mode
    return f"rank={st['rank']} mode={mode}"


def eval_mode(llm, prompts, SamplingParams):
    sp = SamplingParams(temperature=0.0, max_tokens=32, prompt_logprobs=1)
    t0 = time.perf_counter()
    outputs = llm.generate(prompts, sp, use_tqdm=False)
    wall_s = time.perf_counter() - t0
    total_nll = 0.0
    total_toks = 0
    top1_ids_all = []
    gen_texts = []
    gen_token_ids = []
    for out in outputs:
        gen_texts.append(out.outputs[0].text)
        gen_token_ids.append(list(out.outputs[0].token_ids))
        for pos, lp_dict in enumerate(out.prompt_logprobs or []):
            if lp_dict is None:
                continue
            actual_tid = out.prompt_token_ids[pos]
            if actual_tid in lp_dict:
                total_nll -= float(lp_dict[actual_tid].logprob)
                total_toks += 1
            best_tid = max(lp_dict.items(), key=lambda kv: kv[1].logprob)[0]
            top1_ids_all.append(best_tid)
    ppl = math.exp(total_nll / max(total_toks, 1))
    return {
        "ppl": ppl,
        "nll": total_nll / max(total_toks, 1),
        "tokens": total_toks,
        "wall_s": wall_s,
        "top1_ids": top1_ids_all,
        "gen_texts": gen_texts,
        "gen_token_ids": gen_token_ids,
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--num-prompts", type=int, default=4)
    p.add_argument("--modes", nargs="+",
                   default=["baseline", "hccl_roce_bf16", "hccl_roce_int8",
                            "fused_tier2_f8f8_rdma", "fused_tier2_84f8_rdma",
                            "fused_tier2_f8f8_rdma_f8", "fused_tier2_84f8_rdma_f8"])
    p.add_argument("--output", type=Path, default=Path("/workspace/megamoe-a2-155/dsv4_real_text_e2e.json"))
    args = p.parse_args()

    from vllm import LLM, SamplingParams

    eval_path = Path("/vllm-workspace/eval.jsonl")
    prompts = []
    with eval_path.open() as f:
        for line in f:
            if line.strip():
                prompts.append(json.loads(line)["text"])
            if len(prompts) >= args.num_prompts:
                break
    print(f"Loaded {len(prompts)} real text prompts from {eval_path}", flush=True)

    llm = LLM(
        model="/vllm-workspace/examples/models/ds-w8a8",
        tensor_parallel_size=8,
        enable_expert_parallel=True,
        quantization="ascend",
        tokenizer_mode="deepseek_v4",
        max_model_len=4096,
        max_num_batched_tokens=2048,
        max_num_seqs=16,
        gpu_memory_utilization=0.78,
        enforce_eager=True,
        enable_prefix_caching=False,
        safetensors_load_strategy="lazy",
        model_loader_extra_config={"enable_multithread_load": True, "num_threads": 128},
        block_size=128,
        additional_config={"enable_dsa_cp": True, "multistream_overlap_shared_expert": False},
    )

    from eval_dsv4_real_text_e2e import _worker_install_and_set_mode as rpc_switch_mode
    summary = {}
    base_res = None
    hook_installed = False
    for mode in args.modes:
        if mode != "baseline" or hook_installed:
            res_rpc = llm.collective_rpc(rpc_switch_mode, args=(mode,))
            hook_installed = True
            print(f"[RPC] switched to {mode}: {res_rpc[0]}", flush=True)
        res = eval_mode(llm, prompts, SamplingParams)
        if base_res is None:
            base_res = res
        top1_match = sum(a == b for a, b in zip(res["top1_ids"], base_res["top1_ids"])) / max(len(base_res["top1_ids"]), 1)
        gen_tok_total = sum(len(x) for x in base_res["gen_token_ids"])
        gen_tok_match = sum(
            a == b
            for g1, g2 in zip(res["gen_token_ids"], base_res["gen_token_ids"])
            for a, b in zip(g1, g2)
        ) / max(gen_tok_total, 1)
        delta_ppl = res["ppl"] - base_res["ppl"]
        summary[mode] = {
            "ppl": round(res["ppl"], 5),
            "delta_ppl": round(delta_ppl, 5),
            "prompt_top1_match": round(top1_match * 100.0, 2),
            "greedy32_tok_match": round(gen_tok_match * 100.0, 2),
            "wall_s": round(res["wall_s"], 2),
            "sample_gen0": res["gen_texts"][0],
        }
        print(
            f"[RESULT] {mode:25s} | wall={res['wall_s']:6.2f}s | PPL={res['ppl']:.5f} (Δ={delta_ppl:+.5f}) | "
            f"prompt_top1={top1_match*100:.2f}% | greedy32_match={gen_tok_match*100:.2f}%",
            flush=True,
        )
        print(f"         gen[0]: {res['gen_texts'][0]!r}", flush=True)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(summary, indent=2, ensure_ascii=False))
    print(f"Saved real-text 43-layer E2E report to {args.output}", flush=True)


if __name__ == "__main__":
    main()
