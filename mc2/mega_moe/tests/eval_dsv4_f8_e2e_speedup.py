"""Apples-to-Apples 43-Layer Full DeepSeek-V4-Flash (307 GB ds-w8a8) E2E Speedup & PPL Benchmark under f=8 Slow-Link.

Compares on 16 real text prompts from /vllm-workspace/eval.jsonl (max_num_seqs=16, max_num_batched_tokens=2048):
  1. flat_f8               : flat:d=4:s=8:f=8           (f=8 slow-link baseline, beta=0.0)
  2. tier2_f8f8_f8         : tier2_f8f8:d=4:s=8:f=8:rdma (Two-Tier + INT8, beta=0.0)
  3. tier2_f8f8_f8_b020    : tier2_f8f8:d=4:s=8:f=8:rdma (Two-Tier + INT8 + local bias beta=0.20)
  4. tier2_84f8_f8_b020    : tier2_84f8:d=4:s=8:f=8:rdma (Two-Tier + INT8/rot-INT4 + local bias beta=0.20)
  5. tier2_f8f8_f8_b050    : tier2_f8f8:d=4:s=8:f=8:rdma (Two-Tier + INT8 + aggressive local bias beta=0.50)

Uses separate SymmBuffers for `flat` vs `tier2_*` (zero offset aliasing) and pre-warms the 43-layer
weight cache before timing so every mode's wall-clock time is 100% fair and steady-state.
"""
import argparse
import json
import math
from pathlib import Path
import time

_STATE = {
    "installed": False,
    "alg": "flat:d=4:s=8:f=8",
    "use_flat": True,
    "beta": 0.0,
    "mod": None,
    "sym_flat": None,
    "sym_t2": None,
    "ep_group": None,
    "rank": 0,
    "world": 8,
    "dom_sz": 4,
    "max_chunk": 256,
    "toks_total": 0,
    "toks_xdom": 0,
    "slots_total": 0,
    "slots_xdom": 0,
}


def _worker_configure(worker, alg: str, use_flat: bool, beta: float):
    from importlib import import_module
    import torch
    import torch.distributed as dist
    import torch.nn.functional as F
    import torch_npu
    import vllm._custom_ops as _vops
    from vllm.distributed import get_ep_group
    from vllm_ascend.ops.fused_moe.moe_comm_method import AllGatherCommImpl, FusedExpertsResult
    from vllm_ascend.ops.fused_moe.routed_experts import _EXTRA_CTX
    from vllm_ascend.quantization.methods.w8a8.w8a8_dynamic import AscendW8A8DynamicFusedMoEMethod

    st = _STATE
    if not st["installed"]:
        ep_dev_grp = get_ep_group().device_group
        rank = dist.get_rank(group=ep_dev_grp)
        world = dist.get_world_size(group=ep_dev_grp)
        assert world == 8
        dom_sz = 4
        dist.all_reduce(torch.ones(1, device="npu"), group=ep_dev_grp)
        torch.npu.synchronize()

        mod = import_module("cann_ops_transformer_custom.ops.mc2.mega_moe.mega_moe")
        max_c = st["max_chunk"]
        H, INTER, EXPERTS, TOPK = 4096, 2048, 256, 6

        # Separate SymmBuffers for flat vs tier2 to guarantee zero offset aliasing!
        sym_flat = mod.get_symm_buffer_for_mega_moe(
            ep_dev_grp, EXPERTS, max_c, TOPK, H, INTER,
            max_recv_token_num=max_c * world * TOPK,
            dispatch_quant_mode=2, dispatch_quant_out_dtype=torch.int8,
            comm_alg=f"flat:d={dom_sz}:s=8:f=8",
        )
        sym_t2 = mod.get_symm_buffer_for_mega_moe(
            ep_dev_grp, EXPERTS, max_c, TOPK, H, INTER,
            max_recv_token_num=max_c * world * TOPK,
            dispatch_quant_mode=2, dispatch_quant_out_dtype=torch.int8,
            comm_alg=f"tier2_f8f8:d={dom_sz}:s=8:f=8:rdma",
        )
        st.update(
            installed=True, mod=mod, sym_flat=sym_flat, sym_t2=sym_t2,
            ep_group=ep_dev_grp, rank=rank, world=world, dom_sz=dom_sz,
        )

        def _biased_topk_hash_softplus_sqrt(
            topk_weights, topk_indices, token_expert_indices, gating_output,
            renormalize=False, routed_scaling_factor=1.0, e_score_correction_bias=None,
            input_tokens=None, hash_indices_table=None, is_padding=None,
        ):
            scores = torch.sqrt(F.softplus(gating_output.float()).clamp_min(1e-20))
            if hash_indices_table is not None and input_tokens is not None:
                tok = input_tokens.to(torch.long).clamp(0, hash_indices_table.size(0) - 1)
                ids = hash_indices_table[tok].to(topk_indices.dtype)
                vals = scores.gather(1, ids.to(torch.long))
            else:
                sel = scores + e_score_correction_bias.float().unsqueeze(0) if e_score_correction_bias is not None else scores.clone()
                T_tot, E_tot = sel.shape
                e_dom = E_tot // 2
                chunk = max((T_tot + st["world"] - 1) // st["world"], 1)
                t_idx = torch.arange(T_tot, device=sel.device)
                owner_dom = (t_idx // chunk).clamp(max=st["world"] - 1) // st["dom_sz"]

                cur_beta = float(st["beta"])
                if cur_beta != 0.0:
                    dom0_mask = (owner_dom == 0).unsqueeze(1)
                    sel = sel.clone()
                    sel[:, :e_dom] = sel[:, :e_dom] + torch.where(dom0_mask, cur_beta, 0.0)
                    sel[:, e_dom:] = sel[:, e_dom:] + torch.where(~dom0_mask, cur_beta, 0.0)

                _, idx = torch.topk(sel, k=topk_indices.size(1), dim=-1)
                ids = idx.to(topk_indices.dtype)
                vals = scores.gather(1, idx)

                if st["rank"] == 0:
                    id_dom = idx // e_dom
                    is_rem = id_dom != owner_dom.unsqueeze(1)
                    st["toks_total"] += int(T_tot)
                    st["toks_xdom"] += int(is_rem.any(dim=1).sum().item())
                    st["slots_total"] += int(T_tot * idx.size(1))
                    st["slots_xdom"] += int(is_rem.sum().item())

            if renormalize:
                vals = vals / vals.sum(dim=-1, keepdim=True).clamp_min(1e-20)
            vals = vals * float(routed_scaling_factor)
            topk_weights.copy_(vals.to(topk_weights.dtype))
            topk_indices.copy_(ids)

        _vops.topk_hash_softplus_sqrt = _biased_topk_hash_softplus_sqrt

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

        def _patched_apply(
            self_method, layer, x, topk_weights=None, topk_ids=None,
            shared_experts=None, shared_experts_input=None, *args, **kwargs,
        ):
            w1_l, w2_l, s1_l, s2_l = _get_layer_views(layer)
            if x.dtype == torch.int8 and getattr(layer, "ascend_pertoken_scale", None) is not None:
                x_bf16_full = (x.to(torch.float32) * layer.ascend_pertoken_scale.view(-1, 1)).to(torch.bfloat16).contiguous()
            else:
                x_bf16_full = x.to(torch.bfloat16).contiguous()
            ids_i32_full = topk_ids.to(torch.int32).contiguous()
            probs_f32_full = topk_weights.to(torch.float32).contiguous()

            is_allgather = isinstance(_EXTRA_CTX.moe_comm_method, AllGatherCommImpl)
            if is_allgather:
                T_total = x_bf16_full.size(0)
                b_max = max((T_total + st["world"] - 1) // st["world"], 1)
                start = min(st["rank"] * b_max, T_total)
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
                x_bf16, ids_i32, probs_f32 = x_bf16_full, ids_i32_full, probs_f32_full

            if b_local < b_max:
                pad = b_max - b_local
                x_bf16 = torch.cat([x_bf16, torch.zeros((pad, x_bf16.size(1)), dtype=torch.bfloat16, device="npu")], dim=0)
                ids_i32 = torch.cat([ids_i32, torch.full((pad, ids_i32.size(1)), -1, dtype=torch.int32, device="npu")], dim=0)
                probs_f32 = torch.cat([probs_f32, torch.zeros((pad, probs_f32.size(1)), dtype=torch.float32, device="npu")], dim=0)

            sym = st["sym_flat"] if st["use_flat"] else st["sym_t2"]
            sym.comm_alg = st["alg"]
            outs = []
            for s0 in range(0, b_max, st["max_chunk"]):
                s1 = min(s0 + st["max_chunk"], b_max)
                yc, _ = st["mod"].mega_moe(
                    x_bf16[s0:s1], ids_i32[s0:s1], probs_f32[s0:s1],
                    w1_l, w2_l, sym,
                    l1_weights_sf=s1_l, l2_weights_sf=s2_l,
                    activation="swiglu", activation_clamp=10.0,
                )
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

    st["alg"] = alg
    st["use_flat"] = bool(use_flat)
    st["beta"] = float(beta)
    st["toks_total"] = 0
    st["toks_xdom"] = 0
    st["slots_total"] = 0
    st["slots_xdom"] = 0
    return f"rank={st['rank']} alg={alg} beta={beta}"


def _worker_get_stats(worker):
    st = _STATE
    return {
        "rank": st["rank"],
        "toks_total": st["toks_total"],
        "toks_xdom": st["toks_xdom"],
        "slots_total": st["slots_total"],
        "slots_xdom": st["slots_xdom"],
    }


def run_eval(llm, prompts, SamplingParams):
    # 1) Prefill-only wall time (1 output token, prompt_logprobs=1 for exact PPL)
    sp_pref = SamplingParams(temperature=0.0, max_tokens=1, prompt_logprobs=1)
    t0 = time.perf_counter()
    outs_pref = llm.generate(prompts, sp_pref, use_tqdm=False)
    pref_s = time.perf_counter() - t0

    total_nll, total_toks = 0.0, 0
    top1_ids = []
    for out in outs_pref:
        for pos, lp_dict in enumerate(out.prompt_logprobs or []):
            if lp_dict is None:
                continue
            tid = out.prompt_token_ids[pos]
            if tid in lp_dict:
                total_nll -= float(lp_dict[tid].logprob)
                total_toks += 1
            best_tid = max(lp_dict.items(), key=lambda kv: kv[1].logprob)[0]
            top1_ids.append(best_tid)

    # 2) Full E2E (Prefill + 32-token Decode on all 16 concurrent prompts)
    sp_e2e = SamplingParams(temperature=0.0, max_tokens=32)
    t1 = time.perf_counter()
    outs_e2e = llm.generate(prompts, sp_e2e, use_tqdm=False)
    e2e_s = time.perf_counter() - t1

    return {
        "ppl": math.exp(total_nll / max(total_toks, 1)),
        "prompt_toks": total_toks,
        "pref_s": pref_s,
        "e2e_s": e2e_s,
        "top1_ids": top1_ids,
        "gen0": outs_e2e[0].outputs[0].text,
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--num-prompts", type=int, default=16)
    p.add_argument("--output", type=Path, default=Path("/workspace/megamoe-a2-155/dsv4_f8_e2e_speedup.json"))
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
    print(f"Loaded {len(prompts)} real prompts from {eval_path}", flush=True)

    llm = LLM(
        model="/vllm-workspace/examples/models/ds-w8a8",
        tensor_parallel_size=8,
        enable_expert_parallel=True,
        quantization="ascend",
        tokenizer_mode="deepseek_v4",
        max_model_len=4096,
        max_num_batched_tokens=2048,
        max_num_seqs=16,
        gpu_memory_utilization=0.72,
        enforce_eager=True,
        enable_prefix_caching=False,
        safetensors_load_strategy="lazy",
        model_loader_extra_config={"enable_multithread_load": True, "num_threads": 128},
        block_size=128,
        additional_config={"enable_dsa_cp": True, "multistream_overlap_shared_expert": False},
    )

    from eval_dsv4_f8_e2e_speedup import _worker_configure, _worker_get_stats

    # Warmup 43-layer weight view cache & both SymmBuffers BEFORE timing!
    llm.collective_rpc(_worker_configure, args=("flat:d=4:s=8:f=8", True, 0.0))
    llm.generate([prompts[0][:200]], SamplingParams(temperature=0.0, max_tokens=2), use_tqdm=False)
    llm.collective_rpc(_worker_configure, args=("tier2_f8f8:d=4:s=8:f=8:rdma", False, 0.0))
    llm.generate([prompts[0][:200]], SamplingParams(temperature=0.0, max_tokens=2), use_tqdm=False)

    configs = [
        ("flat_f8 (baseline)",    "flat:d=4:s=8:f=8",           True,  0.00),
        ("tier2_f8f8_f8 (b=0)",   "tier2_f8f8:d=4:s=8:f=8:rdma", False, 0.00),
        ("tier2_f8f8_f8 (b=0.2)", "tier2_f8f8:d=4:s=8:f=8:rdma", False, 0.20),
        ("tier2_84f8_f8 (b=0.2)", "tier2_84f8:d=4:s=8:f=8:rdma", False, 0.20),
        ("tier2_f8f8_f8 (b=0.5)", "tier2_f8f8:d=4:s=8:f=8:rdma", False, 0.50),
    ]

    summary = {}
    base = None
    print(f"\n=== 43-Layer Full DS-V4-Flash Real-Model E2E Benchmark ({len(prompts)} prompts, f=8 slow-link) ===", flush=True)
    for name, alg, use_flat, beta in configs:
        llm.collective_rpc(_worker_configure, args=(alg, use_flat, beta))
        res = run_eval(llm, prompts, SamplingParams)
        stats_list = llm.collective_rpc(_worker_get_stats)
        r0 = next(s for s in stats_list if s["rank"] == 0)
        xdom_tok = 100.0 * r0["toks_xdom"] / max(r0["toks_total"], 1)
        xdom_slot = 100.0 * r0["slots_xdom"] / max(r0["slots_total"], 1)
        if base is None:
            base = res
        pref_spd = base["pref_s"] / res["pref_s"]
        e2e_spd = base["e2e_s"] / res["e2e_s"]
        top1_match = 100.0 * sum(a == b for a, b in zip(res["top1_ids"], base["top1_ids"])) / max(len(base["top1_ids"]), 1)
        dppl = res["ppl"] - base["ppl"]
        summary[name] = {
            "xdom_tok_pct": round(xdom_tok, 2),
            "xdom_slot_pct": round(xdom_slot, 2),
            "pref_s": round(res["pref_s"], 2),
            "pref_speedup": round(pref_spd, 3),
            "e2e_s": round(res["e2e_s"], 2),
            "e2e_speedup": round(e2e_spd, 3),
            "ppl": round(res["ppl"], 5),
            "delta_ppl": round(dppl, 5),
            "top1_match": round(top1_match, 2),
            "gen0": res["gen0"],
        }
        print(
            f"[E2E] {name:22s} | xDomTok={xdom_tok:5.1f}% | "
            f"Prefill={res['pref_s']:5.2f}s ({pref_spd:4.2f}x) | "
            f"E2E32={res['e2e_s']:5.2f}s ({e2e_spd:4.2f}x) | "
            f"PPL={res['ppl']:7.4f} (Δ={dppl:+7.4f}) | top1={top1_match:5.2f}%",
            flush=True,
        )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(summary, indent=2, ensure_ascii=False))
    print(f"Saved E2E speedup report to {args.output}", flush=True)


if __name__ == "__main__":
    main()
