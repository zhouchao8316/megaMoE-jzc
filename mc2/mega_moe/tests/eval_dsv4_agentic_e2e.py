"""43-Layer Full DeepSeek-V4-Flash (307 GB ds-w8a8) Multi-Turn Agentic Coding E2E Benchmark under f=8 Slow-Link.

Uses the real SWE-bench / Mooncake Agentic Coding dataset (`agentic_coding_mooncake_full_messages.jsonl`):
  - 8 real multi-turn coding sessions x 6 turns = 48 real agentic coding turns (astropy, django, flask, etc.)
  - Prefix caching ENABLED (`enable_prefix_caching=True`, reset cleanly before each arm)
  - Long contexts (`max_model_len=16384`, `max_num_batched_tokens=4096`, `max_num_seqs=16`)
  - Real `output_length` (capped at 128 tokens/turn) + real coding/tool-call prompt PPL & Top-1 agreement

Compares 5 arms apples-to-apples under `f=8` cross-domain slow-link simulation:
  1. flat_f8               : flat:d=4:s=8:f=8           (f=8 baseline, beta=0.0)
  2. tier2_f8f8_f8 (b=0)   : tier2_f8f8:d=4:s=8:f=8:rdma (Two-Tier + INT8, beta=0.0)
  3. tier2_f8f8_f8 (b=0.2) : tier2_f8f8:d=4:s=8:f=8:rdma (Two-Tier + INT8 + local bias 0.20)
  4. tier2_84f8_f8 (b=0.2) : tier2_84f8:d=4:s=8:f=8:rdma (Two-Tier + INT8/rot-INT4 + local bias 0.20)
  5. tier2_f8f8_f8 (b=0.5) : tier2_f8f8:d=4:s=8:f=8:rdma (Two-Tier + INT8 + aggressive bias 0.50)
"""
import argparse
import json
import math
from pathlib import Path
import time

_STATE = {
    "installed": False,
    "mode": "native",
    "orig_apply": None,
    "orig_runner_forward": None,
    "orig_layer_forward": None,
    "active_shared": None,
    "prof_enabled": False,
    "prof_phase": "decode",
    "prof_events": [],
    "prof_ms": {},
    "prof_layer_calls": {"prefill": 0, "decode": 0},
    "prof_layer_toks": {"prefill": 0, "decode": 0},
    "alg": "tier2_f8f8:d=4:s=8:f=1:rdma",
    "use_flat": False,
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


def _worker_configure(worker, mode: str, alg: str, use_flat: bool, beta: float, prof_enabled: bool = False):
    from importlib import import_module
    import torch
    import torch.distributed as dist
    import torch.nn.functional as F
    import torch_npu
    import vllm._custom_ops as _vops
    from vllm.distributed import get_ep_group
    from vllm_ascend.models.deepseek_v4.model import DeepseekV2DecoderLayer
    from vllm_ascend.ops.fused_moe.fused_moe import AscendMoERunner
    from vllm_ascend.ops.fused_moe.moe_comm_method import AllGatherCommImpl, FusedExpertsResult
    from vllm_ascend.ops.fused_moe.routed_experts import _EXTRA_CTX
    from vllm_ascend.quantization.methods.w8a8.w8a8_dynamic import AscendW8A8DynamicFusedMoEMethod

    st = _STATE

    def _ev_start():
        if st["prof_enabled"] and st["rank"] == 0:
            ev = torch.npu.Event(enable_timing=True)
            ev.record()
            return ev
        return None

    def _ev_end(tag: str, ev0):
        if ev0 is not None:
            ev1 = torch.npu.Event(enable_timing=True)
            ev1.record()
            st["prof_events"].append((f"{st['prof_phase']}.{tag}", ev0, ev1))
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

        sym_t2 = mod.get_symm_buffer_for_mega_moe(
            ep_dev_grp, EXPERTS, max_c, TOPK, H, INTER,
            max_recv_token_num=max_c * world * TOPK,
            dispatch_quant_mode=2, dispatch_quant_out_dtype=torch.int8,
            comm_alg=f"tier2_f8f8:d={dom_sz}:s=8:f=8:rdma",
        )
        st.update(
            installed=True,
            orig_apply=AscendW8A8DynamicFusedMoEMethod.apply,
            orig_runner_forward=AscendMoERunner.forward,
            orig_layer_forward=DeepseekV2DecoderLayer.forward,
            mod=mod, sym_t2=sym_t2, ep_group=ep_dev_grp, rank=rank, world=world, dom_sz=dom_sz,
        )

        # Zero router overhead: keep native vLLM-Ascend router untouched (no per-layer .item() CPU syncs).
        if float(beta) != 0.0:
            raise ValueError("Peak E2E benchmark runs unbiased (beta=0.0) without router hook overhead.")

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

        def _get_shared_views(ascend_shared, tp_dev_grp):
            cached = getattr(ascend_shared, "_dsv4_megamoe_shared_cache", None)
            if cached is not None:
                return cached
            mlp = ascend_shared.layer
            tp_world = dist.get_world_size(group=tp_dev_grp)

            # Reconstruct full [H, 2*INTER] gate_up_proj and [INTER, H] down_proj in NZ once per layer
            w1_nd = torch_npu.npu_format_cast(mlp.gate_up_proj.weight.data, 2).contiguous()
            s1_f32 = mlp.gate_up_proj.weight_scale_fp32.to(torch.float32).contiguous()
            w2_nd = torch_npu.npu_format_cast(mlp.down_proj.weight.data, 2).contiguous()
            s2_f32 = mlp.down_proj.weight_scale_fp32.to(torch.float32).contiguous()

            if tp_world > 1 and not ascend_shared.weights_replicated:
                g_r, u_r = w1_nd.chunk(2, dim=1)
                g_r, u_r = g_r.contiguous(), u_r.contiguous()
                g_all = [torch.empty_like(g_r) for _ in range(tp_world)]
                u_all = [torch.empty_like(u_r) for _ in range(tp_world)]
                dist.all_gather(g_all, g_r, group=tp_dev_grp)
                dist.all_gather(u_all, u_r, group=tp_dev_grp)
                sw1_nd = torch.cat([torch.cat(g_all, dim=1), torch.cat(u_all, dim=1)], dim=1).contiguous()

                sg_r, su_r = s1_f32.chunk(2, dim=0)
                sg_r, su_r = sg_r.contiguous(), su_r.contiguous()
                sg_all = [torch.empty_like(sg_r) for _ in range(tp_world)]
                su_all = [torch.empty_like(su_r) for _ in range(tp_world)]
                dist.all_gather(sg_all, sg_r, group=tp_dev_grp)
                dist.all_gather(su_all, su_r, group=tp_dev_grp)
                s1_full = torch.cat([torch.cat(sg_all, dim=0), torch.cat(su_all, dim=0)], dim=0).contiguous()

                dw_all = [torch.empty_like(w2_nd) for _ in range(tp_world)]
                dist.all_gather(dw_all, w2_nd, group=tp_dev_grp)
                sw2_nd = torch.cat(dw_all, dim=0).contiguous()
            else:
                sw1_nd, s1_full, sw2_nd = w1_nd, s1_f32, w2_nd

            sw1_nz = torch_npu.npu_format_cast(sw1_nd, 29)
            sw2_nz = torch_npu.npu_format_cast(sw2_nd, 29)
            ss1 = torch_npu.npu_trans_quant_param(s1_full)
            ss2 = torch_npu.npu_trans_quant_param(s2_f32)
            cached = ([sw1_nz], [sw2_nz], [ss1], [ss2])
            ascend_shared._dsv4_megamoe_shared_cache = cached
            return cached

        def _patched_apply(
            self_method, layer, x, topk_weights=None, topk_ids=None,
            shared_experts=None, shared_experts_input=None, *args, **kwargs,
        ):
            if st["mode"] == "native":
                return st["orig_apply"](
                    self_method, layer, x, topk_weights, topk_ids, shared_experts, shared_experts_input, *args, **kwargs
                )
            if st["mode"] == "native_f8":
                res = st["orig_apply"](
                    self_method, layer, x, topk_weights, topk_ids, shared_experts, shared_experts_input, *args, **kwargs
                )
                # Inflate AllGatherCommImpl's cross-domain all_reduce([T, 4096] BF16) by f=8 (7 extra passes on dummy)
                dummy = res.routed_out.clone()
                for _ in range(7):
                    dist.all_reduce(dummy, group=st["ep_group"])
                return res
            ev_apply = _ev_start()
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
            max_c = st["max_chunk"]
            extra_kw = {}
            if st["active_shared"] is not None:
                ascend_shared, tp_dev_grp, routed_scale = st["active_shared"]
                sw1_l, sw2_l, ss1_l, ss2_l = _get_shared_views(ascend_shared, tp_dev_grp)
                if routed_scale != 1.0:
                    probs_f32 = probs_f32 * routed_scale
                extra_kw = {
                    "shared_l1_weights": sw1_l,
                    "shared_l2_weights": sw2_l,
                    "shared_l1_weights_sf": ss1_l,
                    "shared_l2_weights_sf": ss2_l,
                }
            ev_mega = _ev_start()
            if b_max <= max_c:
                yc, _ = st["mod"].mega_moe(
                    x_bf16, ids_i32, probs_f32,
                    w1_l, w2_l, sym,
                    l1_weights_sf=s1_l, l2_weights_sf=s2_l,
                    activation="swiglu", activation_clamp=10.0,
                    **extra_kw,
                )
                y_local = yc[:b_local] if b_local < b_max else yc
            else:
                outs = []
                for s0 in range(0, b_max, max_c):
                    s1 = min(s0 + max_c, b_max)
                    yc, _ = st["mod"].mega_moe(
                        x_bf16[s0:s1], ids_i32[s0:s1], probs_f32[s0:s1],
                        w1_l, w2_l, sym,
                        l1_weights_sf=s1_l, l2_weights_sf=s2_l,
                        activation="swiglu", activation_clamp=10.0,
                        **extra_kw,
                    )
                    outs.append(yc)
                y_local = torch.cat(outs, dim=0)[:b_local]
            _ev_end("mega_moe", ev_mega)
            if y_local.dtype != torch.bfloat16:
                y_local = y_local.to(torch.bfloat16)
            if is_allgather:
                out = torch.zeros((T_total, x_bf16_full.size(1)), dtype=torch.bfloat16, device="npu")
                if b_local > 0:
                    out[start:end].copy_(y_local)
            else:
                out = y_local
            _ev_end("moe_apply", ev_apply)
            return FusedExpertsResult(routed_out=out)

        def _patched_runner_forward(
            self_runner,
            hidden_states,
            router_logits,
            input_ids=None,
            shared_experts_input=None,
        ):
            if st["mode"] == "mega_shared" and self_runner.ascend_shared_experts is not None:
                ev_run = _ev_start()
                with self_runner._sequence_parallel_context():
                    if self_runner.is_internal_router:
                        ev_gate = _ev_start()
                        gate = self_runner.gate
                        assert gate is not None
                        router_logits = F.linear(
                            hidden_states.float(),
                            gate.weight_fp32 if hasattr(gate, "weight_fp32") else gate.weight.to(torch.float32),
                        )
                        _ev_end("moe_gate", ev_gate)
                    st["active_shared"] = (
                        self_runner.ascend_shared_experts,
                        self_runner.moe_config.tp_group.device_group,
                        float(self_runner.routed_scaling_factor),
                    )
                    try:
                        routed_out, _ = self_runner.routed_experts.forward_impl(
                            hidden_states=hidden_states,
                            router_logits=router_logits,
                            input_ids=input_ids,
                        )
                    finally:
                        st["active_shared"] = None
                    ev_ar = _ev_start()
                    res_out = self_runner._maybe_reduce_final_output(
                        routed_out, None, self_runner._fused_output_is_reduced
                    )
                    _ev_end("moe_outer_ar", ev_ar)
                    _ev_end("moe_runner", ev_run)
                    return res_out
            return st["orig_runner_forward"](
                self_runner,
                hidden_states,
                router_logits,
                input_ids=input_ids,
                shared_experts_input=shared_experts_input,
            )

        def _patched_layer_forward(
            self_layer,
            positions,
            hidden_states,
            residual,
            llama_4_scaling=None,
            input_ids=None,
        ):
            if not (st["prof_enabled"] and st["rank"] == 0):
                return st["orig_layer_forward"](
                    self_layer, positions, hidden_states, residual, llama_4_scaling, input_ids
                )
            T = int(hidden_states.shape[0])
            phase = "prefill" if T > 16 else "decode"
            st["prof_phase"] = phase
            st["prof_layer_calls"][phase] += 1
            st["prof_layer_toks"][phase] += T

            ev_layer = _ev_start()
            residual = hidden_states.clone()
            hidden_states, post, comb = self_layer.hc_pre(
                hidden_states, self_layer.hc_attn_fn, self_layer.hc_attn_scale, self_layer.hc_attn_base
            )
            hidden_states = self_layer.input_layernorm(hidden_states)
            attn_kwargs = {"positions": positions, "hidden_states": hidden_states, "llama_4_scaling": llama_4_scaling}
            ev_attn = _ev_start()
            hidden_states = self_layer.self_attn(**attn_kwargs)
            _ev_end("self_attn", ev_attn)
            hidden_states = self_layer.hc_post(hidden_states, residual, post, comb)
            residual = hidden_states.clone()
            hidden_states, post, comb = self_layer.hc_pre(
                hidden_states, self_layer.hc_ffn_fn, self_layer.hc_ffn_scale, self_layer.hc_ffn_base
            )
            hidden_states = self_layer.post_attention_layernorm(hidden_states)
            ev_mlp = _ev_start()
            hidden_states = self_layer.mlp(hidden_states, input_ids)
            _ev_end("mlp_total", ev_mlp)
            hidden_states = self_layer.hc_post(hidden_states, residual, post, comb)
            _ev_end("layer_total", ev_layer)
            return hidden_states, residual

        AscendW8A8DynamicFusedMoEMethod.apply = _patched_apply
        AscendMoERunner.forward = _patched_runner_forward
        DeepseekV2DecoderLayer.forward = _patched_layer_forward

    st["mode"] = mode
    st["alg"] = alg
    st["use_flat"] = bool(use_flat)
    st["beta"] = float(beta)
    st["prof_enabled"] = bool(prof_enabled)
    st["prof_events"].clear()
    st["prof_ms"].clear()
    st["prof_layer_calls"] = {"prefill": 0, "decode": 0}
    st["prof_layer_toks"] = {"prefill": 0, "decode": 0}
    st["toks_total"] = 0
    st["toks_xdom"] = 0
    st["slots_total"] = 0
    st["slots_xdom"] = 0
    return f"rank={st['rank']} mode={mode} alg={alg} beta={beta} prof={prof_enabled}"


def _worker_flush_profile(worker):
    import torch
    st = _STATE
    if st["rank"] == 0 and st["prof_events"]:
        torch.npu.synchronize()
        ms = st["prof_ms"]
        for tag, ev0, ev1 in st["prof_events"]:
            ms[tag] = ms.get(tag, 0.0) + ev0.elapsed_time(ev1)
        st["prof_events"].clear()
    return {
        "rank": st["rank"],
        "prof_ms": dict(st["prof_ms"]) if st["rank"] == 0 else {},
        "layer_calls": dict(st["prof_layer_calls"]) if st["rank"] == 0 else {},
        "layer_toks": dict(st["prof_layer_toks"]) if st["rank"] == 0 else {},
    }


def _worker_get_stats(worker):
    st = _STATE
    return {
        "rank": st["rank"],
        "toks_total": st["toks_total"],
        "toks_xdom": st["toks_xdom"],
        "slots_total": st["slots_total"],
        "slots_xdom": st["slots_xdom"],
    }


def format_agentic_messages(messages, max_chars: int = 36000) -> str:
    """Format multi-turn agentic coding messages (system/user/assistant/tool) into a clean prompt string."""
    parts = []
    for m in messages:
        role = m.get("role", "user")
        content = m.get("content") or ""
        if not isinstance(content, str):
            content = json.dumps(content, ensure_ascii=False)
        tc = m.get("tool_calls")
        if tc:
            content += "\n<tool_calls>" + json.dumps(tc, ensure_ascii=False) + "</tool_calls>"
        parts.append(f"<|{role}|>\n{content}\n")
    text = "".join(parts) + "<|assistant|>\n"
    if len(text) > max_chars:
        text = text[:max_chars]
    return text


def load_agentic_turns(dataset_path: Path, num_sessions: int, turns_per_session: int, max_out_tokens: int):
    grouped = {}
    order = []
    with dataset_path.open(encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            sid = row["session_id"]
            if sid not in grouped:
                if len(order) >= num_sessions:
                    continue
                grouped[sid] = []
                order.append(sid)
            if len(grouped[sid]) < turns_per_session:
                grouped[sid].append(row)

    # Organize round-robin by turn index so all `num_sessions` run concurrently per turn
    # (realistic multi-turn prefix cache reuse across turns 0 -> 1 -> ... -> T-1!)
    rounds = []
    for t_idx in range(turns_per_session):
        round_prompts = []
        round_max_toks = []
        for sid in order:
            if t_idx < len(grouped[sid]):
                r = grouped[sid][t_idx]
                round_prompts.append(format_agentic_messages(r.get("messages", [])))
                out_len = int(r.get("output_length") or 128)
                round_max_toks.append(max(16, min(out_len, max_out_tokens)))
        if round_prompts:
            rounds.append((round_prompts, round_max_toks))
    return order, rounds


def run_agentic_arm(llm, rounds, SamplingParams, flush_profile_fn=None, enable_ppl=True):
    try:
        llm.reset_prefix_cache()
    except Exception:
        pass

    total_in_toks = 0
    total_out_toks = 0
    total_nll = 0.0
    ppl_toks = 0
    top1_ids = []
    first_gen = ""
    turn0_gens = []
    round_times = []
    py_logprob_s = 0.0
    prof_snap = None

    t_start = time.perf_counter()
    for r_idx, (prompts, max_toks_list) in enumerate(rounds):
        # Compute exact coding prompt PPL on rounds 0 & 1 (first 8 reqs when concurrency is high)
        sps = [
            SamplingParams(
                temperature=0.0,
                max_tokens=mt,
                prompt_logprobs=(1 if (enable_ppl and r_idx < 2 and p_idx < 8) else None),
            )
            for p_idx, mt in enumerate(max_toks_list)
        ]
        tr0 = time.perf_counter()
        outs = llm.generate(prompts, sps, use_tqdm=False)
        tr_gen = time.perf_counter() - tr0
        tp0 = time.perf_counter()
        r_in, r_out = 0, 0
        for o_idx, out in enumerate(outs):
            r_in += len(out.prompt_token_ids)
            r_out += len(out.outputs[0].token_ids)
            total_in_toks += len(out.prompt_token_ids)
            total_out_toks += len(out.outputs[0].token_ids)
            if r_idx == 0:
                turn0_gens.append(out.outputs[0].text)
                if o_idx == 0:
                    first_gen = out.outputs[0].text
            if r_idx < 2 and o_idx < 8 and out.prompt_logprobs:
                for pos, lp_dict in enumerate(out.prompt_logprobs):
                    if lp_dict is None:
                        continue
                    tid = out.prompt_token_ids[pos]
                    if tid in lp_dict:
                        total_nll -= float(lp_dict[tid].logprob)
                        ppl_toks += 1
                    best_tid = max(lp_dict.items(), key=lambda kv: kv[1].logprob)[0]
                    top1_ids.append(best_tid)
        py_lp = time.perf_counter() - tp0
        py_logprob_s += py_lp
        round_times.append({"round": r_idx, "gen_s": round(tr_gen, 2), "py_lp_s": round(py_lp, 2), "in_toks": r_in, "out_toks": r_out})
        if flush_profile_fn is not None:
            snaps = llm.collective_rpc(flush_profile_fn)
            prof_snap = next(s for s in snaps if s["rank"] == 0)
    total_s = time.perf_counter() - t_start
    echo_cnt = sum(1 for g in turn0_gens if g.lstrip().startswith("<|user|>") or g.lstrip().startswith("<pr_description>"))

    return {
        "total_s": total_s,
        "in_toks": total_in_toks,
        "out_toks": total_out_toks,
        "tok_per_s": (total_in_toks + total_out_toks) / max(total_s, 1e-6),
        "ppl": math.exp(total_nll / max(ppl_toks, 1)),
        "ppl_toks": ppl_toks,
        "top1_ids": top1_ids,
        "gen0": first_gen,
        "turn0_echo": f"{echo_cnt}/{len(turn0_gens)}",
        "round_times": round_times,
        "py_logprob_s": py_logprob_s,
        "profile": prof_snap,
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset", type=Path, default=Path("/tmp/agentic_coding.jsonl"))
    p.add_argument("--num-sessions", type=int, default=8)
    p.add_argument("--turns-per-session", type=int, default=6)
    p.add_argument("--max-out-tokens", type=int, default=128)
    p.add_argument("--repeats", type=int, default=1)
    p.add_argument("--concurrency", type=int, default=0, help="If >0, run N distinct real agentic requests concurrently per round (sets max_num_seqs=N)")
    p.add_argument("--profile", action="store_true", help="Run 1-arm NPU event breakdown on tier2_f8f8 (+shared ovlp)")
    p.add_argument("--aclgraph", action="store_true", help="Enable FULL_DECODE_ONLY ACLGraph (mode via DSV4_ACLGRAPH_MODE)")
    p.add_argument("--no-ppl", action="store_true", help="Disable prompt_logprobs=1 (pure inference latency/throughput benchmark)")
    p.add_argument("--output", type=Path, default=Path("/workspace/megamoe-a2-155/dsv4_agentic_e2e.json"))
    args = p.parse_args()

    from vllm import LLM, SamplingParams
    if args.concurrency > 0:
        all_rows = [json.loads(line) for line in args.dataset.open(encoding="utf-8")]
        # Sample distinct real agentic coding turns round-robin across all 20 sessions
        by_sid = {}
        for row in all_rows:
            by_sid.setdefault(row["session_id"], []).append(row)
        sids = list(by_sid.keys())
        flat_rows = []
        max_len_sid = max(len(v) for v in by_sid.values())
        for t in range(max_len_sid):
            for sid in sids:
                if t < len(by_sid[sid]):
                    flat_rows.append(by_sid[sid][t])
        rounds = []
        for r_idx in range(args.turns_per_session):
            chunk = flat_rows[r_idx * args.concurrency : (r_idx + 1) * args.concurrency]
            if not chunk:
                break
            r_prompts = [format_agentic_messages(r.get("messages", []), max_chars=24000) for r in chunk]
            r_mt = [max(32, min(int(r.get("output_length") or 128), args.max_out_tokens)) for r in chunk]
            rounds.append((r_prompts, r_mt))
        total_reqs = sum(len(r[0]) for r in rounds)
        print(f"Loaded high-concurrency Agentic Coding: {len(rounds)} round(s) x {args.concurrency} concurrent reqs = {total_reqs} requests", flush=True)
    else:
        sids, rounds = load_agentic_turns(args.dataset, args.num_sessions, args.turns_per_session, args.max_out_tokens)
        total_reqs = sum(len(r[0]) for r in rounds)
        print(f"Loaded {len(sids)} real Agentic Coding sessions x {len(rounds)} turns = {total_reqs} requests: {sids}", flush=True)

    max_seqs = max(16, args.concurrency)
    capture_sizes = [1, 2, 4, 8, 16, 32, 48, 64] if max_seqs >= 64 else [1, 2, 4, 8, 16]
    gpu_util = 0.82 if max_seqs >= 64 else 0.72

    llm_kwargs = dict(
        model="/vllm-workspace/examples/models/ds-w8a8",
        tensor_parallel_size=8,
        enable_expert_parallel=True,
        quantization="ascend",
        tokenizer_mode="deepseek_v4",
        max_model_len=16384,
        max_num_batched_tokens=4096,
        max_num_seqs=max_seqs,
        gpu_memory_utilization=gpu_util,
        enforce_eager=not args.aclgraph,
        enable_prefix_caching=True,
        safetensors_load_strategy="lazy",
        model_loader_extra_config={"enable_multithread_load": True, "num_threads": 128},
        block_size=128,
        additional_config=(
            {
                "enable_dsa_cp": True,
                "multistream_overlap_shared_expert": False,
                "ascend_compilation_config": {"enable_npugraph_ex": True, "enable_static_kernel": False},
            }
            if args.aclgraph
            else {"enable_dsa_cp": True, "multistream_overlap_shared_expert": False}
        ),
    )
    if args.aclgraph:
        llm_kwargs["compilation_config"] = {
            "cudagraph_mode": "FULL_DECODE_ONLY",
            "cudagraph_capture_sizes": capture_sizes,
        }
        llm_kwargs["worker_extension_cls"] = "dsv4_aclgraph_hook.AclGraphWorkerExtension"
    llm = LLM(**llm_kwargs)

    if args.aclgraph:
        import os, statistics
        mode_tag = os.environ.get("DSV4_ACLGRAPH_MODE", "native_f1")
        warm_p = rounds[0][0][:4]
        llm.generate(warm_p, SamplingParams(temperature=0.0, max_tokens=4), use_tqdm=False)
        runs = []
        print(f"\n=== 43-Layer Full DS-V4-Flash Real Agentic Coding (ACLGraph FULL_DECODE_ONLY, mode={mode_tag}) ===", flush=True)
        for rep in range(args.repeats):
            try:
                llm.collective_rpc("reset_step_timing")
            except Exception:
                pass
            res = run_agentic_arm(llm, rounds, SamplingParams, enable_ppl=not args.no_ppl)
            step_t = None
            try:
                st_list = llm.collective_rpc("get_step_timing")
                step_t = next((s for s in st_list if s.get("rank") == 0), st_list[0])
            except Exception:
                pass
            rec = {
                "repeat": rep + 1,
                "mode": mode_tag,
                "total_s": round(res["total_s"], 2),
                "in_toks": res["in_toks"],
                "out_toks": res["out_toks"],
                "tok_per_s": round(res["tok_per_s"], 1),
                "ppl": round(res["ppl"], 5),
                "turn0_echo": res["turn0_echo"],
                "step_timing": step_t,
                "gen0_preview": res["gen0"][:200],
            }
            runs.append(rec)
            st_str = (
                f" | Prefill={step_t['prefill_s']:5.2f}s ({step_t['prefill_steps']}st) "
                f"Decode={step_t['decode_s']:5.2f}s ({step_t['decode_steps']}st)"
                if step_t
                else ""
            )
            print(
                f"[ACLGRAPH R{rep + 1}/{args.repeats}] {mode_tag:24s} | Time={res['total_s']:6.2f}s | "
                f"{res['tok_per_s']:6.1f} tok/s | PPL={res['ppl']:6.4f} | echo={res['turn0_echo']}{st_str}",
                flush=True,
            )
            print(f"          gen0: {res['gen0'][:160]!r}", flush=True)
        ts = [r["total_s"] for r in runs]
        summary = {
            mode_tag: {
                "aclgraph": "FULL_DECODE_ONLY",
                "repeats": len(runs),
                "mean_s": round(statistics.mean(ts), 2),
                "std_s": round(statistics.stdev(ts), 2) if len(ts) > 1 else 0.0,
                "mean_tok_per_s": round(statistics.mean(r["tok_per_s"] for r in runs), 1),
                "mean_ppl": round(statistics.mean(r["ppl"] for r in runs), 5),
                "runs": runs,
            }
        }
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(summary, indent=2, ensure_ascii=False))
        print(f"Saved ACLGraph E2E report to {args.output}", flush=True)
        return

    from eval_dsv4_agentic_e2e import _worker_configure, _worker_flush_profile, _worker_get_stats

    if args.profile:
        warm_p = rounds[0][0][:4]
        llm.collective_rpc(_worker_configure, args=("mega_shared", "tier2_f8f8:d=4:s=8:f=8:rdma", False, 0.0, False))
        llm.generate(warm_p, SamplingParams(temperature=0.0, max_tokens=4), use_tqdm=False)

        llm.collective_rpc(_worker_configure, args=("mega_shared", "tier2_f8f8:d=4:s=8:f=8:rdma", False, 0.0, True))
        res = run_agentic_arm(llm, rounds, SamplingParams, flush_profile_fn=_worker_flush_profile)
        wall_s = res["total_s"]
        ms = res["profile"]["prof_ms"]
        calls = res["profile"]["layer_calls"]
        toks = res["profile"]["layer_toks"]

        def s_of(phase, key):
            return ms.get(f"{phase}.{key}", 0.0) / 1000.0

        print(f"\n=== 210s E2E Time Breakdown: tier2_f8f8 (f=8, +shared ovlp), Wall={wall_s:.2f}s ===", flush=True)
        for r in res["round_times"]:
            print(f"  Round {r['round']}: gen={r['gen_s']:6.2f}s | py_logprob={r['py_lp_s']:5.2f}s | in={r['in_toks']:6d} | out={r['out_toks']:4d}", flush=True)
        print(f"  Steps (calls/43): prefill={calls['prefill']/43:.1f} ({toks['prefill']//43} toks) | decode={calls['decode']/43:.1f} ({toks['decode']//43} toks)", flush=True)

        layer_tot = s_of("prefill", "layer_total") + s_of("decode", "layer_total")
        for ph in ("prefill", "decode", "TOTAL"):
            def g(k):
                return s_of("prefill", k) + s_of("decode", k) if ph == "TOTAL" else s_of(ph, k)
            lt = g("layer_total")
            attn = g("self_attn")
            mlp = g("mlp_total")
            hc_norm = max(lt - attn - mlp, 0.0)
            mega = g("mega_moe")
            ar = g("moe_outer_ar")
            gate = g("moe_gate")
            m_apply = g("moe_apply")
            m_run = g("moe_runner")
            prep = max(m_apply - mega, 0.0)
            router = max(m_run - m_apply - ar, 0.0)
            dense_other = max(mlp - m_run, 0.0)
            print(
                f"  [{ph:7s}] Layer={lt:6.2f}s ({100*lt/wall_s:4.1f}%) | "
                f"Attn={attn:6.2f}s ({100*attn/wall_s:4.1f}%) | "
                f"HC+Norm={hc_norm:5.2f}s ({100*hc_norm/wall_s:4.1f}%) | "
                f"MegaMoE={mega:6.2f}s ({100*mega/wall_s:4.1f}%) | "
                f"OuterAR={ar:5.2f}s ({100*ar/wall_s:4.1f}%) | "
                f"Router(gate={gate:.2f}s)={router:5.2f}s ({100*router/wall_s:4.1f}%) | "
                f"MoEPrep={prep:5.2f}s ({100*prep/wall_s:4.1f}%) | "
                f"DenseMLP={dense_other:5.2f}s ({100*dense_other/wall_s:4.1f}%)",
                flush=True,
            )
        other_s = max(wall_s - layer_tot - res["py_logprob_s"], 0.0)
        print(
            f"  [OUTSIDE] PyLogprobs={res['py_logprob_s']:5.2f}s ({100*res['py_logprob_s']/wall_s:4.1f}%) | "
            f"LMHead+Sampler+Host+Gaps={other_s:6.2f}s ({100*other_s/wall_s:4.1f}%)",
            flush=True,
        )
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps({
            "wall_s": round(wall_s, 2),
            "py_logprob_s": round(res["py_logprob_s"], 2),
            "round_times": res["round_times"],
            "layer_calls": calls,
            "layer_toks": toks,
            "prof_ms": {k: round(v, 2) for k, v in ms.items()},
        }, indent=2, ensure_ascii=False))
        print(f"Saved profile report to {args.output}", flush=True)
        return

    configs = [
        ("native_vllm (f=8, non-MegaMoE)", "native_f8", "", False, 0.00),
        ("tier2_f8f8 (f=8, no overlap)", "mega", "tier2_f8f8:d=4:s=8:f=8:rdma", False, 0.00),
        ("tier2_f8f8 (f=8, +shared ovlp)", "mega_shared", "tier2_f8f8:d=4:s=8:f=8:rdma", False, 0.00),
        ("tier2_84f8 (f=8, +shared ovlp)", "mega_shared", "tier2_84f8:d=4:s=8:f=8:rdma", False, 0.00),
    ]

    # Warmup ALL arms (native_f8 + 43-layer MegaMoE weight views + tier2_f8f8 + tier2_84f8) before timing!
    warm_p = rounds[0][0][:4]
    for _, mode, alg, use_flat, beta in configs:
        llm.collective_rpc(_worker_configure, args=(mode, alg, use_flat, beta))
        llm.generate(warm_p, SamplingParams(temperature=0.0, max_tokens=4), use_tqdm=False)

    import statistics
    per_arm_runs = {name: [] for name, *_ in configs}
    base_name = configs[0][0]
    args.output.parent.mkdir(parents=True, exist_ok=True)

    print(
        f"\n=== 43-Layer Full DS-V4-Flash Real Agentic Coding ({total_reqs} turns x {args.repeats} repeats, interleaved) ===",
        flush=True,
    )
    for rep in range(args.repeats):
        rep_base = None
        for name, mode, alg, use_flat, beta in configs:
            llm.collective_rpc(_worker_configure, args=(mode, alg, use_flat, beta))
            res = run_agentic_arm(llm, rounds, SamplingParams, enable_ppl=not args.no_ppl)
            if rep_base is None:
                rep_base = res
            spd = rep_base["total_s"] / res["total_s"]
            top1_match = (
                100.0
                * sum(a == b for a, b in zip(res["top1_ids"], rep_base["top1_ids"]))
                / max(len(rep_base["top1_ids"]), 1)
            )
            dppl = res["ppl"] - rep_base["ppl"]
            rec = {
                "repeat": rep + 1,
                "total_s": round(res["total_s"], 2),
                "speedup": round(spd, 4),
                "in_toks": res["in_toks"],
                "out_toks": res["out_toks"],
                "tok_per_s": round(res["tok_per_s"], 1),
                "ppl": round(res["ppl"], 5),
                "delta_ppl": round(dppl, 5),
                "top1_match": round(top1_match, 2),
                "turn0_echo": res["turn0_echo"],
                "gen0_preview": res["gen0"][:200],
            }
            per_arm_runs[name].append(rec)
            print(
                f"[R{rep + 1}/{args.repeats}] {name:30s} | Time={res['total_s']:6.2f}s ({spd:4.2f}x) | "
                f"{res['tok_per_s']:6.1f} tok/s | PPL={res['ppl']:6.4f} (Δ={dppl:+7.4f}) | "
                f"top1={top1_match:5.2f}% | echo={res['turn0_echo']}",
                flush=True,
            )

        # Save incrementally after each repeat
        base_mean_s = statistics.mean(r["total_s"] for r in per_arm_runs[base_name])
        summary = {}
        for name, *_ in configs:
            runs = per_arm_runs[name]
            ts = [r["total_s"] for r in runs]
            tps = [r["tok_per_s"] for r in runs]
            ppls = [r["ppl"] for r in runs]
            dppls = [r["delta_ppl"] for r in runs]
            t1s = [r["top1_match"] for r in runs]
            mean_s = statistics.mean(ts)
            std_s = statistics.stdev(ts) if len(ts) > 1 else 0.0
            summary[name] = {
                "repeats": len(runs),
                "mean_s": round(mean_s, 2),
                "std_s": round(std_s, 2),
                "min_s": round(min(ts), 2),
                "max_s": round(max(ts), 2),
                "mean_speedup": round(base_mean_s / mean_s, 4),
                "mean_tok_per_s": round(statistics.mean(tps), 1),
                "mean_ppl": round(statistics.mean(ppls), 5),
                "mean_delta_ppl": round(statistics.mean(dppls), 5),
                "mean_top1_match": round(statistics.mean(t1s), 2),
                "runs": runs,
            }
        args.output.write_text(json.dumps(summary, indent=2, ensure_ascii=False))

    print(f"\n=== {args.repeats}-Repeat Mean Summary ({total_reqs} turns Real Agentic Coding, f=8) ===", flush=True)
    for name, s in summary.items():
        print(
            f"[MEAN-{args.repeats}] {name:30s} | Time={s['mean_s']:6.2f} ± {s['std_s']:4.2f}s "
            f"(min={s['min_s']:6.2f}s, max={s['max_s']:6.2f}s) | {s['mean_speedup']:4.2f}x | "
            f"{s['mean_tok_per_s']:6.1f} tok/s | PPL={s['mean_ppl']:6.4f} (Δ={s['mean_delta_ppl']:+7.4f}) | "
            f"top1={s['mean_top1_match']:5.2f}%",
            flush=True,
        )
    print(f"Saved Agentic Coding E2E report to {args.output}", flush=True)


if __name__ == "__main__":
    main()
