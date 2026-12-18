"""Pre-capture runtime hook for DeepSeek-V4-Flash ACLGraph (FULL_DECODE_ONLY) E2E benchmarking.

Activated ONLY when env var `DSV4_ACLGRAPH_MODE` is set:
  - `native_f8`            : Native vLLM-Ascend MoE + f=8 slow-link inflation (7 extra dummy all_reduce)
  - `mega_shared_bf16_f8`  : MegaMoE Two-Tier BF16 (no comm quant) + In-Kernel Shared Expert Overlap + f=8
  - `mega_shared_f8f8_f8`  : MegaMoE Two-Tier INT8 + In-Kernel Shared Expert Overlap + f=8
"""
import os
import time

_INSTALLED = False
_STATE = {
    "init_done": False,
    "mode": "",
    "alg": "",
    "orig_apply": None,
    "orig_runner_forward": None,
    "active_shared": None,
    "active_x_bf16": None,
    "mod": None,
    "sym_t2": None,
    "ep_group": None,
    "mega_group": None,
    "rank": 0,
    "world": 8,
    "dom_sz": 4,
    "max_chunk": 512,
    "prefill_s": 0.0,
    "prefill_steps": 0,
    "prefill_toks": 0,
    "decode_s": 0.0,
    "decode_steps": 0,
    "decode_toks": 0,
}


def install_if_requested():
    global _INSTALLED
    mode = os.environ.get("DSV4_ACLGRAPH_MODE", "").strip()
    if not mode or _INSTALLED:
        return
    _INSTALLED = True
    _STATE["mode"] = mode
    if mode == "mega_shared_bf16_f8":
        _STATE["alg"] = "tier2_bf16:d=4:s=8:f=8:rdma"
    elif mode == "mega_shared_bf16_f1":
        _STATE["alg"] = "tier2_bf16:d=4:s=8:f=1:rdma"
    elif mode == "mega_shared_f8f8_f8":
        _STATE["alg"] = "tier2_f8f8:d=4:s=8:f=8:rdma"
    elif mode == "mega_shared_f8f8_f1":
        _STATE["alg"] = "tier2_f8f8:d=4:s=8:f=1:rdma"
    elif mode == "mega_shared_flat_f1":
        _STATE["alg"] = "flat:d=4:s=8:f=1"
    elif mode == "mega_shared_flat_f8":
        _STATE["alg"] = "flat:d=4:s=8:f=8"
    elif mode in ("native_f1", "native_f8", "native_a2a_roce_f8"):
        _STATE["alg"] = ""
    else:
        raise ValueError(f"Unknown DSV4_ACLGRAPH_MODE={mode!r}")

    from importlib import import_module
    import torch
    import torch.distributed as dist
    import torch.nn.functional as F
    import torch_npu
    from vllm.distributed import get_ep_group
    from vllm_ascend.ops.fused_moe.fused_moe import AscendMoERunner
    from vllm_ascend.ops.fused_moe.moe_comm_method import AllGatherCommImpl, FusedExpertsResult
    from vllm_ascend.ops.fused_moe.routed_experts import _EXTRA_CTX
    from vllm_ascend.quantization.methods.w8a8.w8a8_dynamic import AscendW8A8DynamicFusedMoEMethod

    st = _STATE
    st["orig_apply"] = AscendW8A8DynamicFusedMoEMethod.apply
    st["orig_forward_impl"] = AscendMoERunner._forward_impl
    st["orig_apply_scale"] = AscendMoERunner._maybe_apply_routed_scale_to_output
    st["orig_reduce_shared"] = AscendMoERunner._maybe_reduce_shared_expert_output
    if st["mode"].startswith("mega_shared"):
        st["mod"] = import_module("cann_ops_transformer_custom.ops.mc2.mega_moe.mega_moe")
        if not hasattr(torch.ops, "dsv4_hook") or not hasattr(torch.ops.dsv4_hook, "maybe_pad_moe"):
            _lib_def = torch.library.Library("dsv4_hook", "DEF")
            _lib_def.define("maybe_pad_moe(Tensor x, Tensor ids, Tensor probs, int b_max) -> (Tensor, Tensor, Tensor)")

            def _maybe_pad_impl(x_t, ids_t, probs_t, b_max):
                pad = b_max - x_t.size(0)
                if pad > 0:
                    return (
                        F.pad(x_t, (0, 0, 0, pad)),
                        F.pad(ids_t, (0, 0, 0, pad), value=-1),
                        F.pad(probs_t, (0, 0, 0, pad)),
                    )
                return x_t, ids_t, probs_t

            def _maybe_pad_meta(x_t, ids_t, probs_t, b_max):
                return (
                    x_t.new_empty((b_max, x_t.size(1))),
                    ids_t.new_empty((b_max, ids_t.size(1))),
                    probs_t.new_empty((b_max, probs_t.size(1))),
                )

            _lib_impl = torch.library.Library("dsv4_hook", "IMPL")
            _lib_impl.impl("maybe_pad_moe", _maybe_pad_impl, "CompositeExplicitAutograd")
            _lib_impl.impl("maybe_pad_moe", _maybe_pad_meta, "Meta")
            st["_lib_def"] = _lib_def
            st["_lib_impl"] = _lib_impl

    def _lazy_init():
        if st["init_done"]:
            return
        ep_dev_grp = get_ep_group().device_group
        rank = dist.get_rank(group=ep_dev_grp)
        world = dist.get_world_size(group=ep_dev_grp)
        assert world == 8
        st["ep_group"] = ep_dev_grp
        st["rank"] = rank
        st["world"] = world
        if st["mode"].startswith("mega_shared"):
            # Synchronize all 8 ranks after load_model() so new_group() never hits HCCL connect timeout
            dist.all_reduce(torch.ones(1, device="npu"), group=ep_dev_grp)
            torch.npu.synchronize()
            mod = st["mod"]
            max_c = st["max_chunk"]
            H, INTER, EXPERTS, TOPK = 4096, 2048, 256, 6
            # Create dedicated HCCL group with 512 MB buffer (1024 MB symm window) so max_chunk=512 fits in 1 shot
            try:
                opts = torch_npu._C._distributed_c10d.ProcessGroupHCCL.Options()
                opts.hccl_config = {"hccl_buffer_size": 512}
                mega_grp = dist.new_group(ranks=list(range(world)), backend="hccl", pg_options=opts)
            except Exception as e:
                if rank == 0:
                    print(f"[dsv4_aclgraph_hook] WARN: new_group(512MB) failed ({e}), falling back to ep_group + max_chunk=256", flush=True)
                mega_grp = ep_dev_grp
                max_c = 256
                st["max_chunk"] = 256
            dist.all_reduce(torch.ones(1, device="npu"), group=mega_grp)
            torch.npu.synchronize()
            sym_t2 = mod.get_symm_buffer_for_mega_moe(
                mega_grp, EXPERTS, max_c, TOPK, H, INTER,
                max_recv_token_num=max_c * world * TOPK,
                dispatch_quant_mode=2, dispatch_quant_out_dtype=torch.int8,
                comm_alg=st["alg"],
            )
            st["mega_group"] = mega_grp
            st["sym_t2"] = sym_t2
        st["init_done"] = True
        if rank == 0:
            print(f"[dsv4_aclgraph_hook] Initialized mode={st['mode']} alg={st['alg']} max_chunk={st['max_chunk']}", flush=True)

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
        if st["mode"] == "native_f1":
            return st["orig_apply"](
                self_method, layer, x, topk_weights, topk_ids, shared_experts, shared_experts_input, *args, **kwargs
            )
        if st["mode"] == "native_f8":
            res = st["orig_apply"](
                self_method, layer, x, topk_weights, topk_ids, shared_experts, shared_experts_input, *args, **kwargs
            )
            dummy = res.routed_out.clone()
            for _ in range(7):
                dist.all_reduce(dummy, group=st["ep_group"])
            return res
        if st["mode"] == "native_a2a_roce_f8":
            # Native vLLM-Ascend MoE + realistic flat All-to-All over f=8 RoCE (Dispatch + Combine):
            # Conservative cross-domain volume: 50% of top-6 slots = 3 * b_local tokens in BF16 per rank,
            # x8 slow-link factor for Dispatch and x8 for Combine (using real HCCL all_to_all_single).
            res = st["orig_apply"](
                self_method, layer, x, topk_weights, topk_ids, shared_experts, shared_experts_input, *args, **kwargs
            )
            T_total = x.size(0)
            b_local = max((T_total + st["world"] - 1) // st["world"], 1)
            # Round rows up to multiple of world (8) for equal-split all_to_all_single
            a2a_rows = ((3 * b_local + st["world"] - 1) // st["world"]) * st["world"]
            a2a_send = torch.zeros((a2a_rows, 4096), dtype=torch.bfloat16, device="npu")
            a2a_recv = torch.empty_like(a2a_send)
            for _ in range(16):
                dist.all_to_all_single(a2a_recv, a2a_send, group=st["ep_group"])
            return res

        w1_l, w2_l, s1_l, s2_l = _get_layer_views(layer)
        raw_x = st["active_x_bf16"]
        use_raw_bf16 = raw_x is not None and raw_x.dtype == torch.bfloat16 and raw_x.size(0) == topk_ids.size(0)

        is_allgather = isinstance(_EXTRA_CTX.moe_comm_method, AllGatherCommImpl)
        if is_allgather:
            T_total = topk_ids.size(0)
            b_max = max((T_total + st["world"] - 1) // st["world"], 1)
            start = min(st["rank"] * b_max, T_total)
            end = min(start + b_max, T_total)
            b_local = end - start
            if use_raw_bf16:
                x_bf16 = raw_x[start:end].contiguous()
            elif x.dtype == torch.int8 and getattr(layer, "ascend_pertoken_scale", None) is not None:
                x_bf16 = (x[start:end].to(torch.float32) * layer.ascend_pertoken_scale[start:end].view(-1, 1)).to(torch.bfloat16).contiguous()
            else:
                x_bf16 = x[start:end].to(torch.bfloat16).contiguous()
            ids_slice = topk_ids[start:end]
            probs_slice = topk_weights[start:end]
        else:
            T_total = topk_ids.size(0)
            b_local = T_total
            b_max = max(b_local, 1)
            if use_raw_bf16:
                x_bf16 = raw_x.contiguous()
            elif x.dtype == torch.int8 and getattr(layer, "ascend_pertoken_scale", None) is not None:
                x_bf16 = (x.to(torch.float32) * layer.ascend_pertoken_scale.view(-1, 1)).to(torch.bfloat16).contiguous()
            else:
                x_bf16 = x.to(torch.bfloat16).contiguous()
            ids_slice = topk_ids
            probs_slice = topk_weights

        ids_i32 = ids_slice if (ids_slice.dtype == torch.int32 and ids_slice.is_contiguous()) else ids_slice.to(torch.int32).contiguous()
        probs_f32 = probs_slice if (probs_slice.dtype == torch.float32 and probs_slice.is_contiguous()) else probs_slice.to(torch.float32).contiguous()

        # Dynamo-opaque conditional pad: emits ZERO NPU kernels when pad==0 (all ACLGraph Decode sizes)
        # while still safely padding dynamic Prefill batches where T_total % world != 0.
        x_bf16, ids_i32, probs_f32 = torch.ops.dsv4_hook.maybe_pad_moe(x_bf16, ids_i32, probs_f32, b_max)

        sym = st["sym_t2"]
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
        if b_max <= max_c:
            yc, _ = st["mod"].mega_moe(
                x_bf16, ids_i32, probs_f32,
                w1_l, w2_l, sym,
                l1_weights_sf=s1_l, l2_weights_sf=s2_l,
                activation="swiglu", activation_clamp=10.0,
                **extra_kw,
            )
            y_local = yc[:b_local]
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
        if y_local.dtype != torch.bfloat16:
            y_local = y_local.to(torch.bfloat16)
        if is_allgather:
            out = torch.zeros((T_total, x_bf16.size(1)), dtype=torch.bfloat16, device="npu")
            out[start:end].copy_(y_local)
        else:
            out = y_local
        return FusedExpertsResult(routed_out=out)

    def _patched_forward_impl(
        self_runner,
        hidden_states,
        router_logits,
        shared_experts_input,
        input_ids=None,
    ):
        if st["mode"].startswith("mega_shared") and self_runner.ascend_shared_experts is not None:
            with self_runner._sequence_parallel_context():
                shared_hidden_states = shared_experts_input if shared_experts_input is not None else hidden_states
                if self_runner.is_internal_router:
                    gate = self_runner.gate
                    assert gate is not None
                    router_logits = F.linear(
                        shared_hidden_states.float(),
                        gate.weight_fp32 if hasattr(gate, "weight_fp32") else gate.weight.to(torch.float32),
                    )
                st["active_shared"] = (
                    self_runner.ascend_shared_experts,
                    self_runner.moe_config.tp_group.device_group,
                    float(self_runner.routed_scaling_factor),
                )
                st["active_x_bf16"] = hidden_states
                try:
                    routed_out, _ = self_runner.routed_experts.forward_impl(
                        hidden_states=hidden_states,
                        router_logits=router_logits,
                        input_ids=input_ids,
                    )
                finally:
                    st["active_shared"] = None
                    st["active_x_bf16"] = None
                # Return (routed_out, routed_out) to satisfy _moe_forward_shared 2-tensor schema with 0 alloc;
                # _patched_apply_scale drops shared_output to None so MoERunner.forward skips add & *1.5.
                return routed_out, routed_out
        return st["orig_forward_impl"](
            self_runner,
            hidden_states,
            router_logits,
            shared_experts_input,
            input_ids=input_ids,
        )

    def _patched_reduce_shared(self_runner, shared_output, fused_output_is_reduced=None):
        if st["mode"].startswith("mega_shared") and self_runner.ascend_shared_experts is not None:
            return None
        return st["orig_reduce_shared"](self_runner, shared_output, fused_output_is_reduced)

    def _patched_apply_scale(self_runner, shared_output, fused_output):
        if st["mode"].startswith("mega_shared") and self_runner.ascend_shared_experts is not None:
            return None, fused_output
        return st["orig_apply_scale"](self_runner, shared_output, fused_output)

    AscendW8A8DynamicFusedMoEMethod.apply = _patched_apply
    AscendMoERunner._forward_impl = _patched_forward_impl
    AscendMoERunner._maybe_reduce_shared_expert_output = _patched_reduce_shared
    AscendMoERunner._maybe_apply_routed_scale_to_output = _patched_apply_scale

    from vllm_ascend.worker.worker import NPUWorker
    _orig_load_model = NPUWorker.load_model

    def _patched_load_model(self_w):
        res = _orig_load_model(self_w)
        _lazy_init()
        if st["mode"].startswith("mega_shared"):
            model = self_w.model_runner.get_model()
            n_pre = 0
            for m in model.modules():
                if isinstance(m, AscendMoERunner):
                    _get_layer_views(m.routed_experts)
                    if m.ascend_shared_experts is not None:
                        _get_shared_views(m.ascend_shared_experts, m.moe_config.tp_group.device_group)
                    n_pre += 1
            if st["rank"] == 0:
                print(f"[dsv4_aclgraph_hook] Pre-populated {n_pre} MoE layers (views + shared + out_cache)", flush=True)
        return res

    NPUWorker.load_model = _patched_load_model

    _orig_exec = NPUWorker.execute_model

    def _timed_exec(self_w, scheduler_output):
        t0 = time.perf_counter()
        out = _orig_exec(self_w, scheduler_output)
        dt = time.perf_counter() - t0
        ntok = int(getattr(scheduler_output, "total_num_scheduled_tokens", 0))
        if ntok > 64:
            st["prefill_s"] += dt
            st["prefill_steps"] += 1
            st["prefill_toks"] += ntok
        elif ntok > 0:
            st["decode_s"] += dt
            st["decode_steps"] += 1
            st["decode_toks"] += ntok
        return out

    NPUWorker.execute_model = _timed_exec


class AclGraphWorkerExtension:
    """vLLM worker_extension_cls whose module import installs the pre-capture hook + step timing RPCs."""

    def reset_step_timing(self):
        st = _STATE
        st["prefill_s"] = 0.0
        st["prefill_steps"] = 0
        st["prefill_toks"] = 0
        st["decode_s"] = 0.0
        st["decode_steps"] = 0
        st["decode_toks"] = 0
        return True

    def get_step_timing(self):
        st = _STATE
        return {
            "rank": st["rank"],
            "prefill_s": round(st["prefill_s"], 3),
            "prefill_steps": st["prefill_steps"],
            "prefill_toks": st["prefill_toks"],
            "decode_s": round(st["decode_s"], 3),
            "decode_steps": st["decode_steps"],
            "decode_toks": st["decode_toks"],
        }


install_if_requested()
