"""CPU contract tests; NPU compute and distributed transport are test doubles."""
import ast
from dataclasses import dataclass
import importlib.util
from pathlib import Path
import sys
from types import ModuleType, SimpleNamespace
import unittest
from unittest import mock

import torch


ROOT = Path(__file__).resolve().parents[1]
EXTENSION = ROOT / "mc2/mega_moe/torch_extension"


def load_scaleout():
    # Preserve the real public signature without importing the NPU/JIT builder.
    tree = ast.parse((EXTENSION / "mega_moe.py").read_text())
    api = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "mega_moe")
    api.body, api.decorator_list, api.returns = [ast.Pass()], [], None
    for arg in api.args.posonlyargs + api.args.args + api.args.kwonlyargs:
        arg.annotation = None
    api.args.defaults = [ast.Constant(None) for _ in api.args.defaults]
    api.args.kw_defaults = [ast.Constant(None) if d is not None else None for d in api.args.kw_defaults]
    namespace = {}
    exec(compile(ast.fix_missing_locations(ast.Module(body=[api], type_ignores=[])), "mega_moe_api", "exec"), namespace)
    dependency = ModuleType("_scaleout_cpu.mega_moe")
    dependency.SymmBuffer = object
    dependency.get_symm_buffer_for_mega_moe = mock.Mock()
    dependency.mega_moe = namespace["mega_moe"]
    package = ModuleType("_scaleout_cpu")
    package.__path__ = [str(EXTENSION)]
    spec = importlib.util.spec_from_file_location("_scaleout_cpu.mega_moe_scaleout", EXTENSION / "mega_moe_scaleout.py")
    module = importlib.util.module_from_spec(spec)
    modules = {package.__name__: package, dependency.__name__: dependency,
               spec.name: module, "torch_npu": ModuleType("torch_npu")}
    with mock.patch.dict(sys.modules, modules):
        spec.loader.exec_module(module)
    return module, dependency.mega_moe


scaleout, public_api = load_scaleout()


class ScaleOutCpuTests(unittest.TestCase):
    def test_ep_subgroup_uses_world_ranks(self):
        for ep_ranks in (list(range(8, 16)), list(range(0, 16, 2))):
            with self.subTest(ep_ranks=ep_ranks):
                dist = mock.Mock()
                dist.get_rank.return_value = 5
                dist.get_world_size.return_value = 8
                dist.get_process_group_ranks.return_value = ep_ranks
                dist.get_backend.return_value = "hccl"
                dist.new_group.side_effect = lambda **kw: tuple(kw["ranks"])
                with mock.patch.object(scaleout, "dist", dist):
                    topo = scaleout.ScaleOutTopology.build("ep", domain_size=4, warmup=False)
                expected = [ep_ranks[:4], ep_ranks[4:]] + [[ep_ranks[i], ep_ranks[i + 4]] for i in range(4)]
                self.assertEqual([c.kwargs["ranks"] for c in dist.new_group.call_args_list], expected)
                self.assertTrue(all(c.kwargs["use_local_synchronization"] for c in dist.new_group.call_args_list))
                self.assertTrue(all(c.kwargs["backend"] == "hccl" for c in dist.new_group.call_args_list))
                self.assertEqual(topo.dom_group, tuple(ep_ranks[4:]))
                self.assertEqual(topo.rail_group, (ep_ranks[1], ep_ranks[5]))

    def make_runner(self):
        runner = scaleout.DSV4ScaleOutMegaMoe.__new__(scaleout.DSV4ScaleOutMegaMoe)
        runner.hidden_size, runner.top_k, runner.max_chunk = 4, 2, 4
        runner.backend = "fused_rdma"
        runner.fallback_cfg = SimpleNamespace(enabled=False)
        runner.topo = SimpleNamespace(ep_group="ep")
        return runner

    def test_fused_shared_arguments_bind_public_api(self):
        runner = self.make_runner()
        runner.sym_fused = SimpleNamespace()
        runner.fused_comm_alg = "tier2_f8f8:d=4:s=4:rdma"
        runner.activation, runner.activation_clamp = "swiglu", 10.0
        shared = (["w1"], ["w2"], ["s1"], ["s2"])
        op = mock.create_autospec(public_api, return_value=("output", None))
        with mock.patch.object(scaleout, "mega_moe", op):
            out = runner._forward_chunk_fused_rdma(None, None, None, [], [], [], [], shared)
        self.assertEqual(out, "output")
        self.assertEqual(op.call_args.kwargs["shared_l1_weights"], shared[0])
        self.assertEqual(op.call_args.kwargs["shared_l2_weights_sf"], shared[3])

    def test_static_bucket_pads_and_chunks_without_count_collective(self):
        runner = self.make_runner()
        seen = []

        def compute(x, ids, probs, *args):
            seen.append((x.clone(), ids.clone(), probs.clone()))
            return x

        runner._forward_chunk_fused_rdma = compute
        real_zeros, real_full = torch.zeros, torch.full

        def cpu_factory(factory):
            def wrapped(*args, **kwargs):
                if kwargs.get("device") == "npu":
                    kwargs["device"] = "cpu"
                return factory(*args, **kwargs)
            return wrapped

        x = torch.arange(12).view(3, 4).bfloat16()
        ids = torch.ones((3, 2), dtype=torch.int32)
        probs = torch.ones((3, 2))
        with mock.patch.object(scaleout, "dist") as dist, \
             mock.patch.object(torch, "zeros", cpu_factory(real_zeros)), \
             mock.patch.object(torch, "full", cpu_factory(real_full)):
            out = runner.forward(x, ids, probs, [], [], [], [], batch_size_per_rank=5)
        dist.all_reduce.assert_not_called()
        self.assertTrue(torch.equal(out, x))
        self.assertEqual([v[0].size(0) for v in seen], [4, 1])
        self.assertTrue(torch.all(seen[0][1][-1] == -1))
        self.assertTrue(torch.all(seen[1][2] == 0))

    def test_static_bucket_rejects_truncation(self):
        runner = self.make_runner()
        with self.assertRaisesRegex(ValueError, "cover the local batch"):
            runner.forward(torch.zeros(3, 4), torch.zeros(3, 2), torch.zeros(3, 2), [], [], [], [], batch_size_per_rank=2)

    def test_dynamic_alignment_rejected_before_capture_collective(self):
        runner = self.make_runner()
        npu = SimpleNamespace(is_current_stream_capturing=lambda: True)
        with mock.patch.object(torch, "npu", npu, create=True), mock.patch.object(scaleout, "dist") as dist:
            with self.assertRaisesRegex(RuntimeError, "batch_size_per_rank"):
                runner.forward(torch.zeros(3, 4), torch.zeros(3, 2), torch.zeros(3, 2), [], [], [], [], align_batch_across_ep=True)
        dist.all_reduce.assert_not_called()

    def test_patch_uses_shape_or_explicit_bucket(self):
        @dataclass
        class Result:
            routed_out: torch.Tensor

        class AllGather:
            pass

        class Method:
            pass

        topo = SimpleNamespace(world_size=8, rank=7)
        ctx = SimpleNamespace(moe_comm_method=AllGather())
        modules = {}
        for name in ("vllm", "vllm.distributed", "vllm_ascend", "vllm_ascend.ops", "vllm_ascend.ops.fused_moe",
                     "vllm_ascend.ops.fused_moe.moe_comm_method", "vllm_ascend.ops.fused_moe.routed_experts",
                     "vllm_ascend.quantization", "vllm_ascend.quantization.methods",
                     "vllm_ascend.quantization.methods.w8a8", "vllm_ascend.quantization.methods.w8a8.w8a8_dynamic"):
            modules[name] = ModuleType(name)
        modules["vllm.distributed"].get_ep_group = lambda: SimpleNamespace(device_group="ep")
        modules["vllm_ascend.ops.fused_moe.moe_comm_method"].AllGatherCommImpl = AllGather
        modules["vllm_ascend.ops.fused_moe.moe_comm_method"].FusedExpertsResult = Result
        modules["vllm_ascend.ops.fused_moe.routed_experts"]._EXTRA_CTX = ctx
        modules["vllm_ascend.quantization.methods.w8a8.w8a8_dynamic"].AscendW8A8DynamicFusedMoEMethod = Method
        runner = mock.Mock()
        runner.forward.side_effect = lambda x, *args, **kwargs: x
        layer = SimpleNamespace(_dsv4_scaleout_megamoe_cache=([], [], [], []))
        x, ids, probs = torch.zeros(10, 4).bfloat16(), torch.zeros(10, 2), torch.zeros(10, 2)
        with mock.patch.dict(sys.modules, modules), \
             mock.patch.object(scaleout.ScaleOutTopology, "build", return_value=topo), \
             mock.patch.object(scaleout, "DSV4ScaleOutMegaMoe", return_value=runner):
            scaleout.patch_vllm_ascend_dsv4_scaleout(static_batch_size_per_rank=4)
            Method().apply(layer, x, probs, ids)
            self.assertEqual(runner.forward.call_args.kwargs, {"batch_size_per_rank": 2})
            self.assertEqual(runner.forward.call_args.args[0].size(0), 0)  # empty last shard
            ctx.moe_comm_method = object()
            Method().apply(layer, x[:3], probs[:3], ids[:3])
            self.assertEqual(runner.forward.call_args.kwargs, {"align_batch_across_ep": False, "batch_size_per_rank": 4})


if __name__ == "__main__":
    unittest.main()
