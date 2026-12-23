# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""The native engine's half of V4.1's context parallelism: how a sequence is cut, its log-probs put
together again, and the loss scaled, over 2 and 4 gloo ranks on the CPU against one.

The engine's own methods run around the tiny V4.1 model with LoRA, and Megatron's own schedule step
applies its factors to the loss; only the last step, Megatron DDP's average over DP x CP, is
written out here. The model's half is ``tests/unit/models/deepseek_v41/test_context_parallel.py``.
"""

from collections import defaultdict
from types import SimpleNamespace

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from atomrl.engine.training.bridges import dsv41
from atomrl.engine.training.megatron_native_engine import MegatronNativeEngine
from atomrl.engine.training.model_specs import DSV41
from tests.unit.models.deepseek_v41 import test_context_parallel as model_test

pytest.importorskip("megatron", reason="Megatron backend is optional in CPU CI")

# 48 divides over 2 and 4 spans of a multiple of 8; 41 leaves the fourth of 4 only padding
LENGTHS = [48, 41]
MICROBATCHES = 3
TOP_K = 2


def _engine(cp, model):
    config = SimpleNamespace(context_parallel_size=cp, fp8=None)
    engine = object.__new__(MegatronNativeEngine)
    engine._spec, engine._tfcfg, engine.module = DSV41, config, model
    engine._cp, engine._tp, engine._sp = cp, 1, False
    # half the tiny window (8), as sequence_alignment is half the release's (128)
    engine._dsv4_align = 4 if cp > 1 else 1
    engine._logprob_chunk_size, engine.engine_config = 5, {}
    engine._r3_enabled, engine._r3_append = False, False
    engine._pad_logged = True
    return engine


def _wrapped(cp):
    from atomrl.models.deepseek_v41 import lora

    stage = model_test._model(recompute=True, parts=False, fp32=True)
    spec = lora.LoRASpec(
        rank=4,
        alpha=4,
        targets=("attn.wq_a", "attn.wkv", "attn.wo_b", "ffn.shared_experts.w3"),
        layers=(4, 8),
    )
    lora.attach(stage, spec)
    with torch.no_grad():
        for name, p in stage.named_parameters():
            if name.endswith("lora_B.weight"):
                g = torch.Generator().manual_seed(len(name))
                p.copy_(0.1 * torch.randn(p.shape, generator=g))
    config = SimpleNamespace(context_parallel_size=cp)
    return dsv41.megatron_model_class()(config, stage)


def _loss_over_the_schedule(engine, token_lp, advantage):
    """`token_lp`'s loss as it leaves Megatron's schedule, one of MICROBATCHES."""
    from megatron.core.pipeline_parallel.schedules import forward_step_calc_loss

    stats = defaultdict(float, sc={})
    engine._row_policy_loss = lambda *_a, **_k: ((token_lp * advantage).sum(), stats)

    class Plan(SimpleNamespace):
        def __getattr__(self, _name):
            return None

    config = SimpleNamespace(timers=None, calculate_per_token_loss=False)
    loss, _ = forward_step_calc_loss(
        torch.nn.Module(),
        token_lp,
        lambda _out: engine._bin_policy_loss(
            Plan(cfg=lambda _key, default: default),
            [(0, 0, 0)],
            [token_lp],
            MICROBATCHES,
        ),
        config,
        None,
        False,
        MICROBATCHES,
        [],
        cp_group_size=engine._cp,
        is_last_stage=True,
    )
    return loss


def _row(engine, length, training):
    ids = model_test._ids()[0, :length]
    out, layouts = engine._pp_forward_model(
        engine.module, {"rows": [], "ids_list": [ids]}
    )
    return engine._cp_row_logprob_entropy(
        engine._packed_logits(out, 1.0),
        ids,
        layouts[0],
        training=training,
        want_entropy=not training,
    )


def _run(cp, length):
    engine = _engine(cp, _wrapped(cp))
    engine.module.eval()
    with torch.no_grad():
        old_lp, entropy = _row(engine, length, training=False)
    engine.module.train()
    token_lp, _ = _row(engine, length, training=True)
    g = torch.Generator().manual_seed(11)
    _loss_over_the_schedule(
        engine, token_lp, torch.randn(length - 1, generator=g)
    ).backward()
    grads = {n: p.grad for n, p in engine.module.named_parameters() if p.requires_grad}
    if cp > 1:
        for grad in grads.values():  # what Megatron's DDP does over DP x CP
            dist.all_reduce(grad)
            grad /= cp
    # the filler an expert-parallel group gives a rank with fewer microbatches
    engine._pp_forward_model(
        engine.module, {"rows": [], "ids_list": [torch.zeros(2, dtype=torch.long)]}
    )
    return {
        "lp": token_lp.detach(),
        "old_lp": old_lp,
        "entropy": entropy,
        "grads": grads,
    }


def _routes(cp, length):
    """The routes the engine hands the model for this rank's tokens."""
    seen = {}

    def model(input_ids, routes, **_):
        seen.update(ids=input_ids, routes=routes)

    engine = _engine(cp, model)
    engine._r3_enabled, engine._num_experts = True, 8
    engine._r3_layer_indices = [0, 1]
    g = torch.Generator().manual_seed(13)
    engine._r3_batch_routes = (
        torch.rand(1, length - 1, 2, 8, generator=g).topk(TOP_K).indices
    )
    ids = torch.arange(length)
    engine._pp_forward_model(model, {"rows": [(0, 0, length)], "ids_list": [ids]})
    return seen


def _worker(rank, size, length, out):
    from megatron.core import parallel_state

    torch.set_num_threads(1)
    dist.init_process_group(
        "gloo", init_method=f"file://{out}/store", rank=rank, world_size=size
    )
    parallel_state.get_context_parallel_rank = lambda *_a, **_k: rank
    parallel_state.get_context_parallel_group = lambda *_a, **_k: dist.group.WORLD
    parallel_state.get_tensor_model_parallel_rank = lambda *_a, **_k: 0
    try:
        torch.save(
            {**_run(size, length), "r3": _routes(size, length)}, f"{out}/{rank}.pt"
        )
    finally:
        dist.destroy_process_group()


@pytest.mark.parametrize("length", LENGTHS)
@pytest.mark.parametrize("size", [2, 4])
def test_the_ranks_train_a_sequence_as_one_does(size, length, tmp_path, monkeypatch):
    from megatron.core import parallel_state

    monkeypatch.setattr(
        parallel_state, "get_context_parallel_rank", lambda *_a, **_k: 0
    )
    monkeypatch.setattr(
        parallel_state, "get_tensor_model_parallel_rank", lambda *_a, **_k: 0
    )
    monkeypatch.setattr(
        model_test.model_module, "INDEXER_QUERY_CHUNK", model_test.QUERY_CHUNK
    )
    one, routes = _run(1, length), _routes(1, length)
    mp.spawn(_worker, args=(size, length, str(tmp_path)), nprocs=size)
    ranks = [torch.load(tmp_path / f"{r}.pt") for r in range(size)]

    for r in ranks:  # every rank has the whole sequence's, in order
        for what in ("lp", "old_lp", "entropy"):
            assert r[what].shape == one[what].shape == (length - 1,)
            torch.testing.assert_close(r[what], one[what], rtol=0, atol=1e-5)
        assert r["grads"].keys() == one["grads"].keys() and one["grads"]
        for name, whole in one["grads"].items():
            assert whole.norm() > 0, name
            assert (r["grads"][name] - whole).norm() <= 1e-4 * whole.norm(), name

    for what in ("ids", "routes"):
        assert torch.equal(
            torch.cat([r["r3"][what] for r in ranks], dim=1)[:, :length], routes[what]
        )


def test_a_microbatch_is_one_row_under_context_parallelism(monkeypatch):
    monkeypatch.setattr(torch.Tensor, "to", lambda self, *_a, **_k: self)
    seqs, rows = torch.zeros(3, 16, dtype=torch.long), [(0, 0, 4), (1, 0, 5), (2, 0, 6)]
    bins = {}
    for cp in (1, 2):
        engine = _engine(cp, None)
        engine._dynamic_batch, engine._max_tokens_per_gpu = True, 1000
        bins[cp] = [mb["rows"] for mb in engine._build_microbatches(seqs, rows)]
    assert [len(b) for b in bins[1]] == [3] and bins[2] == [[r] for r in rows]


def test_a_span_holds_the_window_and_nothing_changes_without_context_parallelism():
    for cp, want in ((1, 1), (2, 128)):
        engine = _engine(cp, None)
        engine._dsv4_align = DSV41.sequence_alignment(engine._tfcfg)
        assert engine._token_align() == want
