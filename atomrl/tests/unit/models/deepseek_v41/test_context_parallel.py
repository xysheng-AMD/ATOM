# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""One sequence over 2 and 4 context-parallel ranks against the same sequence on one, on the tiny
8-layer config: gloo processes on the CPU, every rank with the same weights and its own span.

In the release's dtypes the forward has to agree bit for bit, down to which positions each query
picks: a rank computes each token from the same operands in the same order. The gradients are sums
over the ranks, rounded to bf16 in other places than one rank's (a gradient that mostly cancels, as
a hyper-connection's base does, moves by tens of percent), so each parameter's is held to one
rank's in fp32, where a gradient that got lost between the ranks shows.
"""

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from atomrl.models.deepseek_v41 import model as model_module
from atomrl.models.deepseek_v41.context_parallel import ContextShard
from atomrl.models.deepseek_v41.engram import EngramLayout, EngramTable
from atomrl.models.deepseek_v41.model import DSV41Model

from tests.unit.models.deepseek_v41.test_model_vs_reference import (
    TINY,
    _config,
    _init,
    _token_map,
)

TOTAL = 48
QUERY_CHUNK = 5  # smaller than a span, and no divisor of one


def _model(recompute, parts, fp32):
    layout = EngramLayout.from_config(_config((1,)))
    rows = (sum(p for per_ngram in layout.primes[0] for p in per_ngram),)
    m = DSV41Model(
        _config(rows),
        token_map=torch.tensor(_token_map()),
        recompute=recompute,
        recompute_parts=parts,
    )
    with torch.no_grad():
        _init(m, 0)
    if fp32:
        m.float()
        for table in m.modules():
            if isinstance(table, EngramTable):  # its rows come out in bf16
                table.register_forward_hook(lambda _m, _args, rows: rows.float())
    return m


def _ids():
    g = torch.Generator().manual_seed(3)
    return torch.randint(0, TINY["vocab_size"], (1, TOTAL), generator=g)


def _run(shard, recompute, parts, fp32):
    """A training forward and backward over `shard`'s span (None: the whole sequence): the logits,
    each selection in positions of the whole sequence, and every gradient."""
    model_module.INDEXER_QUERY_CHUNK = QUERY_CHUNK
    model = _model(recompute, parts, fp32)
    first = 0 if shard is None else shard.start
    length = TOTAL if shard is None else shard.length
    offset = length if shard is None else length + TINY["window_size"] - 1
    picked, blocks = {}, {}

    def record(name):
        def hook(_module, args, out):
            picked[name] = torch.where(out >= 0, out - offset, -1)
            if args[5].candidates is not None:
                blocks[name] = args[5].candidates

        return hook

    for name, m in model.named_modules():
        if isinstance(m, model_module.Indexer):
            m.register_forward_hook(record(name))
    span = slice(first, first + length)
    logits = model(_ids()[:, span], shard=shard)
    w = torch.randn(
        1, TOTAL, TINY["vocab_size"], generator=torch.Generator().manual_seed(7)
    )
    (logits * w[:, span]).sum().backward()
    grads = {
        n: p.grad.float() for n, p in model.named_parameters() if p.grad is not None
    }
    return {
        "logits": logits.detach(),
        "picked": picked,
        "blocks": blocks,
        "grads": grads,
    }


def _worker(rank, size, recompute, parts, fp32, out):
    torch.set_num_threads(1)
    dist.init_process_group(
        "gloo", init_method=f"file://{out}/store", rank=rank, world_size=size
    )
    try:
        result = _run(ContextShard(rank, size, TOTAL // size), recompute, parts, fp32)
        torch.save(result, f"{out}/{rank}.pt")
    finally:
        dist.destroy_process_group()


@pytest.mark.parametrize(
    "recompute, parts",
    [(False, False), (True, False), (True, True)],
    ids=["plain", "layer", "parts"],
)
@pytest.mark.parametrize("fp32", [False, True], ids=["bf16", "fp32"])
@pytest.mark.parametrize("size", [2, 4])
def test_the_ranks_compute_what_one_does(
    size, fp32, recompute, parts, tmp_path, monkeypatch
):
    monkeypatch.setattr(model_module, "INDEXER_QUERY_CHUNK", QUERY_CHUNK)
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        one = _run(None, recompute, parts, fp32)
    finally:
        torch.set_num_threads(threads)
    mp.spawn(_worker, args=(size, recompute, parts, fp32, str(tmp_path)), nprocs=size)
    ranks = [torch.load(tmp_path / f"{r}.pt") for r in range(size)]

    for what in ("picked", "blocks"):
        assert one[what].keys() == ranks[0][what].keys() and one[what]
        for name, whole in one[what].items():
            assert torch.equal(
                torch.cat([r[what][name] for r in ranks], dim=1), whole
            ), name
    logits = torch.cat([r["logits"] for r in ranks], dim=1)
    # the CPU's fp32 matmul rounds by the number of rows it is given, its bf16 one does not
    assert (logits - one["logits"]).abs().max() <= (1e-5 if fp32 else 0)

    assert set().union(*(r["grads"] for r in ranks)) == set(one["grads"])
    summed = {}
    for name in one["grads"]:
        held = [r["grads"][name] for r in ranks if name in r["grads"]]
        # an expert none of a rank's tokens went to has no gradient there; all else has one
        assert len(held) == size or ".ffn.experts." in name, name
        summed[name] = sum(held)
    if fp32:
        for name, whole in one["grads"].items():
            assert (summed[name] - whole).norm() <= 1e-4 * whole.norm(), name
    else:
        ours, whole = (
            torch.cat([g[n].flatten() for n in one["grads"]])
            for g in (summed, one["grads"])
        )
        assert torch.cosine_similarity(ours, whole, dim=0) >= 0.9999


def test_a_span_shorter_than_the_window_is_refused():
    shard = ContextShard(0, 2, 4)
    with pytest.raises(ValueError, match="shorter than"):
        shard.previous_tail(torch.zeros(1, 4, 8), TINY["window_size"] - 1)


def test_a_long_sequence_is_scored_in_smaller_chunks_to_the_same_choice(monkeypatch):
    """Past `INDEXER_SCORE_ROWS` the chunk of queries shrinks, or one score of a 256k sequence takes
    16 GiB; what each query picks, and all after it, stays."""
    monkeypatch.setattr(model_module, "INDEXER_QUERY_CHUNK", QUERY_CHUNK)
    whole = _run(None, False, False, False)
    limit, scored = 2 * TOTAL, []
    monkeypatch.setattr(model_module, "INDEXER_SCORE_ROWS", limit, raising=False)
    einsum = torch.einsum

    def spy(equation, *operands):
        out = einsum(equation, *operands)
        if equation == "bshd,btd->bsht":
            scored.append(out.size(1) * out.size(3))
        return out

    monkeypatch.setattr(torch, "einsum", spy)
    small = _run(None, False, False, False)
    assert scored and max(scored) <= limit
    for what in ("picked", "blocks", "grads"):
        assert small[what].keys() == whole[what].keys() and whole[what]
        for name, x in whole[what].items():
            assert torch.equal(small[what][name], x), name
    assert torch.equal(small["logits"], whole["logits"])
