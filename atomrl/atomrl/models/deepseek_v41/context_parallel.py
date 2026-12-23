# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""Context parallelism for the V4.1 backbone: one sequence over the ranks of a group, each holding
a contiguous span of equal length.

Most of V4.1 is computed a token at a time. What a rank needs from the others is all in the
attention: the KV of the window that reaches back into the previous rank's span, and the compressed
KV and index keys, which a query may take from anywhere before it. Contiguous spans keep the work
even, because the indexer scores every query against the whole sequence's keys and masks the
later ones.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch
import torch.distributed as dist
from torch import Tensor


class _GatherSpans(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: Tensor, size: int, group: Any) -> Tensor:
        ctx.size, ctx.group = size, group
        return _all_gather(x, size, group)

    @staticmethod
    def backward(ctx, grad: Tensor):
        parts = grad.float().unflatten(1, (ctx.size, -1)).movedim(1, 0).contiguous()
        out = torch.empty_like(parts[0])
        dist.reduce_scatter_tensor(out, parts.flatten(0, 1), group=ctx.group)
        return out.to(grad.dtype), None, None


def _all_gather(x: Tensor, size: int, group: Any) -> Tensor:
    spans = x.new_empty(size, *x.shape)
    dist.all_gather_into_tensor(spans.flatten(0, 1), x.contiguous(), group=group)
    return spans.movedim(0, 1).flatten(1, 2)


@dataclass(frozen=True)
class ContextShard:
    """The span [start, start + length) of a sequence of `total` tokens that this rank holds."""

    rank: int
    size: int
    length: int
    group: Any = None

    @property
    def start(self) -> int:
        return self.rank * self.length

    @property
    def total(self) -> int:
        return self.size * self.length

    def gather(self, x: Tensor) -> Tensor:
        """Every rank's `x` [b, n, ...] as one [b, size * n, ...] in sequence order. A row's gradient is
        the sum of what every rank's loss gives it, taken in fp32: Megatron's DDP averages over
        DP x CP, and the log-probs' gather supplies the factor of CP that cancels it."""
        if torch.is_grad_enabled() and x.requires_grad:
            return _GatherSpans.apply(x, self.size, self.group)
        return _all_gather(x, self.size, self.group)

    def previous_tail(self, x: Tensor, rows: int) -> Tensor:
        """The last `rows` rows of the previous rank's `x`. The first rank, which has none before
        it, gets rows of its own to fill the place: the result has to stay on every rank's graph,
        since the gather's backward is a collective."""
        if x.size(1) < rows:
            raise ValueError(
                f"a span of {x.size(1)} tokens is shorter than the {rows} the next rank's window reads"
            )
        tails = self.gather(x[:, x.size(1) - rows :])
        return tails.narrow(1, max(self.rank - 1, 0) * rows, rows)
