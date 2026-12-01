# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""TE's Triton RMSNorm autotunes once per hidden size under dynamic micro batches."""

from __future__ import annotations

import sys
from types import ModuleType, SimpleNamespace

import pytest
from atomrl.engine.training import megatron_native_engine as eng

_TUNERS = (
    "_rmsnorm_fwd_triton",
    "_rmsnorm_bwd_triton",
    "_rmsnorm_bwd_dg_reduce_triton",
)


@pytest.fixture
def te_rmsnorm(monkeypatch):
    mod = ModuleType("transformer_engine.pytorch.triton_kernels.rmsnorm")
    for name in _TUNERS:
        setattr(mod, name, SimpleNamespace(keys=["n_rows", "n_cols"]))
    pkg = ModuleType("transformer_engine.pytorch.triton_kernels")
    pkg.rmsnorm = mod
    monkeypatch.setitem(sys.modules, "transformer_engine.pytorch.triton_kernels", pkg)
    monkeypatch.setitem(
        sys.modules, "transformer_engine.pytorch.triton_kernels.rmsnorm", mod
    )
    return mod


def test_triton_rmsnorm_is_tuned_per_width(te_rmsnorm, monkeypatch):
    # Keyed on n_rows, every new micro-batch token count re-ran the config sweep:
    # the Qwen3-32B reference forward went from 31 to 58 s.
    monkeypatch.setenv("NVTE_USE_RMSNORM_TRITON", "1")
    eng._tune_triton_rmsnorm_per_width()
    assert [getattr(te_rmsnorm, n).keys for n in _TUNERS] == [["n_cols"]] * 3


def test_te_general_kernel_leaves_the_tuners_alone(te_rmsnorm, monkeypatch):
    monkeypatch.delenv("NVTE_USE_RMSNORM_TRITON", raising=False)
    eng._tune_triton_rmsnorm_per_width()
    assert [getattr(te_rmsnorm, n).keys for n in _TUNERS] == [["n_rows", "n_cols"]] * 3
