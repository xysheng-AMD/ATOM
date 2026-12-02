# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""The actor's cache release waits until the driver has the memory free."""

from __future__ import annotations

import torch
from atomrl.workers.actor_worker import AtomActorWorker

GB = 1 << 30


def _fake_cuda(monkeypatch, free_seq, reserved_seq):
    free, reserved, last = iter(free_seq), iter(reserved_seq), {}

    def mem_get_info():
        last["free"] = next(free, last.get("free"))
        return last["free"], 300 * GB

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "memory_reserved", lambda: next(reserved))
    monkeypatch.setattr(torch.cuda, "mem_get_info", mem_get_info)
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: None)


def test_release_waits_until_the_driver_has_the_memory_back(monkeypatch):
    # 20 GB free, 170 GB released, and the driver -- clearing what was freed --
    # hands it back over three polls. ATOM woke inside that window before.
    _fake_cuda(
        monkeypatch, [20 * GB, 60 * GB, 120 * GB, 190 * GB], [270 * GB, 100 * GB]
    )
    sleeps = []
    monkeypatch.setattr("atomrl.workers.actor_worker.time.sleep", sleeps.append)

    stats = object.__new__(AtomActorWorker).free_cached_memory()

    assert stats["reserved_before_bytes"] == 270 * GB
    assert stats["reserved_after_bytes"] == 100 * GB
    assert len(sleeps) == 2


def test_release_stops_waiting_after_the_timeout(monkeypatch):
    _fake_cuda(monkeypatch, [20 * GB, 30 * GB], [270 * GB, 100 * GB])
    clock = iter(range(0, 1000, 10))
    monkeypatch.setattr(
        "atomrl.workers.actor_worker.time.monotonic", lambda: next(clock)
    )
    monkeypatch.setattr("atomrl.workers.actor_worker.time.sleep", lambda s: None)

    stats = object.__new__(AtomActorWorker).free_cached_memory()

    assert stats["free_wait_s"] >= 30
