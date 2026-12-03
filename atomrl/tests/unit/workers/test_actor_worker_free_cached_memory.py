# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""The actor's cache release waits until the driver has the memory free."""

from __future__ import annotations

import time
from types import SimpleNamespace

import torch
from atomrl.workers import actor_worker
from atomrl.workers.actor_worker import AtomActorWorker

GB = 1 << 30


def _fake_clock(monkeypatch, sleep, monotonic=time.monotonic):
    # The worker module's own `time`: patching time.sleep itself would also count
    # the sleeps of any thread another test left running.
    monkeypatch.setattr(
        actor_worker,
        "time",
        SimpleNamespace(
            sleep=sleep, monotonic=monotonic, perf_counter=time.perf_counter
        ),
    )


def _fake_cuda(monkeypatch, free_seq, reserved_seq):
    free, reserved, last = iter(free_seq), iter(reserved_seq), {}

    def mem_get_info():
        last["free"] = next(free, last.get("free"))
        return last["free"], 300 * GB

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "memory_reserved", lambda: next(reserved))
    monkeypatch.setattr(torch.cuda, "mem_get_info", mem_get_info)
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: None)


def _no_sysfs(monkeypatch):
    monkeypatch.setattr(
        AtomActorWorker, "_device_vram_used", staticmethod(lambda: None)
    )


def test_release_waits_until_the_driver_has_the_memory_back(monkeypatch):
    # 20 GB free, 170 GB released, and the driver -- clearing what was freed --
    # hands it back over three polls. ATOM woke inside that window before.
    _fake_cuda(
        monkeypatch, [20 * GB, 60 * GB, 120 * GB, 190 * GB], [270 * GB, 100 * GB]
    )
    _no_sysfs(monkeypatch)
    sleeps = []
    _fake_clock(monkeypatch, sleeps.append)

    stats = object.__new__(AtomActorWorker).free_cached_memory()

    assert stats["reserved_before_bytes"] == 270 * GB
    assert stats["reserved_after_bytes"] == 100 * GB
    assert len(sleeps) == 2


def test_release_stops_waiting_after_the_timeout(monkeypatch):
    _fake_cuda(monkeypatch, [20 * GB, 30 * GB], [270 * GB, 100 * GB])
    _no_sysfs(monkeypatch)
    clock = iter(range(0, 1000, 10))
    _fake_clock(monkeypatch, lambda s: None, lambda: next(clock))

    stats = object.__new__(AtomActorWorker).free_cached_memory()

    assert stats["free_wait_s"] >= 30


def test_release_waits_for_the_devices_used_count_when_sysfs_has_it(monkeypatch):
    # mem_get_info reports the released memory free at once (it waited 0.0 s on
    # Qwen3-32B); the device's used count is what stays high while the driver
    # clears it.
    _fake_cuda(monkeypatch, [20 * GB], [270 * GB, 100 * GB])
    used = iter([280 * GB, 270 * GB, 200 * GB, 110 * GB])
    monkeypatch.setattr(
        AtomActorWorker, "_device_vram_used", staticmethod(lambda: next(used))
    )
    sleeps = []
    _fake_clock(monkeypatch, sleeps.append)

    object.__new__(AtomActorWorker).free_cached_memory()

    assert len(sleeps) == 2
