"""load_weights_via_ipc copies each bucket to every GPU of the engine at once."""

import contextlib

import pytest
import torch
import torch.multiprocessing.reductions

from atom.rollout import weight_sync

NUM_GPUS = 8


class _Stream:
    def __init__(self, device=None):
        self.device = torch.device(device)
        self.waited = []

    def wait_event(self, event):
        self.waited.append(event)

    def synchronize(self):
        pass


class _Event:
    def __init__(self):
        self.recorded_on = None

    def record(self, stream):
        self.recorded_on = stream


class _Cuda:
    """The torch.cuda calls load_weights_via_ipc makes, tracking the current stream."""

    def __init__(self):
        self.default = {}
        self.current = None

    def current_stream(self, device=None):
        device = torch.device(device)
        return self.default.setdefault(device, _Stream(device))

    @contextlib.contextmanager
    def stream(self, stream):
        previous, self.current = self.current, stream
        try:
            yield
        finally:
            self.current = previous


class _Buffer:
    """A GPU byte buffer: CPU bytes, plus the stream each copy into it was issued on."""

    def __init__(self, cuda, nbytes, device):
        self.cuda = cuda
        self.data = torch.zeros(nbytes, dtype=torch.uint8)
        self.device = torch.device(device)
        self.copy_streams = []

    def __getitem__(self, index):
        return _Slice(self, index)


class _Slice:
    def __init__(self, buffer, index):
        self.buffer = buffer
        self.index = index
        self.device = buffer.device

    def numel(self):
        return self.buffer.data[self.index].numel()

    def copy_(self, src, non_blocking=False):
        if isinstance(src, _Slice):
            src = src.buffer.data[src.index]
        self.buffer.copy_streams.append(self.buffer.cuda.current)
        self.buffer.data[self.index].copy_(src)
        return self


class _Weight:
    """A CUDA weight: CPU values reporting device cuda:0."""

    is_cuda = True
    device = torch.device("cuda:0")

    def __init__(self, values):
        self.values = values
        self.shape = values.shape
        self.dtype = values.dtype
        self.nbytes = values.nbytes

    def contiguous(self):
        return self

    def view(self, *shape):
        return self.values.view(*shape)


class _CoreManager:
    def __init__(self, buffers):
        self.buffers = buffers
        self.buckets = []

    @contextlib.contextmanager
    def weight_sync_session(self):
        yield

    def broadcast_utility_command_sync(self, command, **kwargs):
        # The packing buffer is allocated first, then one buffer per GPU.
        per_gpu = {b.device.index: b for b in self.buffers[-NUM_GPUS:]}
        used = sum(m["nbytes"] for m in kwargs["bucket_meta"].values())
        self.buckets.append(
            {
                "command": command,
                "kwargs": kwargs,
                "bytes": {i: b.data[:used].clone() for i, b in per_gpu.items()},
            }
        )

    def claim_weight_sync_abort(self):
        return True


@pytest.fixture
def cuda(monkeypatch):
    cuda = _Cuda()
    buffers = []

    def empty(nbytes, dtype=None, device=None):
        assert dtype == torch.uint8
        buffer = _Buffer(cuda, nbytes, device)
        buffers.append(buffer)
        return buffer

    monkeypatch.setattr(torch, "empty", empty)
    monkeypatch.setattr(torch.cuda, "Stream", _Stream)
    monkeypatch.setattr(torch.cuda, "Event", _Event)
    monkeypatch.setattr(torch.cuda, "current_stream", cuda.current_stream)
    monkeypatch.setattr(torch.cuda, "stream", cuda.stream)
    monkeypatch.setattr(torch.cuda, "synchronize", lambda device=None: None)
    monkeypatch.setattr(torch.cuda, "ipc_collect", lambda: None)
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: None)
    monkeypatch.setattr(
        torch.multiprocessing.reductions,
        "reduce_tensor",
        lambda buffer: ("handle", buffer.device.index),
    )
    cuda.buffers = buffers
    return cuda


def _weights():
    # 384 KiB each: two fit a 1 MiB bucket, the third starts a second one.
    return [
        (f"w{i}", _Weight(torch.arange(98304, dtype=torch.float32) + 1000 * i))
        for i in range(3)
    ]


def test_every_gpu_gets_the_packed_bucket(cuda):
    weights = _weights()
    core_mgr = _CoreManager(cuda.buffers)

    weight_sync.load_weights_via_ipc(
        core_mgr, iter(weights), bucket_size_mb=1, num_gpus=NUM_GPUS
    )

    assert [b["kwargs"]["is_last"] for b in core_mgr.buckets] == [False, True]
    expected = [
        torch.cat([w.values.view(torch.uint8) for _, w in weights[:2]]),
        weights[2][1].values.view(torch.uint8),
    ]
    for bucket, want in zip(core_mgr.buckets, expected):
        assert bucket["command"] == "update_weights_ipc"
        assert set(bucket["kwargs"]["ipc_handles"]) == set(range(NUM_GPUS))
        assert sorted(bucket["bytes"]) == list(range(NUM_GPUS))
        for got in bucket["bytes"].values():
            assert torch.equal(got, want)


def test_the_copies_to_the_gpus_run_on_their_own_streams(cuda):
    """One stream for all of them would run the peer copies one after another."""
    core_mgr = _CoreManager(cuda.buffers)

    weight_sync.load_weights_via_ipc(
        core_mgr, iter(_weights()), bucket_size_mb=1, num_gpus=NUM_GPUS
    )

    source = torch.device("cuda:0")
    packing = cuda.current_stream(source)
    gpu_buffers = cuda.buffers[-NUM_GPUS:]
    assert [b.device.index for b in gpu_buffers] == list(range(NUM_GPUS))
    streams = [b.copy_streams for b in gpu_buffers]
    assert all(len(s) == 2 for s in streams), "one copy per bucket per GPU"
    for bucket in range(2):
        per_gpu = [s[bucket] for s in streams]
        assert all(s is not None for s in per_gpu)
        assert len({id(s) for s in per_gpu}) == NUM_GPUS
        for stream in per_gpu:
            assert stream.device == source
            assert stream.waited[bucket].recorded_on is packing
