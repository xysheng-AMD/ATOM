# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

import sys
from types import SimpleNamespace
from unittest.mock import Mock, call

import pytest

try:
    import resource  # noqa: F401
except ModuleNotFoundError:
    sys.modules["resource"] = SimpleNamespace(
        RUSAGE_SELF=0,
        getrusage=lambda _: SimpleNamespace(ru_maxrss=0),
    )

from atomrl.trainer.callbacks import CheckpointCallback, WandbCallback


def test_wandb_callback_uses_global_step_as_x_axis(monkeypatch) -> None:
    wandb = SimpleNamespace(
        init=Mock(),
        config=SimpleNamespace(update=Mock()),
        define_metric=Mock(),
    )
    monkeypatch.setitem(sys.modules, "wandb", wandb)
    callback = WandbCallback(project="test")
    trainer = SimpleNamespace(
        config=SimpleNamespace(
            algorithm=SimpleNamespace(name="grpo"),
            num_training_steps=200,
        ),
    )

    callback.on_train_begin(trainer)

    assert wandb.define_metric.call_args_list == [
        call("train/global_step"),
        call("*", step_metric="train/global_step"),
    ]


def test_wandb_callback_commits_each_explicit_step() -> None:
    callback = WandbCallback(project="test")
    callback._wandb = Mock()
    callback._enabled = True
    trainer = SimpleNamespace(_rank=0, _last_val_generations=None)

    callback.on_step_end(trainer, step=0, metrics={"loss": 0.25})

    callback._wandb.log.assert_called_once_with(
        {
            "loss": 0.25,
            "train/loss": 0.25,
            "actor/loss": 0.25,
            "actor/pg_loss": 0.25,
            "core/loss": 0.25,
            "train/global_step": 1,
        },
        step=1,
        commit=True,
    )


def _ray_trainer(calls, parked=False):
    def execute_all_sync(name, *args, **kwargs):
        calls.append((name, args, kwargs))
        return [True]

    return SimpleNamespace(
        _use_ray_controller=True,
        _actor_wg=SimpleNamespace(execute_all_sync=execute_all_sync),
        _actor_params_parked=parked,
        config=SimpleNamespace(algorithm=SimpleNamespace(name="grpo")),
    )


def test_a_model_only_checkpoint_is_saved_before_the_parameters_park_and_once(
    tmp_path,
) -> None:
    calls = []
    trainer = _ray_trainer(calls)
    cb = CheckpointCallback(str(tmp_path), save_interval=2, save_optimizer=False)

    cb.on_params_parking(trainer, 0)  # global step 1 is not due
    assert calls == []
    cb.on_params_parking(trainer, 1)
    trainer._actor_params_parked = True
    cb.on_step_end(trainer, 1, {})

    saves = [c for c in calls if c[0] == "save_checkpoint"]
    assert saves == [
        (
            "save_checkpoint",
            (str(tmp_path / "global_step_2" / "actor"),),
            {"global_step": 2, "model_only": True},
        ),
    ]
    assert (tmp_path / "latest_checkpointed_iteration.txt").read_text() == "2"


def test_a_due_step_whose_parameters_parked_unsaved_is_refused(tmp_path) -> None:
    calls = []
    cb = CheckpointCallback(str(tmp_path), save_interval=1)

    with pytest.raises(RuntimeError, match="parked"):
        cb.on_step_end(_ray_trainer(calls, parked=True), 0, {})
    assert not [c for c in calls if c[0] == "save_checkpoint"]
