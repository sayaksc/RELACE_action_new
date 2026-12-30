"""Regression tests for W&B shutdown at the end of training."""

import sys
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from verl.utils.tracking import Tracking, finish_wandb_on_exit


@pytest.fixture
def wandb(monkeypatch):
    backend = SimpleNamespace(run=None, finish=Mock(), log=Mock())

    def init(**kwargs):
        backend.run = object()
        return backend.run

    backend.init = init
    monkeypatch.setenv("WANDB_API_KEY", "unused")
    monkeypatch.setitem(sys.modules, "wandb", backend)
    return backend


def test_final_step_is_flushed_before_return(wandb):
    def fit():
        logger = Tracking("project", "experiment", "wandb")
        logger.log({"score": 1}, step=200)

    with finish_wandb_on_exit():
        fit()
        wandb.log.assert_called_once_with(data={"score": 1}, step=200)
        wandb.finish.assert_not_called()

    wandb.finish.assert_called_once_with(exit_code=0)


@pytest.mark.parametrize("error", [RuntimeError("training failed"), KeyboardInterrupt()])
def test_failed_training_is_reported_and_reraised(wandb, error):
    with pytest.raises(type(error)) as caught, finish_wandb_on_exit():
        Tracking("project", "experiment", "wandb")
        raise error

    assert caught.value is error
    wandb.finish.assert_called_once_with(exit_code=1)


def test_cleanup_error_does_not_mask_training_error(wandb):
    wandb.finish.side_effect = OSError("sync failed")
    with pytest.raises(RuntimeError, match="training failed"), finish_wandb_on_exit():
        wandb.init()
        raise RuntimeError("training failed")

    wandb.finish.assert_called_once_with(exit_code=1)


def test_cleanup_error_after_success_is_visible(wandb):
    wandb.finish.side_effect = OSError("sync failed")
    with pytest.raises(OSError, match="sync failed"), finish_wandb_on_exit():
        wandb.init()


def test_no_run_or_caller_owned_run_is_left_alone(wandb):
    with finish_wandb_on_exit():
        pass
    wandb.init()
    with finish_wandb_on_exit():
        pass
    wandb.finish.assert_not_called()


def test_console_only_does_not_require_wandb(monkeypatch):
    monkeypatch.setitem(sys.modules, "wandb", None)
    with finish_wandb_on_exit():
        Tracking("project", "experiment", "console")
