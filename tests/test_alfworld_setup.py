import hashlib
import os
import shlex
import subprocess
import sys
from pathlib import Path
from zipfile import ZipFile

import pytest

from scripts import setup_alfworld as setup


LAUNCHER = Path(__file__).resolve().parents[1] / "examples/relace_trainer/run_alfworld.sh"


def test_install_only_missing_packages(monkeypatch):
    installed = {"alfworld", "textworld", "fast_downward"}
    calls = []
    monkeypatch.setattr(setup, "find_spec", lambda name: True if name in installed else None)
    monkeypatch.setattr(setup.subprocess, "run", lambda cmd, check: calls.append(cmd))

    setup.ensure_packages()
    installed.add("gymnasium")
    setup.ensure_packages()
    assert calls == [[sys.executable, "-m", "pip", "install", "gymnasium==0.29.1"]]


def test_setup_preserves_cache_and_skips_downloads(monkeypatch, tmp_path):
    # Existing trajectories, one custom game and missing validation games.
    for split in setup.SPLITS:
        trial = tmp_path / "json_2.1.1" / split / "task/trial"
        trial.mkdir(parents=True)
        (trial / "traj_data.json").write_text("{}")
    existing = tmp_path / "json_2.1.1/train/task/trial/game.tw-pddl"
    existing.write_text("custom")

    archive = tmp_path / "fixture.zip"
    with ZipFile(archive, "w") as games:
        for split in setup.SPLITS:
            games.writestr(f"json_2.1.1/{split}/task/trial/game.tw-pddl", "game")
    digest = hashlib.sha256(archive.read_bytes()).hexdigest()
    monkeypatch.setitem(setup.ARCHIVES, "game.tw-pddl", ("fixture.zip", digest))
    downloads = []

    def download(url, path):
        downloads.append(url)
        path.write_bytes(archive.read_bytes())

    monkeypatch.setattr(setup, "urlretrieve", download)
    setup.ensure_data(tmp_path)
    setup.ensure_data(tmp_path)
    assert len(downloads) == 1 and downloads[0].endswith("/fixture.zip")
    assert existing.read_text() == "custom"


def test_alfworld_dry_run_uses_assigned_gpus_without_setup(tmp_path):
    env = dict(os.environ, PYTHON_BIN="/no/python", DRY_RUN="1", CUDA_VISIBLE_DEVICES="5",
               ALFWORLD_DATA=str(tmp_path / "games"), OUTPUT_DIR=str(tmp_path / "output"))
    env.pop("NUM_GPUS", None)
    cmd = subprocess.check_output(["bash", str(LAUNCHER), "vllm", "trainer.total_training_steps=1"],
                                  env=env, text=True)
    args = shlex.split(cmd)
    assert args[0] == "/no/python"
    assert "trainer.n_gpus_per_node=1" in args
    assert "env.env_name=alfworld/AlfredTWEnv" in args
    assert args[-1] == "trainer.total_training_steps=1"
    assert not list(tmp_path.iterdir())


def test_short_rollouts_can_pad_to_two_gpu_log_prob_batch():
    pytest.importorskip("tensordict")
    import torch
    from omegaconf import OmegaConf
    from agent_system.multi_turn_rollout import adjust_batch
    from verl import DataProto

    config = OmegaConf.create({
        "trainer": {"n_gpus_per_node": 2, "nnodes": 1},
        "algorithm": {"use_kl_in_reward": False},
        "actor_rollout_ref": {
            "actor": {"ppo_micro_batch_size_per_gpu": 2, "use_kl_loss": True},
            "rollout": {"log_prob_micro_batch_size_per_gpu": 16},
            "ref": {"log_prob_micro_batch_size_per_gpu": 16},
        },
    })
    batch = DataProto.from_dict(
        tensors={"input_ids": torch.arange(8).view(8, 1)},
        non_tensors={"uid": list(range(8))},
    )
    padded = adjust_batch(config, batch)
    assert padded.batch["input_ids"].flatten().tolist() == list(range(8)) * 4
    assert padded.non_tensor_batch["uid"].tolist() == list(range(8)) * 4
