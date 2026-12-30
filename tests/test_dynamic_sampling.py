import weakref
from types import SimpleNamespace

import numpy as np
import pytest
import torch

pytest.importorskip("tensordict")
pytest.importorskip("ray")

from agent_system.multi_turn_rollout import TrajectoryCollector
from agent_system.multi_turn_rollout.utils import to_list_of_dict
from verl import DataProto


def test_dynamic_sampling_releases_storage_and_preserves_final_batch(monkeypatch):
    config = SimpleNamespace(
        data=SimpleNamespace(train_batch_size=2),
        env=SimpleNamespace(rollout=SimpleNamespace(n=2)),
        algorithm=SimpleNamespace(filter_groups=SimpleNamespace(max_num_gen_batches=2)),
    )
    collector = TrajectoryCollector(config, tokenizer=None)
    parents = []

    def rollout(**kwargs):
        attempt = len(parents)
        if attempt:
            # The two retained rows should no longer pin either full turn.
            assert all(ref() is None for ref in parents[0])
        parents.append([])
        ids = np.arange(4) + 4 * attempt
        rows = [[] for _ in ids]
        for turn in range(2):
            inputs = torch.tensor(ids[:, None] + 10 * turn)
            parents[-1].append(weakref.ref(inputs))
            batch = DataProto.from_single_dict({
                "input_ids": inputs,
                "responses": inputs + 100,
                "uid": ids // 2,
                "traj_uid": ids,
                "active_masks": np.array([turn == 0, True, True, True]),
                "next_obs": np.full(4, "state", dtype=object),
            })
            for trajectory, row in zip(rows, to_list_of_dict(batch), strict=True):
                trajectory.append(row)
        rewards = np.array([1, 0, 0, 0]) if not attempt else np.zeros(4)
        return rows, rewards, np.array([1, 2, 2, 2]), {"success_rate": rewards}, ids, np.zeros(4), ids + 20

    monkeypatch.setattr(collector, "vanilla_multi_turn_loop", rollout)
    result = collector.dynamic_multi_turn_loop(None, None, None)
    rows = result[0]
    # The uniform final attempt is kept in full, even past the target of four.
    np.testing.assert_array_equal(result[4], [0, 1, 4, 5, 6, 7])
    assert parents[1][0]() is not None  # All four rows are active, no copy needed.
    assert parents[1][1]() is None
    assert "input_ids" not in rows[0][1] and "responses" not in rows[2][1]
    first = rows[0][0]["input_ids"]
    assert first.untyped_storage().nbytes() == first.nbytes

    gathered = collector.gather_rollout_data(*result)
    expected = torch.tensor([0, 1, 11, 4, 5, 15, 6, 16, 7, 17])
    torch.testing.assert_close(gathered.batch["input_ids"].flatten(), expected)
    torch.testing.assert_close(gathered.batch["responses"].flatten(), expected + 100)
    assert gathered.non_tensor_batch["next_obs"].tolist() == ["success"] + ["state"] * 9
    assert gathered.non_tensor_batch["final_obs"].tolist() == [20, 21, 21, 24, 25, 25, 26, 26, 27, 27]
