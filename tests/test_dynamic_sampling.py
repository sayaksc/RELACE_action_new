import numpy as np
import pytest
import torch

from agent_system.dynamic_sampling import RolloutBatch, collect_dynamic_rollouts


def rollout(start, rewards):
    """Make pairs of trajectories with identifiable per-episode metadata."""
    ids = np.arange(start, start + len(rewards))
    lengths = ids % 3 + 1
    return RolloutBatch(
        trajectories=[
            [dict(uid=i // 2, traj_uid=i, probe_menu=str(i), t=t + 1) for t in range(length)]
            for i, length in zip(ids, lengths, strict=True)
        ],
        rewards=np.array(rewards),
        lengths=lengths,
        success={"success_rate": np.array(rewards) == 1, "task_subset_success_rate": np.array([0])},
        traj_uid=ids,
        tool_callings=ids + 10,
        final_obs=np.array([f"final-{i}" for i in ids]),
    )


def test_filters_whole_groups_and_keeps_surplus_from_the_last_rollout():
    # A custom environment may have nonbinary returns with the same success flag.
    batches = iter([
        rollout(0, [0, 0, .25, .75, 1, 1]),
        rollout(6, [1, 0, 0, 1, 1, 0]),
    ])
    result, metrics = collect_dynamic_rollouts(batches.__next__, num_groups=3, group_size=2, max_batches=10)
    assert metrics == {
        "sampling/num_gen_batches": 2,
        "sampling/generated_groups": 6,
        "sampling/retained_groups": 4,
        "sampling/mixed_reward_groups": 4,
        "sampling/fallback_groups": 0,
    }
    assert result.traj_uid.tolist() == [2, 3, 6, 7, 8, 9, 10, 11]
    assert result.rewards.tolist() == [.25, .75, 1, 0, 0, 1, 1, 0]
    assert result.success.keys() == {"success_rate"}
    assert result.success["success_rate"].tolist() == [0, 0, 1, 0, 0, 1, 1, 0]
    for i, trajectory in enumerate(result.trajectories):
        uid = result.traj_uid[i]
        assert len(trajectory) == result.lengths[i] == uid % 3 + 1
        assert all(row["probe_menu"] == str(uid) and row["traj_uid"] == uid for row in trajectory)
        assert result.tool_callings[i] == uid + 10
        assert result.final_obs[i] == f"final-{uid}"


def test_final_allowed_attempt_keeps_entire_batch_including_uniform_groups():
    batches = iter([
        rollout(0, [0, 1, 0, 0, 0, 0]),
        rollout(6, [1, 1, 0, 0, 0, 1]),
    ])
    result, metrics = collect_dynamic_rollouts(batches.__next__, num_groups=3, group_size=2, max_batches=2)
    assert result.traj_uid.tolist() == [0, 1, 6, 7, 8, 9, 10, 11]
    assert metrics["sampling/retained_groups"] == 4
    assert metrics["sampling/mixed_reward_groups"] == 2
    assert metrics["sampling/fallback_groups"] == 2


def test_retries_release_tensor_storage_for_discarded_groups():
    first = rollout(0, [0, 1, 0, 0])
    tokens = torch.arange(16).reshape(4, 4)
    for i, trajectory in enumerate(first.trajectories):
        trajectory[0]["input_ids"] = tokens[i]
    batches = iter([first, rollout(4, [1, 0, 1, 1])])
    result, _ = collect_dynamic_rollouts(batches.__next__, num_groups=2, group_size=2, max_batches=2)
    tokens.zero_()
    assert result.trajectories[1][0]["input_ids"].tolist() == [4, 5, 6, 7]


@pytest.mark.parametrize("limit", [1, 3])
def test_all_equal_rewards_stop_at_retry_limit(limit):
    batches = iter(rollout(4 * i, [0, 0, 1, 1]) for i in range(limit))
    result, metrics = collect_dynamic_rollouts(batches.__next__, num_groups=2, group_size=2, max_batches=limit)
    assert result.traj_uid.tolist() == list(range(4 * (limit - 1), 4 * limit))
    assert metrics["sampling/num_gen_batches"] == limit
    assert metrics["sampling/fallback_groups"] == 2


def test_rejects_invalid_configuration_before_generation_and_misaligned_groups():
    def unexpected():
        pytest.fail("should fail before generation")

    with pytest.raises(ValueError, match="max_num_gen_batches"):
        collect_dynamic_rollouts(unexpected, num_groups=2, group_size=2, max_batches=0)
    with pytest.raises(ValueError, match="env.rollout.n"):
        collect_dynamic_rollouts(unexpected, num_groups=2, group_size=1, max_batches=2)
    with pytest.raises(ValueError, match="uid"):
        collect_dynamic_rollouts(lambda: rollout(0, [0, 1, 0, 1]), num_groups=1, group_size=4, max_batches=1)


def test_collector_retries_only_in_training_and_preserves_relace_inputs():
    pytest.importorskip("ray")
    pytest.importorskip("tensordict")
    from omegaconf import OmegaConf
    from agent_system.multi_turn_rollout import TrajectoryCollector
    from verl import DataProto

    class Tokenizer:
        pad_token_id = 0

        def apply_chat_template(self, chat, **kwargs):
            return chat[0]["content"]

        def encode(self, prompt, **kwargs):
            return [1]

        def __call__(self, prompt, **kwargs):
            return {"input_ids": torch.tensor([[1]]), "attention_mask": torch.tensor([[1]])}

        def batch_decode(self, responses, **kwargs):
            return ["go"] * len(responses)

    class Actor:
        world_size = 1

        def generate_sequences(self, inputs):
            responses = torch.ones(len(inputs), 1, dtype=torch.long)
            return DataProto.from_dict(tensors={
                "input_ids": torch.cat([inputs.batch["input_ids"], responses], dim=1),
                "responses": responses,
            })

    class Envs:
        resets = 0

        def reset(self, kwargs):
            self.resets += 1
            self.labels = [f"{self.resets}-{i}" for i in range(len(kwargs))]
            return {"text": self.labels, "task": self.labels, "probe_history": self.labels}, []

        def step(self, actions):
            n = len(actions)
            rewards = [0, 0, 10, 0] if self.resets == 1 else [0, 10, 10, 10]
            infos = [dict(is_action_valid=True, probe_menu={"executed": label}) for label in self.labels]
            return {"text": self.labels}, np.array(rewards[:n]), np.ones(n, dtype=bool), infos

        def success_evaluator(self, episode_rewards, **kwargs):
            # WebShop reports varying partial scores even for two zero-reward losses.
            scores = np.where(episode_rewards > 0, 1., np.arange(len(episode_rewards)) / 10)
            return {"success_rate": episode_rewards / 10, "webshop_task_score (not success_rate)": scores}

    config = OmegaConf.create({
        "algorithm": {"adv_estimator": "relace", "filter_groups": {"enable": True, "max_num_gen_batches": 3}},
        "data": {"train_batch_size": 2, "max_prompt_length": 4, "truncation": "error"},
        "env": {"max_steps": 1, "rollout": {"n": 2}},
    })
    collector = TrajectoryCollector(config, Tokenizer())
    prompts = DataProto.from_dict(
        tensors={"input_ids": torch.ones(2, 1, dtype=torch.long)},
        non_tensors={"env_kwargs": [0, 1], "raw_prompt": ["", ""], "data_source": ["env", "env"]},
    )
    envs = Envs()
    result = collector.multi_turn_loop(prompts, Actor(), envs)
    assert envs.resets == result.meta_info["sampling_metrics"]["sampling/num_gen_batches"] == 2
    data = result.non_tensor_batch
    labels = ["1-2", "1-3", "2-0", "2-1"]
    for key in ("final_obs", "probe_task", "probe_history", "prompt_text"):
        assert data[key].tolist() == labels
    assert [menu["executed"] for menu in data["probe_menu"]] == labels
    assert data["episode_rewards"].tolist() == [10, 0, 0, 10]
    assert data["episode_success"].tolist() == [1, 0, 0, 1]
    assert data["webshop_task_score (not success_rate)"][0] == pytest.approx(.575)
    assert len(set(data["traj_uid"])) == 4
    assert data["uid"][0] == data["uid"][1] != data["uid"][2] == data["uid"][3]

    for is_train in (False, True):
        config.algorithm.filter_groups.enable = not is_train
        envs = Envs()
        result = collector.multi_turn_loop(prompts, Actor(), envs, is_train=is_train)
        assert envs.resets == 1
        assert len(result) == (4 if is_train else 2)
        assert "sampling_metrics" not in result.meta_info
