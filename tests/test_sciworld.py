"""ScienceWorld environment, reward, success and rollout tests.

The simulator is scripted except in the last tests, which need `pip install scienceworld` and Java.
"""
from collections import Counter
import json
import os
import shutil
import sys
import types

import numpy as np
import pytest
import torch
from omegaconf import OmegaConf

pytest.importorskip("ray")

from agent_system.environments import env_manager
from agent_system.environments.env_package.sciworld import (
    SciWorldEnvironmentManager, envs as sciworld_envs, load_variations, sciworld_projection)
from agent_system.environments.env_package.sciworld.evaluation import SciWorldEvaluation
from agent_system.multi_turn_rollout import TrajectoryCollector
from verl import DataProto

GOOD = "<think>t</think><action>{}</action>"


class FakeScienceWorld:
    """Scores follow `script`, one entry per step; an entry is a score or (score, done)."""
    script = [0]
    instances = []

    def __init__(self, task_name, server_path=None, envStepLimit=100):
        self.closed, self.commands = False, []
        FakeScienceWorld.instances.append(self)

    def get_task_names(self):
        return [f"task-{i}" for i in range(30)]

    def load(self, task, variation, simplifications):
        self.loaded = (task, variation, simplifications)

    def get_task_description(self):
        return f"Your task is to do {self.loaded[0]}  number\n{self.loaded[1]}."

    def get_possible_actions(self):
        return ["open OBJ", "look around"]

    def get_possible_objects(self):
        return ["door"]

    def _info(self, score, reward=0):
        n = len(self.commands)
        return dict(score=score, reward=reward, look=f"room {n}", inv="bag", valid=[f"go {n}", "look around", "Mix  Cup"])

    def reset(self):
        self.commands = []
        return "room 0", self._info(0)

    def step(self, command):
        entry = self.script[min(len(self.commands), len(self.script) - 1)]
        score, done = entry if isinstance(entry, tuple) else (entry, False)
        self.commands.append(command)
        return f"did {command}", 7, done, self._info(score, reward=7)

    def close(self):
        self.closed = True


class FakeRay:
    """Runs actors in this process."""
    killed = []

    @staticmethod
    def is_initialized():
        return True

    @staticmethod
    def remote(**resources):
        def wrap(cls):
            def create(*args):
                actor = cls(*args)
                return types.SimpleNamespace(actor=actor, **{
                    name: types.SimpleNamespace(remote=getattr(actor, name)) for name in ("reset", "step", "close")})
            return types.SimpleNamespace(remote=create)
        return wrap

    get = staticmethod(lambda results: results)
    kill = staticmethod(lambda worker: FakeRay.killed.append(worker))


@pytest.fixture
def fake(monkeypatch):
    FakeScienceWorld.script, FakeScienceWorld.instances, FakeRay.killed = [0], [], []
    monkeypatch.setitem(sys.modules, "scienceworld", types.SimpleNamespace(ScienceWorldEnv=FakeScienceWorld))
    monkeypatch.setattr(sciworld_envs, "ray", FakeRay)
    return FakeScienceWorld


def config(max_steps=3, groups=2, n=2, estimator="gigpo", split="L0", val=3):
    return OmegaConf.create({
        "algorithm": {"adv_estimator": estimator, "filter_groups": {"enable": False}},
        "data": {"train_batch_size": groups, "val_batch_size": val, "max_prompt_length": 8, "truncation": "error"},
        "env": {"env_name": "sciworld", "seed": 0, "max_steps": max_steps, "history_length": 2,
                "rollout": {"n": n}, "resources_per_worker": {"num_cpus": 0.1},
                "sciworld": {"split": split, "simplifications_preset": "easy"}},
    })


def run_worker(script, max_steps=4, reward_mode="beacon"):
    FakeScienceWorld.script = script
    worker = sciworld_envs.SciWorldWorker({"max_steps": max_steps, "simplifications_preset": "easy",
                                          "reward_mode": reward_mode})
    worker.reset(3, 5)
    return worker, [worker.step("x") for _ in range(max_steps + 2)]


# ---------------------------------------------------------------- environment

def test_reset_and_step_observations(fake):
    train, _ = env_manager.make_envs(config())
    obs, infos = train.reset(None)
    task, variation, simplifications = fake.instances[0].loaded
    assert simplifications == "easy"
    assert obs["task"][0] == f"do {task} number {variation}"  # one line, without the prefix or final period
    prompt = obs["text"][0]
    assert f"Your task is to: do {task} number {variation}.\n" in prompt
    assert "Your current observation is: room 0\nbag." in prompt and "open OBJ" in prompt
    assert obs["anchor"][0] == obs["final_state"][0] == "room 0\nbag"

    obs, rewards, dones, infos = train.step([GOOD.format(" Open   DOOR ")] * 4)
    assert fake.instances[0].commands == ["open door"]
    assert infos[0]["executed_action"] == "open door" and infos[0]["is_action_valid"] == 1
    assert obs["anchor"][0] == "room 1\nbag"  # state only: no response, history, step or identifiers
    assert obs["final_state"][0] == "did open door\nroom 1\nbag"
    assert "you have already taken 1 step(s)" in obs["text"][0] and "[Observation 1: 'room 0'" in obs["text"][0]
    # The full command list and the score are never shown to the policy.
    for text in obs["text"]:
        assert "mix cup" not in text.lower() and "score" not in text.lower()
    assert rewards.tolist() == [0] * 4 and not dones.any()


@pytest.mark.parametrize("response,command,valid,parsed", [
    (GOOD.format("open door"), "open door", 1, True),
    ("<action>open door</action>", "open door", 0, True),  # reasoning tags missing
    ("<think>\u4e00</think><action>open door</action>", "open door", 0, True),
    ("<think>t</think>open door", "<think>t</think>open door", 0, False),
    (GOOD.format(" "), "", 0, False),
])
def test_projection_never_replaces_invalid_actions(response, command, valid, parsed):
    commands, valids = sciworld_projection([response])
    assert commands == [command] and valids == [valid]
    assert sciworld_envs.__package__ and SciWorldEnvironmentManager.step.__globals__["extract_action"](response)[1] == parsed


def test_close_stops_every_simulator(fake):
    train, val = env_manager.make_envs(config())
    train.close()
    train.close()
    assert [env.closed for env in fake.instances] == [True] * 4 + [False] * 3
    assert len(FakeRay.killed) == 4
    val.close()
    assert all(env.closed for env in fake.instances)


# ---------------------------------------------------------------- grouped rollouts and splits

def test_groups_share_the_task_but_not_the_simulator(fake):
    train, _ = env_manager.make_envs(config(groups=5, n=3))
    train.reset(None)
    loaded = [env.loaded for env in fake.instances[:15]]
    assert all(loaded[i] == loaded[i - i % 3] for i in range(15)) and len(set(loaded)) == 5
    train.step([GOOD.format(f"act {i}") for i in range(15)])
    assert [env.commands for env in fake.instances[:15]] == [[f"act {i}"] for i in range(15)]


@pytest.mark.parametrize("split", ["L0", "L1", "L2"])
def test_train_and_validation_use_different_variations(fake, split):
    pools = {name: {tuple(v) for v in values} for name, values in load_variations(split).items()}
    assert not pools["train"] & pools["test"]
    if split == "L2":
        assert not {task for task, _ in pools["train"]} & {task for task, _ in pools["test"]}
    # Building the validation env second must not reuse the training pool (it did in BEACON).
    train, val = env_manager.make_envs(config(split=split))
    assert {tuple(v) for v in train.envs.variations} == pools["train"]
    assert {tuple(v) for v in val.envs.variations} == pools["test"]


@pytest.mark.parametrize("split", ["L0", "L1", "L2"])
def test_fixed_evaluation_split_and_coverage(split, tmp_path):
    plan = SciWorldEvaluation(split, 4, 0)
    dev, test = plan.episodes["val"], plan.episodes["test"]
    train = set(map(tuple, load_variations(split)["train"]))
    assert not train.intersection(dev) and not train.intersection(test)
    assert not set(dev).intersection(test)
    assert set(dev) <= set(map(tuple, load_variations("L0")["test"]))
    assert set(test) <= set(map(tuple, load_variations("L2" if split == "L2" else "L1")["test"]))
    assert Counter(t for t, _ in dev) == {t: 4 for t, _ in train}
    assert set(Counter(t for t, _ in test).values()) == {4}
    if split == "L2":
        assert len(dev) == 76 and len(set(test)) == 40
        assert not {t for t, _ in dev}.intersection(t for t, _ in test)
    else:
        assert len(dev) == 116 and len(set(dev)) == 113
        assert len(test) == len(set(test)) == 116
        assert {t for t, _ in dev} == {t for t, _ in test}
    plan.save(tmp_path)
    saved = json.loads((tmp_path / "sciworld_eval.json").read_text())
    assert {k: list(map(tuple, v)) for k, v in saved.items()} == plan.episodes


def test_training_seed_does_not_change_evaluation(fake):
    cfg = config(val=116)
    train, val = env_manager.make_envs(cfg)
    before = val.evaluation.episodes
    cfg.env.seed = 42
    other_train, other_val = env_manager.make_envs(cfg)
    assert before == other_val.evaluation.episodes
    assert before != SciWorldEvaluation("L0", 4, 1).episodes
    assert train.reset(None)[0]["task"] != other_train.reset(None)[0]["task"]
    for manager in (val, other_val, val):
        _, infos = manager.reset(None)
        assert [(info["task_num"], info["variation"]) for info in infos] == before["val"]


@pytest.mark.parametrize("split", ["L0", "L1", "L2"])
def test_direct_validation_reset_uses_only_fixed_dev_ids(fake, split):
    cfg = config(val=116, split=split)
    cfg.env.sciworld.eval_seed = 42
    _, val = env_manager.make_envs(cfg)
    plan = SciWorldEvaluation(split, 4, 42)
    for _ in range(2):
        _, infos = val.envs.reset()
        pairs = [(info["task_num"], info["variation"]) for info in infos]
        assert pairs == plan.episodes["val"]
        assert not set(pairs).intersection(plan.episodes["test"])


# ---------------------------------------------------------------- rewards and success

@pytest.mark.parametrize("script,rewards,won,final_raw,evaluation,simulator_done", [
    ([10, 40, (100, True)], [0, 0, 1.0], True, 100, 100, True),
    ([10, 75], [0, 0, 0, 0], False, 75, 75, False),
    ([20], [0, 0, 0, 0], False, 20, 20, False),
    ([0], [0, 0, 0, 0], False, 0, 0, False),
    ([10, 40, (-100, True)], [0, 0, 0], False, -100, 40, True),
    ([(75, True)], [0], False, 75, 75, True),
    ([100, (99, True)], [0, 0], False, 99, 99, True),
    ([10, 40, 70, 100], [0, 0, 0, 1.0], True, 100, 100, False),
])
def test_terminal_reward_and_strict_success(fake, script, rewards, won, final_raw, evaluation, simulator_done):
    _, results = run_worker(script, reward_mode="binary")
    n = len(rewards)
    assert [reward for _, reward, _, _ in results] == pytest.approx(rewards + [0] * (len(results) - n))
    assert [done for _, _, done, _ in results] == [False] * (n - 1) + [True] * (len(results) - n + 1)
    assert not any(info["won"] for *_, info in results[:n - 1])
    for *_, info in results[n - 1:]:
        assert info["won"] is won
        assert (info["raw_score"], info["eval_score"]) == (final_raw, evaluation)
        assert info["simulator_done"] is simulator_done and info["truncated"] is not simulator_done


@pytest.mark.parametrize("script,expected,won", [
    ([1, 40, 40, (100, True)], [1, 1, 0, 11], True),
    ([30, 20, 25, (25, True)], [1, 0, 1, 10], False),
    ([10, (72, True)], [1, 11], False),
    ([10, (-100, True)], [1, 0], False),
    ([10, 75], [1, 1, 0, 0], False),  # policy limit only
    ([(0, True)], [0], False),
])
def test_beacon_rewards_and_strict_success(fake, script, expected, won):
    worker, results = run_worker(script)
    expected += [0] * (len(results) - len(expected))
    assert [r for _, r, _, _ in results] == expected
    assert [info["task_reward"] for *_, info in results] == expected
    assert [info["subgoal_completed"] for *_, info in results] == [r in (1, 11) for r in expected]
    assert results[-1][-1]["won"] is won
    worker.reset(1, 1)
    assert worker.step("x")[1] == expected[0]


@pytest.mark.parametrize("mode,expected", [
    ("beacon", [1, 11]), ("strict_milestones", [0, 1]), ("binary", [0, 0]),
])
def test_initial_positive_score_and_partial_timeout(fake, monkeypatch, mode, expected):
    monkeypatch.setattr(fake, "reset", lambda self: ("room 0", self._info(8)))
    fake.script = [8, (72, True)]
    cfg = config(groups=1, n=1)
    cfg.env.sciworld.reward_mode = mode
    train, _ = env_manager.make_envs(cfg)
    _, infos = train.reset(None)
    assert infos[0]["task_reward"] == 0 and not infos[0]["subgoal_completed"]
    steps = [train.step([GOOD.format("look around")]) for _ in expected]
    assert [step[1].item() for step in steps] == expected
    assert steps[-1][-1][0]["legacy_won"] and not steps[-1][-1][0]["won"]


def test_finished_worker_is_not_stepped_and_missing_score_is_an_error(fake):
    worker, _ = run_worker([(100, True)])
    assert worker.env.commands == ["x"]
    worker.reset(1, 1)
    assert worker.env.loaded[:2] == ("task-1", 1) and worker.eval_score == 0
    with pytest.raises(KeyError):
        worker._info({"reward": 0}, ended=True, simulator_done=True)


# ---------------------------------------------------------------- rollout loop

class Tokenizer:
    eos_token_id = 2
    pad_token_id = 0
    responses = [GOOD.format("go 0")]

    def apply_chat_template(self, chat, **kwargs):
        return chat[0]["content"]

    def encode(self, prompt, **kwargs):
        return [1]

    def decode(self, tokens, **kwargs):
        return ""

    def __call__(self, prompt, **kwargs):
        return {"input_ids": torch.tensor([[1]]), "attention_mask": torch.tensor([[1]])}

    def batch_decode(self, responses, **kwargs):
        return [self.responses[i % len(self.responses)] for i in range(len(responses))]


class Actor:
    world_size = 1

    def generate_sequences(self, inputs):
        responses = torch.ones(len(inputs), 1, dtype=torch.long)
        return DataProto.from_dict(tensors={
            "input_ids": torch.cat([inputs.batch["input_ids"], responses], dim=1), "responses": responses})


def test_trainer_uses_same_dev_episodes_and_separate_test_with_small_worker_pool(fake, monkeypatch):
    from verl.trainer.ppo.ray_trainer import RayPPOTrainer

    n = 32
    cfg = config(val=n, max_steps=2)
    cfg.trainer = {"log_val_generations": 0}
    cfg.reward_model = {"enable": False}
    cfg.actor_rollout_ref = {"rollout": {"val_kwargs": {"n": 1, "do_sample": False}}}
    trainer = RayPPOTrainer.__new__(RayPPOTrainer)
    trainer.config = cfg
    _, trainer.val_envs = env_manager.make_envs(cfg)
    trainer.tokenizer = Tokenizer()
    trainer.traj_collector = TrajectoryCollector(cfg, trainer.tokenizer)
    trainer.actor_rollout_wg = Actor()
    trainer.actor_rollout_wg.world_size = 8
    trainer.val_dataloader = [{
        **{k: torch.ones(n, 1, dtype=torch.long) for k in ("input_ids", "attention_mask", "position_ids")},
        **{k: np.array(["text"] * n, dtype=object) for k in ("data_source", "raw_prompt_ids", "raw_prompt")},
    }]

    def episode_reward(batch, **kw):
        returns = batch.non_tensor_batch["episode_rewards"].astype(np.float32)
        return {"reward_tensor": torch.from_numpy(returns).unsqueeze(1)}

    trainer.val_reward_fn = episode_reward
    loaded = []
    load = fake.load

    def record(self, task, variation, simplifications):
        load(self, task, variation, simplifications)
        loaded.append((int(task.split("-")[1]), variation))
        # The successful task takes twice as long. It should have equal weight.
        self.script = [15, (100, True)] if task == "task-28" else [(25, True)]

    monkeypatch.setattr(fake, "load", record)
    for stage in ("val", "val", "test"):
        loaded.clear()
        metrics = trainer._validate(final_test=stage == "test")
        assert loaded == trainer.val_envs.evaluation.episodes[stage]
        assert all(key.startswith(stage + "/") for key in metrics)
        assert metrics[f"{stage}/sciworld_episodes"] == 116
        assert metrics[f"{stage}/sciworld_unique_variations"] == (113 if stage == "val" else 116)
        assert metrics[f"{stage}/success_rate"] == pytest.approx(1 / 29)
        assert metrics[f"{stage}/sciworld_legacy_success_rate"] == 1
        assert metrics[f"{stage}/text/test_score"] == pytest.approx((12 + 28 * 11) / 29)
        assert metrics[f"{stage}/sciworld_task_reward (not success_rate)"] == pytest.approx((12 + 28 * 11) / 29)
        assert metrics[f"{stage}/sciworld_macro_success_rate"] == pytest.approx(1 / 29)
        assert metrics[f"{stage}/sciworld_macro_score"] == pytest.approx((100 + 28 * 25) / 29)
        assert metrics[f"{stage}/sciworld/task_28/score"] == 100


def collect(scripts, estimator="gigpo", max_steps=3, responses=None):
    """Roll out one group of len(scripts) trajectories and return the training rows."""
    n = len(scripts)
    cfg = config(max_steps=max_steps, groups=1, n=n, estimator=estimator)
    FakeScienceWorld.instances.clear()
    train, _ = env_manager.make_envs(cfg)
    for env, script in zip(FakeScienceWorld.instances, scripts):
        env.script = script
    tokenizer = Tokenizer()
    tokenizer.responses = responses or Tokenizer.responses
    prompts = DataProto.from_dict(tensors={"input_ids": torch.ones(n, 1, dtype=torch.long)},
                                  non_tensors={"raw_prompt": [""] * n, "data_source": ["text"] * n})
    collector = TrajectoryCollector(cfg, tokenizer)
    return collector.gather_rollout_data(*collector.vanilla_multi_turn_loop(prompts, Actor(), train))


def test_rollout_rewards_success_and_alignment(fake):
    rows = collect([[(100, True)], [10, 75], [10, (-100, True)], [0]]).non_tensor_batch
    uids = list(dict.fromkeys(rows["traj_uid"]))
    assert len(set(rows["uid"])) == 1 and len(uids) == 4
    by_traj = {key: [rows[key][rows["traj_uid"] == uid].tolist() for uid in uids]
               for key in ("rewards", "episode_rewards", "episode_success", "t", "next_obs", "final_obs", "anchor_obs")}
    # Progress counts even when a later action fails. Padding never earns a reward.
    assert by_traj["rewards"] == [[11.0], [1, 1, 0], [1, 0], [0, 0, 0]]
    assert by_traj["t"] == [[1], [1, 2, 3], [1, 2], [1, 2, 3]]
    assert by_traj["episode_rewards"] == [[11], [2, 2, 2], [1, 1], [0, 0, 0]]
    assert [s[0] for s in by_traj["episode_success"]] == [1, 0, 0, 0]
    # Only a full score marks the success state that graph estimators use as their target.
    assert [obs[-1] == "success" for obs in by_traj["next_obs"]] == [True, False, False, False]
    assert by_traj["anchor_obs"][1] == ["room 0\nbag", "room 1\nbag", "room 2\nbag"]
    assert by_traj["final_obs"][1] == ["did go 0\nroom 3\nbag"] * 3

    metrics = {key: rows[key][0] for key in rows if "success_rate" in key}
    assert metrics == pytest.approx({
        "success_rate": .25, "sciworld_legacy_success_rate": .25,
        "sciworld_eval_score (not success_rate)": (100 + 75 + 10 + 0) / 4,
        "sciworld_task_reward (not success_rate)": 14 / 4,
        "sciworld_episode_length (not success_rate)": 9 / 4,
    })


@pytest.mark.parametrize("mode", ["mean_norm", "mean_std_norm"])
def test_relace_weights_discounted_progress_once_per_step(fake, mode):
    from verl.trainer.ppo.ray_trainer import compute_advantage

    batch = collect([[10, 10, 20], [0, 10, 20]], estimator="relace")
    # The same total reward gives zero macro advantage. At gamma=.5 the two
    # sequences of G_t are [1.25, .5, 1] and [.75, 1.5, 1].
    batch.batch["response_mask"] = torch.ones(6, 1)
    batch.batch["token_level_rewards"] = torch.full((6, 1), 2.)
    batch.batch["old_log_probs"] = torch.zeros(6, 1)
    batch.batch["relace_original_probability"] = torch.full((6,), .5)
    batch.batch["relace_hindsight_probability"] = torch.tensor([.6, .5, .4, .4, .6, .5])
    order = torch.tensor([4, 0, 2, 1, 5, 3])
    batch.reorder(order)
    compute_advantage(batch, "relace", env_name="sciworld", gamma=.9, relace_gamma=.5,
                      gigpo_mode=mode, relace_smooth=False, relace_no_harm=True)
    # Center rho_t * G_t within each pair of matching states.
    q = torch.tensor([[1.5, .5, .8], [.6, 1.8, 1.]])
    expected = q - q.mean(0)
    if mode == "mean_std_norm":
        expected /= q.std(0) + 1e-6
    torch.testing.assert_close(batch.batch["advantages"][:, 0], expected.flatten()[order], atol=2e-6, rtol=1e-5)
    assert batch.meta_info["relace_metrics"]["relace/qh_abs_mean"] == pytest.approx(q.mean().item(), abs=2e-6)


def test_other_environments_keep_positive_return_as_success_marker():
    cfg = config()
    cfg.env.env_name = "webshop"
    row = dict(traj_uid="a", active_masks=True, next_obs="state")
    collector = TrajectoryCollector(cfg, Tokenizer())
    batch = collector.gather_rollout_data([[row]], np.array([10.]), np.array([1.]), {"success_rate": np.array([0.])},
                                          np.array(["a"], dtype=object), np.array([0.]))
    assert batch.non_tensor_batch["next_obs"].tolist() == ["success"]


# ---------------------------------------------------------------- real simulator

needs_simulator = pytest.mark.skipif(shutil.which("java") is None, reason="needs Java")


@needs_simulator
def test_real_simulator_episode_and_shutdown():
    pytest.importorskip("scienceworld")
    worker = sciworld_envs.SciWorldWorker({"max_steps": 4, "simplifications_preset": "easy"})
    obs, info = worker.reset(1, 0)
    assert "room" in obs and info["raw_score"] == 0 and len(info["valid_commands"]) > 26
    assert worker.step("inventory")[1:3] == (0.0, False)
    assert "No known action" in worker.step("fly to the moon")[0]
    worker.step("look around")
    # Free actions use no simulator moves, so only the policy step limit ends this episode.
    _, reward, done, info = worker.step("look around")
    assert done and info["truncated"] and not info["won"] and reward == 0.0
    java = worker.env._gateway.java_process
    worker.close()
    assert java.wait(timeout=20) is not None


@needs_simulator
@pytest.mark.parametrize("mode,expected", [
    ("beacon", [1, 1, 1, 0, 0, 10]),
    ("strict_milestones", [1, 1, 1, 0, 0, 0]),
    ("binary", [0, 0, 0, 0, 0, 0]),
])
def test_real_simulator_wait_timeout(mode, expected):
    pytest.importorskip("scienceworld")
    worker = sciworld_envs.SciWorldWorker({"max_steps": 30, "simplifications_preset": "easy", "reward_mode": mode})
    try:
        worker.reset(21, 157)  # Measure the melting point of an unknown substance.
        commands = ["teleport to kitchen", "focus on thermometer", "focus on solid unknown substance Q",
                    "wait", "wait", "wait"]
        results = [worker.step(command) for command in commands]
        _, _, done, info = results[-1]
        assert done and info["simulator_done"] and not info["won"]
        assert 0 < info["raw_score"] == info["eval_score"] < 100
        assert info["legacy_won"]
        assert [r for _, r, _, _ in results] == expected
    finally:
        worker.close()


@needs_simulator
def test_real_simulator_scores_a_solved_and_a_failed_task():
    """Replays the simulator's reference solution, which training and evaluation never request."""
    pytest.importorskip("scienceworld")
    worker = sciworld_envs.SciWorldWorker({"max_steps": 200, "simplifications_preset": "easy", "reward_mode": "binary"})
    find_non_living_thing = 7
    worker.reset(find_non_living_thing, 0)
    worker.env.load(worker.task_names[find_non_living_thing], 0, "easy", generateGoldPath=True)
    solution = worker.env.get_gold_action_sequence()
    worker.env.reset()
    results = [worker.step(command) for command in solution]
    ended = next(i for i, (_, _, done, _) in enumerate(results) if done)
    _, reward, _, info = results[ended]
    assert info["raw_score"] == 100 and info["won"] and reward == 1.0
    assert sum(r for _, r, _, _ in results) == 1.0

    assert worker.reset(find_non_living_thing, 0)[1]["eval_score"] == 8  # some tasks start with partial credit

    _, info = worker.reset(1, 0)
    wrong = "focus on agent"
    assert wrong in info["valid_commands"]
    _, reward, done, info = worker.step(wrong)
    assert (reward, done, info["won"], info["raw_score"], info["eval_score"]) == (0.0, True, False, -100, 0)
    worker.close()
