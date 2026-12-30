import numpy as np
import pytest
import torch

from relace import action_probes as probes


class Tokenizer:
    pad_token_id = eos_token_id = 0
    all_special_ids = [0]

    def __call__(self, prompt, **kwargs):
        ids = torch.tensor([self.encode(prompt)])
        return {"input_ids": ids, "attention_mask": torch.ones_like(ids)}

    def apply_chat_template(self, messages, *, tokenize, add_generation_prompt):
        assert not tokenize and add_generation_prompt
        return messages[0]["content"] + "\nassistant>"

    def encode(self, text, add_special_tokens=False):
        return list(text.encode())

    def decode(self, tokens, **kwargs):
        return bytes(tokens).decode()


@pytest.mark.parametrize("template", ["webshop", "alfworld", "webshop_result"])
def test_prompts_share_menu_and_history(template):
    original, hindsight = probes.probe_prompts("task", "history", "state", ["turn", "look"], "final", template)
    menu = "History:\nhistory\n\nCurrent observation:\nstate\n\nAvailable actions:\n(A) turn\n(B) look"
    assert menu in original and menu in hindsight
    if template in probes.GOALS:
        assert original.replace("Task:\ntask", "Task:\n" + probes.GOALS[template] + "final") == hindsight
    else:
        assert hindsight == original + "\nRESULT: final\n"


def test_alfworld_snapshots_commands_before_step():
    OmegaConf = pytest.importorskip("omegaconf").OmegaConf
    from agent_system.environments.env_manager import AlfWorldEnvironmentManager

    class Env:
        get_admissible_commands = [["look", "take mug"]]

        def reset(self):
            return ["Hall.\nYour task is to: find mug"], None, [{}]

        def step(self, actions):
            assert actions == ["take mug"]
            self.get_admissible_commands[0][:] = ["look", "drop mug"]
            return ["Holding mug."], None, [0], [False], [{}]

    manager = AlfWorldEnvironmentManager(
        Env(), lambda actions, commands: (["take mug"], [True]), OmegaConf.create({"env": {"history_length": 1}})
    )
    obs, _ = manager.reset(None)
    successor, _, _, infos = manager.step(["<think>...</think><action>Take Mug</action>"])
    assert obs["probe_history"] == [""]
    assert "take mug" in successor["probe_history"][0]
    assert infos[0]["probe_menu"] == {"candidates": ("look", "take mug"), "executed": "take mug"}
    original, hindsight = probes.probe_prompts(
        obs["task"][0], "", obs["anchor"][0], infos[0]["probe_menu"]["candidates"], "Holding mug.", "alfworld"
    )
    assert original.count("find mug") == 1 and "find mug" not in hindsight


def test_alfworld_hindsight_uses_terminal_observation_for_wins_and_timeouts():
    pytest.importorskip("tensordict")
    from omegaconf import OmegaConf
    from agent_system.environments.env_manager import AlfWorldEnvironmentManager
    from agent_system.multi_turn_rollout import TrajectoryCollector
    from verl import DataProto

    class Env:
        get_admissible_commands = [["look"], ["look"]]
        turn = 0

        def reset(self):
            return ["Hall.\nYour task is to: find mug"] * 2, None, [{}, {}]

        def step(self, actions):
            self.turn += 1
            obs = ["Found mug." if self.turn == 1 else "Inactive.", f"Hall {self.turn}."]
            return obs, None, [10, 0], [True, False], [{"won": True}, {"won": False}]

    class Actor:
        world_size = 1

        def generate_sequences(self, data):
            data.batch["responses"] = torch.ones(2, 1, dtype=torch.long)
            return data

    class RolloutTokenizer(Tokenizer):
        def batch_decode(self, responses, **kwargs):
            return ["look"] * len(responses)

    config = OmegaConf.create({
        "env": {"max_steps": 2, "history_length": 2, "rollout": {"n": 2}},
        "algorithm": {"adv_estimator": "relace", "relace": {"hindsight_template": "alfworld"}},
        "data": {"max_prompt_length": 2048, "truncation": "error"},
    })
    manager = AlfWorldEnvironmentManager(Env(), lambda actions, commands: (actions, [True, True]), config)
    collector = TrajectoryCollector(config, RolloutTokenizer())
    batch = DataProto.from_dict(
        tensors={"input_ids": torch.ones(2, 1)},
        non_tensors={"raw_prompt": ["", ""], "data_source": ["text", "text"]},
    )
    result = collector.vanilla_multi_turn_loop(batch, Actor(), manager)
    rows = collector.gather_rollout_data(*result).non_tensor_batch
    assert rows["final_obs"].tolist() == ["Found mug.", "Hall 2.", "Hall 2."]
    assert "find mug" in rows["prompt_text"][0]


def test_alfworld_fallback_relabels_goal_without_leaking_reset_task():
    pytest.importorskip("ray")
    from omegaconf import OmegaConf
    from verl import DataProto
    from verl.trainer.ppo.ray_trainer import RayPPOTrainer

    trainer = RayPPOTrainer.__new__(RayPPOTrainer)
    trainer.tokenizer = Tokenizer()
    trainer.config = OmegaConf.create({
        "algorithm": {"relace": {"hindsight_template": "alfworld"}},
        "data": {"max_prompt_length": 512, "truncation": "error"},
    })
    task = "Your task is to: find mug"
    prompt = f"{task}\n[Observation 1: 'Hall.\n{task}', Action 1: 'look']\nKitchen."
    batch = DataProto.from_dict(
        tensors={"position_ids": torch.zeros(1, 1), "responses": torch.ones(1, 1, dtype=torch.long),
                 "response_mask": torch.ones(1, 1)},
        non_tensors={"prompt_text": [prompt], "probe_task": ["find mug"], "final_obs": ["Holding mug."]},
    )
    result = trainer._build_relace_hindsight_batch(batch)
    ids = result.batch["input_ids"][0, :-1]
    hindsight = trainer.tokenizer.decode(ids[ids != 0].tolist())
    assert "find mug" not in hindsight
    assert hindsight.count(probes.GOALS["alfworld"] + "Holding mug.") == 1
    assert "Action 1: 'look']\nKitchen." in hindsight
    assert batch.non_tensor_batch["prompt_text"][0] == prompt


def test_actor_gathers_all_choices_at_last_prompt_position_in_one_pass():
    pytest.importorskip("tensordict")
    from types import SimpleNamespace
    from omegaconf import OmegaConf
    from verl import DataProto
    from verl.workers.actor.dp_actor import DataParallelPPOActor

    class Model(torch.nn.Module):
        calls = 0

        def forward(self, input_ids, **kwargs):
            assert not self.training and not torch.is_grad_enabled()
            self.calls += 1
            logits = torch.nn.functional.one_hot((input_ids + 1) % 4, num_classes=4).float() * 1000
            return SimpleNamespace(logits=logits)

    model = Model()
    actor = DataParallelPPOActor(OmegaConf.create({"ulysses_sequence_parallel_size": 1, "use_torch_compile": False}), model)
    actor.device_name = "cpu"

    def dispatch(tensors):
        meta = dict(micro_batch_size=2, temperature=1., use_dynamic_bsz=False)
        scores, _ = actor.compute_log_prob(DataProto.from_dict(tensors=tensors, meta_info=meta))
        return scores

    requests = [probes.Request([1, 2, 3], [0, 2], 0), probes.Request([2], [0, 1, 2], 1)]
    actual = probes.score_requests(requests, True, 0, dispatch)
    torch.testing.assert_close(actual, torch.tensor([1., 1 / 3]))
    assert model.calls == 1


def test_paired_teacher_forcing_includes_eos_and_masks_padding():
    class BoundaryTokenizer(Tokenizer):
        def encode(self, text, **kwargs):
            # Only the hindsight side merges across the first answer position.
            if "[Target Page]" in text and text.endswith(">B"):
                return list(text[:-2].encode()) + [255]
            return super().encode(text, **kwargs)

    menus = [
        {"candidates": ["one", "two"], "executed": "two"},
        {"candidates": [str(i) for i in range(27)], "executed": "26"},
    ]
    metadata = dict(probe_task=["task"] * 2, probe_history=[""] * 2, anchor_obs=["s"] * 2,
                    final_obs=["f"] * 2, probe_menu=menus)
    probabilities = torch.full((2, 2), torch.nan)
    calls = []

    def dispatch(tensors):
        responses = tensors["responses"]
        # The worker returns a log probability at each continuation position.
        # AA is longer than A and EOS is also the padding ID.
        mask = tensors["attention_mask"][:, -responses.size(1):].bool()
        assert (responses[torch.arange(len(responses)), mask.sum(-1) - 1] == 0).all()
        calls.append(responses[mask].tolist())
        return torch.where(mask, -torch.ones_like(responses).float(), torch.nan)

    def score(requests, single_token):
        assert not single_token
        return probes.score_requests(requests, single_token, 0, dispatch)

    probes.probe_probabilities(metadata, probabilities, BoundaryTokenizer(), "webshop", 4096, 8, {}, score)
    assert len(calls) == 1
    assert probes.choice_label(26) == "AA"
    expected = torch.tensor([-2.] * 26 + [-3.]).softmax(0)[-1]
    torch.testing.assert_close(probabilities[0], torch.tensor([.5, .5]))
    torch.testing.assert_close(probabilities[1], expected.expand(2))


def test_trainer_keeps_row_alignment_and_pairs_fallback():
    pytest.importorskip("ray")
    from omegaconf import OmegaConf
    from verl import DataProto
    from verl.trainer.ppo.ray_trainer import RayPPOTrainer

    # Interleave trajectories and timesteps; the subset needing hindsight is
    # noncontiguous. World size 3 also forces duplicate-row dispatch padding.
    menus = [
        {"candidates": ["go", "run", "go"], "executed": "run"},
        None,
        {"candidates": ["one"], "executed": "one"},
        {"candidates": ["z", "b", "a"], "executed": "z"},
        {"candidates": ["click[x]"], "executed": "search[x]"},
        {"candidates": ["q", "r"], "executed": "r"},
        {"candidates": ["a", "b"], "executed": "a"},
    ]
    finals = ["f", "f", "f", "f", "f", "bad logits", "x" * 1024]
    n = len(menus)
    old = -torch.arange(1, n + 1).float()[:, None].expand(-1, 2).clone()
    batch = DataProto.from_dict(
        tensors=dict(old_log_probs=old.clone(), response_mask=torch.ones(n, 2),
                     responses=torch.ones(n, 2, dtype=torch.long), position_ids=torch.zeros(n, 2)),
        non_tensors=dict(
            probe_menu=np.array(menus, dtype=object),
            probe_task=np.array([probes.GOALS["webshop"] + "f"] * n, dtype=object),
            anchor_obs=np.array(["state"] * n, dtype=object), probe_history=np.array([""] * n, dtype=object),
            final_obs=np.array(finals, dtype=object), traj_uid=np.array(["a", "b", "a", "b", "c", "c", "b"]),
            t=np.array([1, 1, 2, 2, 1, 2, 3]),
        ),
    )
    trainer = RayPPOTrainer.__new__(RayPPOTrainer)
    trainer.config = OmegaConf.create({
        "algorithm": {"relace": {"temp": 2., "hindsight_template": "webshop"}},
        "actor_rollout_ref": {"rollout": {"log_prob_micro_batch_size_per_gpu": 2}},
        "data": {"max_prompt_length": 512, "max_response_length": 8},
    })
    trainer.tokenizer = Tokenizer()
    fallback_rows = []

    def fallback_input(rows):
        fallback_rows.extend(zip(rows.non_tensor_batch["traj_uid"], rows.non_tensor_batch["t"]))
        return rows

    trainer._build_relace_hindsight_batch = fallback_input

    class Worker:
        world_size = 3

        def compute_log_prob(self, data):
            assert len(data) % self.world_size == 0
            return DataProto.concat([self.score_shard(shard) for shard in data.chunk(self.world_size)])

        def score_shard(self, data):
            if not data.meta_info.get("relace_probe"):
                return DataProto.from_dict({"old_log_probs": data.batch["old_log_probs"] * 2})
            labels = data.batch["probe_label_ids"]
            # A high padding logit would dominate if it leaked into softmax.
            logits = torch.where(labels == -1, 1000, labels).float()
            for i, ids in enumerate(data.batch["input_ids"]):
                content = trainer.tokenizer.decode(ids.tolist())
                if "bad logits" in content:
                    logits[i, 0] = torch.nan
                assert "(A) one" not in content
            return DataProto.from_dict({"probe_scores": logits})

    trainer.actor_rollout_wg = Worker()
    trainer._score_relace_actions(batch)
    assert fallback_rows == [("b", 1), ("c", 1), ("c", 2), ("b", 3)]
    p = batch.batch["relace_original_probability"]
    h = batch.batch["relace_hindsight_probability"]
    good = [0, 2, 3]
    expected = torch.tensor([torch.tensor([0., 1.]).softmax(0)[1], 1., torch.tensor([0., 1., 2.]).softmax(0)[0]])
    torch.testing.assert_close(p[good], expected.sqrt())
    torch.testing.assert_close(h[good], p[good])
    bad = [1, 4, 5, 6]
    torch.testing.assert_close(p[bad], (old[bad, 0] / 2).exp())
    torch.testing.assert_close(h[bad], old[bad, 0].exp())
    assert torch.equal(batch.batch["old_log_probs"], old)
    assert (batch.batch["responses"] == 1).all()


def test_relace_old_scores_every_response_and_uses_original_ratio(monkeypatch):
    pytest.importorskip("ray")
    from omegaconf import OmegaConf
    from verl import DataProto
    from verl.trainer.ppo.ray_trainer import RayPPOTrainer, compute_advantage

    # Equal original and hindsight scores expose the legacy epsilon at low probability.
    old = torch.tensor([[-15., -17.], [-1., 0.]] * 2)
    responses = torch.tensor([[1, 2], [3, 0]] * 2)
    mask = responses.ne(0).float()
    batch = DataProto.from_dict(
        tensors=dict(old_log_probs=old.clone(), responses=responses, response_mask=mask,
                     position_ids=torch.zeros_like(responses), token_level_rewards=mask),
        non_tensors=dict(prompt_text=np.array(["Your task is to: shop\n"] * 4),
                         final_obs=np.array(["done"] * 4), anchor_obs=np.array(["x", "y"] * 2),
                         uid=np.array(["task"] * 4), traj_uid=np.array(["a", "a", "b", "b"])),
    )
    trainer = RayPPOTrainer.__new__(RayPPOTrainer)
    trainer.tokenizer = Tokenizer()
    trainer.config = OmegaConf.create({
        "algorithm": {"adv_estimator": "relace_old", "relace": {"hindsight_template": "webshop"}},
        "data": {"max_prompt_length": 128, "truncation": "error"},
    })
    monkeypatch.setattr(probes, "probe_probabilities", lambda *args: pytest.fail("unexpected probe"))

    class Worker:
        world_size = 3

        def compute_log_prob(self, data):
            assert len(data) == 6
            assert torch.equal(data.batch["responses"][:4], responses)
            assert torch.equal(data.batch["attention_mask"][:4, -2:], mask)
            for ids in data.batch["input_ids"]:
                assert "[Target Page]: done" in trainer.tokenizer.decode(ids.tolist())
            return DataProto.from_dict({"old_log_probs": torch.cat([old, old[:2]])})

    trainer.actor_rollout_wg = Worker()
    assert trainer._score_relace_actions(batch) == {}
    assert torch.equal(batch.batch["hindsight_log_probs"], old)
    assert torch.equal(batch.batch["old_log_probs"], old)
    assert "relace_original_probability" not in batch.batch

    compute_advantage(batch, "relace_old", relace_clip_min=0., relace_clip_max=2.)
    p = torch.tensor([-16., -1.]).exp()
    ratios = p / (p + 1e-6)
    rho = ratios / (ratios.mean() + 1e-6)
    assert batch.meta_info["relace_metrics"]["relace/rho_min"] == pytest.approx(rho.min().item())
