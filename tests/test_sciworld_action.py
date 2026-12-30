"""RELACE action probes on ScienceWorld, from simulator menus to scored probabilities."""
import numpy as np
import pytest
import torch
from omegaconf import OmegaConf

pytest.importorskip("ray")

from test_sciworld import GOOD, collect, fake  # noqa: F401  (fixture)

from relace import action_probes as probes, core_relace
from verl import DataProto
from verl.trainer.ppo.ray_trainer import RayPPOTrainer


class WordTokenizer:
    """Bytes, except after the generation prompt: known labels are one token there, other labels are several."""
    pad_token_id = eos_token_id = 0
    all_special_ids = [0]
    split_labels = ("C",)  # labels the tokenizer needs several tokens for

    def __init__(self, capacity=20):
        self.labels = {probes.choice_label(i): 1000 + i for i in range(capacity)}

    def apply_chat_template(self, messages, *, tokenize, add_generation_prompt):
        return messages[0]["content"] + "\nassistant>"

    def encode(self, text, add_special_tokens=False):
        head, marker, label = text.rpartition("assistant>")
        if marker and label:
            known = label in self.labels and label not in self.split_labels
            return list((head + marker).encode()) + ([self.labels[label]] if known else [*label.encode(), 255])
        return list(text.encode())

    def decode(self, tokens, **kwargs):
        return bytes(tokens).decode()


def score_batch(rows, tokenizer, max_prompt=4096):
    """Run the trainer's scoring with a worker that prefers commands by label, and record its inputs."""
    n = len(rows)
    rows.batch["old_log_probs"] = -torch.arange(1, n + 1).float()[:, None]
    rows.batch["response_mask"] = torch.ones(n, 1)
    rows.batch["position_ids"] = torch.zeros(n, 2)
    trainer = RayPPOTrainer.__new__(RayPPOTrainer)
    trainer.config = OmegaConf.create({
        "algorithm": {"relace": {"hindsight_template": "sciworld"}},
        "actor_rollout_ref": {"rollout": {"log_prob_micro_batch_size_per_gpu": 4}},
        "data": {"max_prompt_length": max_prompt, "max_response_length": 8},
    })
    trainer.tokenizer = tokenizer
    fallback, scored = [], []

    def hindsight_batch(selected):
        fallback.extend(zip(selected.non_tensor_batch["traj_uid"], selected.non_tensor_batch["t"]))
        return selected

    class Worker:
        world_size = 1

        def compute_log_prob(self, data):
            if not data.meta_info.get("relace_probe"):
                return DataProto.from_dict({"old_log_probs": data.batch["old_log_probs"] * 2})
            assert "probe_label_ids" in data.batch  # one forward pass per prompt, never one per command
            for ids, mask, labels in zip(*(data.batch[k] for k in ("input_ids", "attention_mask", "probe_label_ids"))):
                scored.append((tokenizer.decode(ids[mask.bool()].tolist()), labels[labels >= 0].tolist()))
            return DataProto.from_dict({"probe_scores": (data.batch["probe_label_ids"] % 7).float()})

    trainer._build_relace_hindsight_batch = hindsight_batch
    trainer.actor_rollout_wg = Worker()
    metrics = trainer._score_relace_actions(rows)
    return metrics, scored, fallback


def test_menus_come_from_the_state_before_the_action(fake):  # noqa: F811
    rows = collect([[0, 0, 0]], estimator="relace", responses=[GOOD.format(" GO  0 ")]).non_tensor_batch
    menus = rows["probe_menu"].tolist()
    # The first menu is from reset, later ones from the previous transition. "go 0" is gone after step one.
    assert [menu["candidates"] for menu in menus] == [(f"go {t}", "look around", "mix cup") for t in range(3)]
    assert [menu["executed"] for menu in menus] == ["go 0"] * 3
    assert rows["probe_observation"].tolist() == ["room 0\nbag", "did go 0\nbag", "did go 0\nbag"]
    assert rows["probe_history"][0] == "" and "go 0" in rows["probe_history"][1]


def test_scienceworld_steps_reach_action_scoring(fake):  # noqa: F811
    rows = collect([[(100, True)], [0, 40]], estimator="relace", max_steps=2, responses=[
        GOOD.format("look around"),
        "no reasoning tags <action>mix cup</action>",
    ])
    tokenizer = WordTokenizer()
    metrics, scored, fallback = score_batch(rows, tokenizer)
    assert fallback == [] and metrics["relace/probe_action_level_fraction"] == 1
    assert metrics["relace/probe_menu_size_mean"] == metrics["relace/probe_menu_size_max"] == 3
    assert rows.non_tensor_batch["is_action_valid"].tolist() == [True, False, False]

    # "C" is not a single token, so the third command is labelled "D" on both sides.
    ids = [1000, 1001, 1003]
    assert len(scored) == 2 * len(rows)
    for row in range(len(rows)):
        original, hindsight = scored[2 * row][0], scored[2 * row + 1][0]
        t = rows.non_tensor_batch["t"][row] - 1
        assert f"Available actions:\n(A) go {t}\n(B) look around\n(D) mix cup\n" in original
        assert original.split("\n\nHistory:")[1] == hindsight.split("\n\nHistory:")[1]
        assert original.startswith("Task:\ndo task-")
        final = rows.non_tensor_batch["final_obs"][row]
        assert hindsight.startswith(f"Task:\n{probes.GOALS['sciworld']}{final}\n\nHistory:")
        assert scored[2 * row][1] == scored[2 * row + 1][1] == ids
    distribution = torch.tensor([i % 7 for i in ids]).float().softmax(0)
    assert distribution.sum().item() == pytest.approx(1)
    expected = distribution[[1, 2, 2]]  # look around, mix cup, mix cup
    for key in ("relace_original_probability", "relace_hindsight_probability"):
        torch.testing.assert_close(rows.batch[key], expected)
    assert rows.batch["old_log_probs"][:, 0].tolist() == [-1, -2, -3]


@pytest.mark.parametrize("response,capacity,max_prompt,outcome", [
    ("<think>t</think> look around", 20, 4096, "no_action"),
    (GOOD.format("fly"), 20, 4096, "unmatched_action"),
    (GOOD.format("look"), 20, 4096, "unmatched_action"),  # a prefix is not a match
    (GOOD.format("look around"), 3, 4096, "oversized_menu"),  # labels A and B only
    (GOOD.format("look around"), 20, 64, "long_prompt"),
])
def test_unscorable_steps_use_the_paired_fallback(fake, response, capacity, max_prompt, outcome):  # noqa: F811
    rows = collect([[0, 0]], estimator="relace", max_steps=2, responses=[response])
    metrics, scored, fallback = score_batch(rows, WordTokenizer(capacity), max_prompt)
    assert scored == [] and len(fallback) == 2
    assert metrics[f"relace/probe_{outcome}_fraction"] == metrics["relace/probe_fallback_fraction"] == 1
    assert sum(metrics[f"relace/probe_{name}_fraction"] for name in probes.OUTCOMES) == pytest.approx(1)
    # Both sides come from the sequence likelihood; a ratio never mixes the two estimators.
    old = rows.batch["old_log_probs"]
    for key, log_probs in (("relace_original_probability", old), ("relace_hindsight_probability", old * 2)):
        expected = core_relace._compute_hindsight_probability(log_probs, rows.batch["response_mask"], temp=1.0)
        torch.testing.assert_close(rows.batch[key], expected)


def test_probe_rows_stay_aligned_when_reordered(fake):  # noqa: F811
    rows = collect([[0, 0, 0], [(0, True)], [0, (0, True)]], estimator="relace", responses=[
        GOOD.format("look around"), GOOD.format("mix cup"), GOOD.format("fly")])
    order = torch.tensor([4, 0, 5, 3, 2, 1])
    shuffled = rows[order]
    results = [score_batch(batch, WordTokenizer()) for batch in (rows, shuffled)]
    assert {uid for uid, _ in results[0][2]} == {rows.non_tensor_batch["traj_uid"][4]}
    scorable = [i for i, row in enumerate(order.tolist()) if row < 4]
    torch.testing.assert_close(shuffled.batch["relace_original_probability"][scorable],
                               rows.batch["relace_original_probability"][order[scorable]])


def test_single_token_labels_match_the_generic_encoder():
    transformers = pytest.importorskip("transformers")
    try:
        tokenizer = transformers.AutoTokenizer.from_pretrained("Qwen/Qwen2.5-1.5B-Instruct")
    except Exception as error:
        pytest.skip(f"tokenizer unavailable: {type(error).__name__}")
    prefix = tokenizer.apply_chat_template([{"role": "user", "content": ""}], tokenize=False, add_generation_prompt=True)
    labels, ids = zip(*probes.single_token_labels(tokenizer, prefix))
    assert len(set(ids)) == len(labels) == 1544
    assert labels[:68] == tuple(probes.choice_label(i) for i in range(68)) and "BQ" not in labels
    sample = list(range(0, 1544, 37))
    generic = probes._encode_choices(tokenizer, "Which action?", [labels[i] for i in sample], 4096, {})
    fast = probes._encode_choices(tokenizer, "Which action?", [labels[i] for i in sample], 4096, {}, [ids[i] for i in sample])
    assert generic == fast and generic[2]
