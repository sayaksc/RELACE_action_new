"""WebShop outcome templates, tested on trajectories from the real simulator.

The pages, sessions, rewards, automatic resets, environment manager, collector and
trainer formatting are the production code. Only the Lucene index, the spaCy model
and the actor are replaced. SENTINEL values mark data that must not reach scoring.
"""

import importlib
import importlib.util
import json
from pathlib import Path
import sys
from types import ModuleType, SimpleNamespace

import numpy as np
import pytest
import torch

from relace import action_probes as probes
from relace.webshop_outcome import OUTCOME_TEMPLATES, describe_outcome
from test_action_probes import Tokenizer

for name in ("flask", "bs4", "gym", "ray", "tensordict", "omegaconf"):
    pytest.importorskip(name)

WEBSHOP = Path(__file__).resolve().parents[1] / "agent_system/environments/env_package/webshop/webshop"
GOAL = "i need a dishwasher safe ceramic mug in blue, and price lower than 20.00 dollars"
HEADER = "Observed final state:\n"
MUG, TUMBLER, CAMPING = "B07MUGBLU1", "B08TUMBLR2", "B09ENAMEL3"
HIDDEN_PRICE = 27.7777
RESPONSE_LENGTH = 160

# One trajectory per kind of ending. The first two finish at different steps.
ACTIONS = [
    # Correct purchase. Options are clicked in the opposite order from the page.
    ["search[ceramic mug querysentinel]", "click[b07mugblu1]", "click[12 ounce]", "click[blue]", "click[buy now]"],
    # Wrong purchase, with no options selected.
    ["search[travel tumbler]", "click[b08tumblr2]", "click[buy now]"],
    # Timeouts on a product page, on search results, on a details page and on the search page.
    ["search[mug]", "click[b07mugblu1]", "click[white]", "click[description]", "click[< prev]"],
    ["search[mug]", "click[b07mugblu1]", "click[white]", "click[< prev]", "click[not on this page]"],
    ["search[mug]", "click[b09enamel3]", "look around", "look around", "click[features]"],
    ["search[mug]", "click[b07mugblu1]", "click[blue]", "look around", "click[back to search]"],
]
MUG_TITLE = "Stoneware Coffee Mug, 12 oz Ceramic Cup with Handle"
OUTCOMES = [
    f"The purchased product was: {MUG_TITLE}.\n"
    "Selected color: blue.\nSelected size: 12 ounce.\nDisplayed price: $15.99.",
    "The purchased product was: Stainless Steel Travel Tumbler, 20 oz.\n"
    "No product options were selected.\nDisplayed price: $24.5 to $29.99.",
    f"No purchase was completed.\nThe final page was the product page for: {MUG_TITLE}.\n"
    "Selected color: white.\nDisplayed price: $15.99.",
    "No purchase was completed.\nThe final page was a list of search results showing:\n"
    f"- {MUG_TITLE} (displayed price $15.99)\n"
    "- Stainless Steel Travel Tumbler, 20 oz (displayed price $24.5 to $29.99)\n"
    "- Enamel Camping Mug (displayed price $100.0)",
    "No purchase was completed.\nThe final page was the details page for: Enamel Camping Mug.\n"
    "No product options were selected.\nDisplayed price: $100.0.",
    "No purchase was completed.\nThe final page was the store's search page, with no product open.",
]
LENGTHS = [5, 3, 5, 5, 5, 5]


def item(asin, title, pricing, options, attributes):
    return {
        "asin": asin, "name": title, "pricing": pricing, "category": "kitchen", "query": "mug",
        "product_category": "SENTINELCATEGORY", "full_description": "Holds hot drinks.",
        "small_description": ["Sturdy"], "images": ["image.jpg"],
        "customization_options": {k: [{"value": v} for v in values] for k, values in options.items()},
        "attributes": attributes,
    }


ITEMS = [
    item(MUG, MUG_TITLE, "$15.99", {"Color": ["Blue", "White"], "Size": ["12 Ounce", "16 Ounce"]}, ["dishwasher safe"]),
    item(TUMBLER, "Stainless Steel Travel Tumbler, 20 oz", "$24.50$29.99", {"Color": ["Black"]}, ["dishwasher safe"]),
    # A title that names its own ASIN would spell out the click action.
    item(CAMPING, f"Enamel Camping Mug {CAMPING}", "", {}, ["enamel"]),
]


@pytest.fixture(scope="module")
def make_env(tmp_path_factory):
    """Build real WebAgentTextEnv instances on a three-product catalogue."""
    files = tmp_path_factory.mktemp("webshop")
    attributes = {i["asin"]: {"attributes": i["attributes"], "instruction": None, "instruction_attributes": None}
                  for i in ITEMS}
    for name, value in (("items", ITEMS), ("attributes", attributes), ("human", {})):
        (files / f"{name}.json").write_text(json.dumps(value))

    class Searcher:
        def search(self, keywords, k):
            return [SimpleNamespace(docid=i["asin"]) for i in ITEMS]

        def doc(self, docid):
            return SimpleNamespace(raw=lambda: json.dumps({"id": docid}))

    with pytest.MonkeyPatch.context() as imports:
        def stub(name, **attributes):
            module = ModuleType(name)
            module.__dict__.update(attributes)
            imports.setitem(sys.modules, name, module)

        # The simulator keeps its references, so the stand-ins are only needed while it loads.
        imports.syspath_prepend(str(WEBSHOP))
        for name in ("cleantext", "pyserini", "pyserini.search"):
            stub(name)
        stub("rank_bm25", BM25Okapi=None)
        stub("rich", print=lambda *args: None)
        stub("pyserini.search.lucene", LuceneSearcher=None)
        stub("thefuzz", fuzz=SimpleNamespace(token_set_ratio=lambda a, b: 100 * (str(a) in str(b) or str(b) in str(a))))
        stub("spacy", load=lambda name: lambda text: [SimpleNamespace(text=t, pos_="NOUN") for t in text.split()])
        engine = importlib.import_module("web_agent_site.engine.engine")
        # Load the module by path. Its package __init__ also imports a Selenium environment.
        spec = importlib.util.spec_from_file_location(
            "webshop_text_env", WEBSHOP / "web_agent_site/envs/web_agent_text_env.py")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
    for name in [name for name in sys.modules if name.startswith("web_agent_site")]:
        del sys.modules[name]

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(engine, "HUMAN_ATTR_PATH", str(files / "human.json"))
        patch.setattr(module, "init_search_engine", lambda **kwargs: Searcher())

        def build():
            server = module.SimServer(0, "http://127.0.0.1:3000", str(files / "items.json"), str(files / "attributes.json"))
            server.goals = [{
                "asin": "SENTINELGOALASIN", "query": "mug", "category": "kitchen", "name": f"SENTINELTARGET {MUG_TITLE}",
                "product_category": "SENTINELCATEGORY", "attributes": ["dishwasher safe"], "price_upper": 20.0,
                "goal_options": ["blue"], "instruction_text": GOAL, "weight": 1,
            }]
            server.cum_weights = [0, 1]
            server.product_prices[TUMBLER] = HIDDEN_PRICE
            return module.WebAgentTextEnv(observation_mode="text", server=server)

        yield build


class ActorTokenizer(Tokenizer):
    def batch_decode(self, responses, **kwargs):
        return [bytes(row[row != 0].tolist()).decode() for row in responses]


def respond(action):
    return f"<think>THOUGHT</think><action>{action}</action>"


def run(make_env, template, history_length=2, estimator="relace", **data):
    """Roll out ACTIONS and return the trainer, its flattened batch and the step infos."""
    from omegaconf import OmegaConf
    from agent_system.environments.env_manager import WebshopEnvironmentManager
    from agent_system.environments.env_package.webshop import webshop_projection
    from agent_system.environments.env_package.webshop.envs import WebshopWorker
    from agent_system.multi_turn_rollout import TrajectoryCollector
    from verl import DataProto
    from verl.trainer.ppo.ray_trainer import RayPPOTrainer

    n, steps = len(ACTIONS), max(map(len, ACTIONS))
    config = OmegaConf.create({
        "env": {"max_steps": steps, "history_length": history_length, "rollout": {"n": n}},
        "algorithm": {"adv_estimator": estimator, "relace": {"hindsight_template": template}},
        "actor_rollout_ref": {"rollout": {"log_prob_micro_batch_size_per_gpu": 4}},
        "data": {"max_prompt_length": 9000, "max_response_length": RESPONSE_LENGTH, "truncation": "error", **data},
    })
    workers = []
    for _ in range(n):
        worker = WebshopWorker.__new__(WebshopWorker)  # Skip only the gym registry lookup.
        worker.env = make_env()
        workers.append(worker)

    class Envs:
        infos = []

        def reset(self):
            return map(list, zip(*(worker.reset(0) for worker in workers)))

        def step(self, actions):
            results = [list(column) for column in zip(*(w.step(a) for w, a in zip(workers, actions)))]
            self.infos.append(results[3])
            return results

    class Actor:
        world_size, turn = 1, 0

        def generate_sequences(self, data):
            # Finished environments keep running on a new goal, as in training.
            texts = [respond(a[self.turn] if self.turn < len(a) else "search[inactivesentinel]") for a in ACTIONS]
            self.turn += 1
            data.batch["responses"] = torch.tensor([list(t.encode().ljust(RESPONSE_LENGTH, b"\0")) for t in texts])
            return data

    envs = Envs()
    collector = TrajectoryCollector(config, ActorTokenizer())
    gen_batch = DataProto.from_dict(
        tensors={"input_ids": torch.ones(n, 1)}, non_tensors={"raw_prompt": [""] * n, "data_source": ["text"] * n})
    manager = WebshopEnvironmentManager(envs, webshop_projection, config)
    rollout = collector.vanilla_multi_turn_loop(gen_batch, Actor(), manager)
    batch = collector.gather_rollout_data(*rollout)
    batch.batch["response_mask"] = batch.batch["responses"].ne(0).float()
    batch.batch["old_log_probs"] = -torch.ones_like(batch.batch["response_mask"])
    batch.batch["position_ids"] = torch.zeros(len(batch), 1)

    trainer = RayPPOTrainer.__new__(RayPPOTrainer)
    trainer.config, trainer.tokenizer = config, ActorTokenizer()
    # Rows are grouped by trajectory in input order.
    trajectory = [list(rollout[4]).index(uid) for uid in batch.non_tensor_batch["traj_uid"]]
    return SimpleNamespace(trainer=trainer, batch=batch, infos=envs.infos, trajectory=trajectory, rewards=rollout[1])


def score(result):
    """Run production scoring. Return MCQ prompt pairs and full-response prompts as sent to the actor."""
    from verl import DataProto

    probed, full = [], []

    class Worker:
        world_size = 1

        def compute_log_prob(self, data):
            decoded = [bytes(ids[mask.bool()].tolist()).decode()
                       for ids, mask in zip(data.batch["input_ids"], data.batch["attention_mask"])]
            if data.meta_info.get("relace_probe"):
                probed.extend(decoded)
                return DataProto.from_dict({"probe_scores": torch.where(data.batch["probe_label_ids"] < 0, -torch.inf, 0.)})
            full.extend(decoded)
            return DataProto.from_dict({"old_log_probs": -2 * torch.ones_like(data.batch["responses"]).float()})

    result.trainer.actor_rollout_wg = Worker()
    result.trainer._score_relace_actions(result.batch)
    return list(zip(probed[::2], probed[1::2])), full


@pytest.fixture(scope="module", params=[2, 0], ids=["history", "no_history"])
def runs(request, make_env):
    """The same trajectories scored under both outcome templates."""
    results = {}
    for template in OUTCOME_TEMPLATES:
        result = run(make_env, template, history_length=request.param)
        result.pairs, result.full = score(result)
        results[template] = result
    return SimpleNamespace(history_length=request.param, **results)


def assert_clean(text):
    """No prohibited information in text that hindsight scoring adds."""
    lowered = text.lower()
    for banned in ("click[", "search[", "buy now", "back to search", "next >", "< prev", "querysentinel", "inactivesentinel",
                   "sentinel", GOAL, "score", "reward", "success", "won", "fail", "correct", "0.333", str(HIDDEN_PRICE),
                   "thank you", "your code", "thought", "observation", "admissible", "step", "your task",
                   MUG, TUMBLER, CAMPING):
        assert str(banned).lower() not in lowered, banned


def test_every_active_row_gets_its_own_clean_outcome(runs):
    for template in OUTCOME_TEMPLATES:
        result = getattr(runs, template)
        assert result.rewards.tolist() == [10, 0, 0, 0, 0, 0]
        expected = [i for i, length in enumerate(LENGTHS) for _ in range(length)]
        assert result.trajectory == expected
        assert result.batch.non_tensor_batch["final_obs"].tolist() == [OUTCOMES[i] for i in expected]
    for outcome in OUTCOMES:
        assert_clean(outcome)
        assert ("No purchase was completed." in outcome) != ("purchased product" in outcome)


def test_outcome_is_an_allowlisted_copy_taken_before_reset(make_env):
    env = make_env()
    env.reset(session=0)
    for action in ACTIONS[0][:-1]:
        _, _, _, info = env.step(action)
    page, session = info["outcome"], env.session
    assert page["page"] == "product"
    observation, reward, done, info = env.step("click[buy now]")
    assert done and reward == 1.0 and "Your score" in observation

    # The environment already moved on to a fresh session with nothing selected.
    assert env.session != session
    assert env.server.user_sessions[env.session]["asin"] is None
    assert info["outcome"] == {
        "page": "purchase", "title": MUG_TITLE, "price": "$15.99", "options": {"color": "blue", "size": "12 ounce"}}
    assert list(info["outcome"]["options"]) == ["color", "size"]
    assert list(env.server.user_sessions[session]["options"]) == ["size", "color"]  # Click order stays private.

    # Later changes to the session or catalogue cannot reach the copy.
    env.server.user_sessions[session]["options"]["color"] = "changed"
    assert info["outcome"]["options"]["color"] == page["options"]["color"] == "blue"
    assert info["probe_menu"]["executed"] == "click[buy now]"
    assert {"click[blue]", "click[white]", "click[buy now]"} <= set(info["probe_menu"]["candidates"])


def test_infos_hold_no_menu_for_unprobed_actions(runs):
    infos = runs.webshop_goal_plus_state.infos
    assert "probe_menu" not in infos[0][0]  # A search.
    assert infos[1][0]["probe_menu"]["executed"] == "click[b07mugblu1]"
    assert all(set(info["outcome"]) <= {"page", "title", "price", "options", "listed"} for step in infos for info in step)


def test_action_scoring_adds_only_the_outcome(runs):
    keep, replace = runs.webshop_goal_plus_state, runs.webshop_state_only
    metadata = keep.batch.non_tensor_batch
    rows = [row for row, menu in enumerate(metadata["probe_menu"]) if menu]
    assert len(rows) == len(keep.pairs) == len(replace.pairs) == 18  # Clicks on the page.
    for row, (original, hindsight), (original_b, relabeled) in zip(rows, keep.pairs, replace.pairs, strict=True):
        outcome = OUTCOMES[keep.trajectory[row]]
        section = f"\n\n{HEADER}{outcome}"
        menu = list(dict.fromkeys(metadata["probe_menu"][row]["candidates"]))
        reference = probes.probe_prompts(GOAL, metadata["probe_history"][row], metadata["anchor_obs"][row], menu, "x", "webshop")

        # The original side is the one every template uses, and both arms share it.
        assert original == original_b == reference[0] + "\nassistant>"
        # Removing the outcome restores the original exactly, so the history,
        # observation, menu order, labels and question are untouched.
        assert hindsight.count(section) == 1 and hindsight.replace(section, "") == original
        assert hindsight.startswith(f"Task:\n{GOAL}{section}\n\nHistory:\n")
        assert hindsight.count(GOAL) == original.count(GOAL) == 1

        # The control swaps the goal for the same outcome and changes nothing else.
        assert relabeled == original.replace(GOAL, probes.GOALS["webshop"] + outcome)
        assert GOAL not in relabeled and HEADER not in relabeled


def test_full_response_scoring_adds_only_the_outcome(runs):
    keep, replace = runs.webshop_goal_plus_state, runs.webshop_state_only
    metadata = keep.batch.non_tensor_batch
    rows = [row for row, menu in enumerate(metadata["probe_menu"]) if not menu]
    assert len(rows) == len(keep.full) == len(replace.full) == 10  # Searches and invalid actions.
    searches = 0
    for row, hindsight, relabeled in zip(rows, keep.full, replace.full, strict=True):
        outcome = OUTCOMES[keep.trajectory[row]]
        prompt, response = metadata["prompt_text"][row], metadata["text_actions"][row]
        searches += "<action>search[" in response
        section = f"\n\n{HEADER}{outcome}\n"
        # Same sampled response, with the outcome in the user turn before it.
        assert hindsight.endswith("\nassistant>" + response) and relabeled.endswith("\nassistant>" + response)
        assert hindsight.replace(section, "") == prompt + response
        assert hindsight.count(section) == 1 and hindsight.count(GOAL) == 1
        assert hindsight.index(GOAL) < hindsight.index(HEADER) < hindsight.index("Now it's your turn")

        # The control matches what the existing relabeling does with the same outcome.
        existing = keep.trainer._format_relace_hindsight_prompt(prompt, outcome, "webshop")
        assert relabeled == existing + response
        assert GOAL not in relabeled
    assert searches == len(ACTIONS)


def test_future_steps_never_reach_the_hindsight_prompt(runs):
    result = runs.webshop_goal_plus_state
    metadata = result.batch.non_tensor_batch
    history = metadata["probe_history"].tolist()
    pairs, full = iter(result.pairs), iter(result.full)
    for row, menu in enumerate(metadata["probe_menu"]):
        prompt = metadata["prompt_text"][row] + metadata["text_actions"][row]
        original, hindsight = next(pairs) if menu else (prompt, next(full))
        for action in ACTIONS[result.trajectory[row]]:
            assert hindsight.count(action) == original.count(action)
        assert "inactivesentinel" not in hindsight and "Your score" not in hindsight
        # Past actions in the context are legitimate and stay.
        assert history[row] in hindsight
    assert any("click[" in h for h in history) == bool(runs.history_length)


def test_rollout_is_identical_across_templates(make_env, runs):
    baseline = run(make_env, "webshop", history_length=runs.history_length)
    for template in OUTCOME_TEMPLATES:
        result = getattr(runs, template)
        for key in ("prompt_text", "text_actions", "anchor_obs", "probe_menu", "probe_history", "rewards", "t", "next_obs"):
            assert result.batch.non_tensor_batch[key].tolist() == baseline.batch.non_tensor_batch[key].tolist()
    # The existing template still targets the rendered terminal prompt.
    final = baseline.batch.non_tensor_batch["final_obs"]
    assert "Your task is to: " in final[0] and "Your score" in final[0]


@pytest.mark.parametrize("template", OUTCOME_TEMPLATES)
def test_relace_old_scores_every_response_with_the_clean_outcome(make_env, template):
    result = run(make_env, template, estimator="relace_old")
    pairs, full = score(result)
    assert not pairs and len(full) == sum(LENGTHS)
    for row, prompt in enumerate(full):
        assert OUTCOMES[result.trajectory[row]] in prompt
        assert prompt.count(GOAL) == (template == "webshop_goal_plus_state")
    assert "relace_original_probability" not in result.batch.batch


@pytest.mark.parametrize("truncation", ["error", "left", "right", "middle"])
@pytest.mark.parametrize("template", OUTCOME_TEMPLATES)
def test_overlong_outcome_never_truncates_the_instruction(make_env, capsys, template, truncation):
    result = run(make_env, template)
    prompts = result.batch.non_tensor_batch["prompt_text"]
    # Room for the longest original prompt and nothing more.
    limit = max(len(prompt.encode()) for prompt in prompts)
    longest = [row for row, prompt in enumerate(prompts) if len(prompt.encode()) == limit]
    result.trainer.config.data.update(max_prompt_length=limit, truncation=truncation)
    result.batch.non_tensor_batch["probe_menu"] = np.array([None] * len(prompts), dtype=object)  # All full-response.
    pairs, full = score(result)
    assert not pairs
    for row, scored in enumerate(full):
        prompt, response = prompts[row], result.batch.non_tensor_batch["text_actions"][row]
        if scored == prompt + response:
            continue  # Neutral: identical prompts on both sides of the ratio.
        assert OUTCOMES[result.trajectory[row]] in scored and scored.endswith(response)
        assert scored.count(GOAL) == (template == "webshop_goal_plus_state")
    assert all(full[row] == prompts[row] + result.batch.non_tensor_batch["text_actions"][row] for row in longest)
    assert "get a neutral ratio" in capsys.readouterr().out


def test_multiline_tasks_and_repeated_queries_are_handled_exactly():
    from verl.trainer.ppo.ray_trainer import RayPPOTrainer

    task = r"i need a mug" + "\n" + r"with \1 \g<3> handles"
    prompt = f"Your task is to: {task}.\nHistory [Action 1: 'search[{task}]']\nassistant>"
    keep, replace = (RayPPOTrainer._format_relace_hindsight_prompt(prompt, "STATE", t, task=task) for t in OUTCOME_TEMPLATES)
    past = f"\nHistory [Action 1: 'search[{task}]']\nassistant>"
    assert keep == f"Your task is to: {task}.\n\n{HEADER}STATE\n{past}"
    assert replace == f"Your task is to: {probes.GOALS['webshop']}STATE{past}"


@pytest.mark.parametrize("template", OUTCOME_TEMPLATES)
@pytest.mark.parametrize("prompt,task,outcome", [("Your task is to: a.\n", "b", "z"), ("Your task is to: a.\n", "", "z"),
                                                 ("Your task is to: a.\n", "a", "")])
def test_missing_inputs_raise_instead_of_scoring_the_wrong_prompt(template, prompt, task, outcome):
    from verl.trainer.ppo.ray_trainer import RayPPOTrainer

    with pytest.raises(ValueError, match=template):
        RayPPOTrainer._format_relace_hindsight_prompt(prompt, outcome, template, task=task)
    with pytest.raises(ValueError, match="recorded by the WebShop environment"):
        describe_outcome(None)


def test_existing_templates_are_unchanged():
    from verl.trainer.ppo.ray_trainer import RayPPOTrainer

    target = "Navigate the website to reach the following exact target page state:\n[Target Page]: "
    observation = "Navigate the environment to reach the following exact observation:\n[Observation]: "
    assert probes.GOALS == {"webshop": target, "alfworld": observation}
    body = ("\n\nHistory:\nh\n\nCurrent observation:\no\n\nAvailable actions:\n(A) x\n(B) y"
            "\n\nWhich action would you take? Answer only with its label.")
    prompt = "Your task is to: g.\nrest<|im_start|>assistant\n"
    for template, action, full in [
        ("webshop", f"Task:\n{target}z{body}", f"Your task is to: {target}z\nrest<|im_start|>assistant\n"),
        ("alfworld", f"Task:\n{observation}z{body}", f"Your task is to: {observation}z\nrest<|im_start|>assistant\n"),
        ("webshop_result", f"Task:\ng{body}\nRESULT: z\n", "Your task is to: g.\nrest\nRESULT: z\n<|im_start|>assistant\n"),
    ]:
        assert probes.probe_prompts("g", "h", "o", ["x", "y"], "z", template) == (f"Task:\ng{body}", action)
        assert RayPPOTrainer._format_relace_hindsight_prompt(prompt, "z", template, task="g") == full
