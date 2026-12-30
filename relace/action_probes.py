"""Matched multiple-choice requests for RELACE's pre-update actor."""

from dataclasses import dataclass

import torch
from torch.nn.utils.rnn import pad_sequence

from relace.webshop_outcome import OUTCOME_TEMPLATES


GOALS = {
    "webshop": "Navigate the website to reach the following exact target page state:\n[Target Page]: ",
    "alfworld": "Navigate the environment to reach the following exact observation:\n[Observation]: ",
}


def choice_label(index):
    label = ""
    index += 1
    while index:
        index, digit = divmod(index - 1, 26)
        label = chr(ord("A") + digit) + label
    return label


def hindsight_goal(task, final_obs, template):
    """The goal field of a hindsight prompt, shared by action and full-response scoring."""
    if template == "webshop_goal_plus_state":
        return f"{task}\n\nObserved final state:\n{final_obs}"
    if template == "webshop_state_only":
        template = "webshop"
    return GOALS[template] + final_obs


def probe_prompts(task, history, observation, candidates, final_obs, template):
    if template == "alfworld":
        # The reset observation embeds the task, including when recalled in history.
        # Represent that field once so relabeling also works on the first step.
        task_field = f"Your task is to: {task}"
        observation = observation.replace(task_field, "").rstrip()
        history = history.replace(task_field, "")
    menu = "\n".join(f"({choice_label(i)}) {action}" for i, action in enumerate(candidates))
    body = (f"\n\nHistory:\n{history}\n\nCurrent observation:\n{observation}"
            f"\n\nAvailable actions:\n{menu}\n\nWhich action would you take? Answer only with its label.")
    original = f"Task:\n{task}{body}"
    if template == "webshop_result":
        return original, original + f"\nRESULT: {final_obs}\n"
    return original, f"Task:\n{hindsight_goal(task, final_obs, template)}{body}"


@dataclass
class Request:
    prompt_ids: list
    # For a single-token menu, one ID per choice. Otherwise one label plus EOS.
    label_ids: list
    selected: int


def _encode_choices(tokenizer, content, labels, max_prompt, chat_kwargs):
    prompt = tokenizer.apply_chat_template(
        [{"role": "user", "content": content}], tokenize=False, add_generation_prompt=True, **chat_kwargs
    )
    def encode(text):
        return tokenizer.encode(text, add_special_tokens=False)

    ids = encode(prompt)
    if not ids or len(ids) > max_prompt:
        return None
    if len(labels) == 1:
        return ids, [], True
    continuations = []
    clean = True
    for label in labels:
        joint = encode(prompt + label)
        if joint[:len(ids)] == ids:
            suffix = joint[len(ids):]
        else:
            # Keep the actual prompt tokens fixed even if the joint tokenizer
            # merges across the boundary. Verify the separately encoded suffix.
            clean = False
            suffix = encode(label)
            decode_kwargs = {"skip_special_tokens": False, "clean_up_tokenization_spaces": False}
            if tokenizer.decode(ids + suffix, **decode_kwargs) != tokenizer.decode(ids, **decode_kwargs) + label:
                return None
        if not suffix or any(token in tokenizer.all_special_ids for token in suffix):
            return None
        clean &= len(suffix) == 1
        continuations.append(suffix)
    if len({tuple(seq) for seq in continuations}) != len(labels):
        return None
    return ids, continuations, clean


def probe_probabilities(metadata, probabilities, tokenizer, template, max_prompt, max_response, chat_kwargs, score):
    """Fill [rollout row, original/hindsight] at base temperature 1. NaN requests paired fallback."""
    keys = ("probe_menu", "probe_task", "probe_history", "anchor_obs", "final_obs")
    if any(key not in metadata for key in keys) or template not in (*GOALS, "webshop_result", *OUTCOME_TEMPLATES):
        return
    single, sequences = [], []
    single_rows, sequence_rows = [], []
    for row, (menu, task, history, obs, final) in enumerate(zip(*(metadata[key] for key in keys))):
        if not isinstance(menu, dict) or not all(isinstance(s, str) for s in (task, history, obs, final)):
            continue
        commands = menu.get("candidates")
        if not (task and obs and final) or not isinstance(commands, (list, tuple)):
            continue
        if not all(isinstance(cmd, str) and cmd.strip() for cmd in commands):
            continue
        candidates = list(dict.fromkeys(commands))
        if menu.get("executed") not in candidates:
            continue
        selected = candidates.index(menu["executed"])
        prompts = probe_prompts(task, history, obs, candidates, final, template)
        labels = [choice_label(i) for i in range(len(candidates))]
        try:
            pair = [_encode_choices(tokenizer, p, labels, max_prompt, chat_kwargs) for p in prompts]
        except ValueError:  # Tokenizer cannot represent this prompt or continuation.
            continue
        if None in pair:
            continue
        if len(candidates) == 1:
            probabilities[row] = 1.0
            continue
        if all(clean for _, _, clean in pair):
            for side, (ids, suffixes, _) in enumerate(pair):
                single.append(Request(ids, [s[0] for s in suffixes], selected))
                single_rows.append((row, side))
        elif tokenizer.eos_token_id is not None and all(
            len(s) + 1 <= max_response for _, suffixes, _ in pair for s in suffixes
        ):
            for side, (ids, suffixes, _) in enumerate(pair):
                sequence_rows.append((row, side, len(sequences), len(candidates), selected))
                sequences.extend(Request(ids, s + [tokenizer.eos_token_id], selected) for s in suffixes)

    if single:
        values = score(single, single_token=True)
        for location, value in zip(single_rows, values, strict=True):
            probabilities[location] = value
    if sequences:
        values = score(sequences, single_token=False)
        for row, side, start, count, selected in sequence_rows:
            scores = values[start:start + count]
            if scores.isfinite().all():
                probabilities[row, side] = scores.softmax(dim=0)[selected]


def score_requests(requests, single_token, pad_id, dispatch):
    """Dispatch one minibatch and reduce the actor output in request order."""
    prompts = [torch.tensor(r.prompt_ids).flip([0]) for r in requests]
    ids = pad_sequence(prompts, batch_first=True, padding_value=pad_id).flip([1])
    lengths = torch.tensor([len(p) for p in prompts])
    mask = torch.arange(ids.size(1)) >= (ids.size(1) - lengths[:, None])
    labels = [torch.tensor(r.label_ids) for r in requests]
    if single_token:
        label_ids = pad_sequence(labels, batch_first=True, padding_value=-1)
        tensors = {"probe_label_ids": label_ids}
    else:
        responses = pad_sequence(labels, batch_first=True, padding_value=pad_id)
        response_mask = torch.arange(responses.size(1)) < torch.tensor([len(s) for s in labels])[:, None]
        tensors = {"responses": responses}
        ids = torch.cat([ids, responses], dim=1)
        mask = torch.cat([mask, response_mask], dim=1)
    tensors.update(input_ids=ids, attention_mask=mask.long(), position_ids=(mask.long().cumsum(-1) - 1).clamp_min(0))
    scores = dispatch(tensors).float()
    if single_token:
        valid = label_ids >= 0
        finite = (scores.isfinite() | ~valid).all(dim=1)
        distribution = scores.masked_fill(~valid, -torch.inf).softmax(dim=1)
        return distribution[torch.arange(len(requests)), [r.selected for r in requests]].masked_fill(~finite, torch.nan)
    return scores.masked_fill(~response_mask, 0).sum(dim=1)
