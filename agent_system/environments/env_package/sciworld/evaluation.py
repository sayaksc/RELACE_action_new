"""Fixed ScienceWorld development and test episodes, independent of the training RNG."""

import json
from collections import defaultdict
from pathlib import Path

import numpy as np


def load_variations(split: str) -> dict:
    """Load the task and variation IDs for one ScienceWorld split."""
    if split not in ("L0", "L1", "L2"):
        raise ValueError(f"Unknown env.sciworld.split: {split!r}; use L0, L1 or L2")
    path = Path(__file__).with_name("variations_idx") / f"{split}_idx.json"
    return json.loads(path.read_text())


def _sample_per_task(pool, count, seed):
    by_task = defaultdict(list)
    for task, variation in pool:
        by_task[task].append(variation)

    episodes = []
    for task, variations in sorted(by_task.items()):
        # The same task gets the same IDs even if other tasks are held out (L2).
        rng = np.random.default_rng([seed, task])
        ids = rng.permutation(sorted(variations)).tolist()
        # Exhaust a small development pool before reusing any of its variations.
        episodes.extend((task, ids[i % len(ids)]) for i in range(count))
    return episodes


class SciWorldEvaluation:
    def __init__(self, split, per_task, seed):
        if per_task < 1:
            raise ValueError("env.sciworld.eval_per_task must be positive")
        dev = load_variations("L0")["test"]
        test = load_variations("L2" if split == "L2" else "L1")["test"]
        if split == "L2":
            held_out = {task for task, _ in test}
            dev = [pair for pair in dev if pair[0] not in held_out]
        self.episodes = {
            "val": _sample_per_task(dev, per_task, seed),
            "test": _sample_per_task(test, per_task, seed),
        }

    def save(self, directory):
        path = Path(directory).expanduser() / "sciworld_eval.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.episodes) + "\n")

    def batches(self, template, stage):
        """Reuse the launcher's placeholder rows, including for a short last batch."""
        episodes = self.episodes[stage]
        for start in range(0, len(episodes), len(template)):
            pairs = episodes[start:start + len(template)]
            batch = template[:len(pairs)]
            batch.non_tensor_batch["env_kwargs"] = np.asarray(pairs, dtype=object)
            yield batch

    def metrics(self, stage, batches):
        """Aggregate one terminal result per episode, regardless of batch or trajectory length."""
        episodes = self.episodes[stage]
        tasks = np.array([task for task, _ in episodes])
        values = {key: np.concatenate([batch[key] for batch in batches]) for key in batches[0]}
        if any(len(v) != len(episodes) for v in values.values()):
            raise ValueError(f"Incomplete ScienceWorld {stage} evaluation")
        metrics = {key: float(np.mean(v)) for key, v in values.items()}
        metrics["sciworld_episodes"] = len(episodes)
        metrics["sciworld_unique_variations"] = len(set(episodes))
        for name, key in (("success_rate", "success_rate"), ("score", "sciworld_eval_score (not success_rate)")):
            means = []
            for task in np.unique(tasks):
                mean = float(values[key][tasks == task].mean())
                metrics[f"sciworld/task_{task}/{name}"] = mean
                means.append(mean)
            metrics[f"sciworld_macro_{name}"] = float(np.mean(means))
        return metrics
