# ScienceWorld

Text-based science tasks from [ScienceWorld](https://github.com/allenai/ScienceWorld), selected with `env.env_name=sciworld`.
The prompt, the worker layout and the variation splits are adapted from
[BEACON](https://github.com/ZJU-REAL/BEACON) (commit `c88af45`, Apache-2.0). BEACON's milestone rewards and its credit
assignment are not included.

## Installation

```bash
pip install scienceworld==1.2.3          # bundles the simulator JAR, installs py4j
conda install -c conda-forge openjdk=11  # any Java 8 or newer; found through JAVA_HOME or PATH
```

Neither is needed for the other environments. BEACON does not pin a version. 1.2.3 is the newest release on PyPI; version
1.3.0 exists only on GitHub. It orders objects deterministically and rewords some door commands, so results from the two
versions should not be mixed.

Every environment starts its own JVM and uses 300-400 MB of RAM. The default batch (16 tasks × 8 rollouts + 116
evaluation environments) needs 244 JVMs. Set `VAL_BATCH_SIZE=32` to use fewer evaluation workers. They process
the same 116 episodes in batches of 32, 32, 32 and 20 and serve both validation and testing.

## Settings

| Setting | Default | Meaning |
|---|---|---|
| `env.max_steps` | 30 in the launchers | Policy steps per episode, also passed to the simulator as its move limit |
| `env.history_length` | 2 | Previous observations and actions in the prompt |
| `env.sciworld.split` | `L0` | See below |
| `env.sciworld.eval_per_task` | 4 | Episodes per task type for validation and testing |
| `env.sciworld.eval_seed` | 0 | Fixes the evaluation IDs independently of the training seed |
| `env.sciworld.simplifications_preset` | `easy` | Teleporting, open doors, self-watering pots, no electrical actions |

## Fixed evaluation

```bash
bash examples/relace_trainer/run_sciworld.sh trainer.total_training_steps=180
```

The launcher evaluates greedily before training, every five training steps and at the last step.
The last step also runs the held-out test once. For 180 steps this gives 37 validation passes and one test pass.
Training still samples 16 variations at random per iteration with 8 rollouts each.

| Split | Training pool | Validation every 5 steps | Final test |
|---|---|---|---|
| `L0` or `L1` | 3,322 variations of 29 tasks | 116 episodes from 1,661 L0 dev variations | 116 episodes from 1,684 L1 test variations |
| `L2` | 2,242 variations of 19 tasks | 76 episodes from those tasks' L0 dev pool | 40 episodes from 549 L2 test variations of 10 held-out tasks |

Each run saves the ordered `[task, variation]` pairs under `val` and `test` in
`<output directory>/sciworld_eval.json`. Selection uses all available variations of a task before repeating any.
For the 29-task validation set, task 12 has three dev variations and task 13 has two. These account for
three repeated slots, so 116 validation episodes cover 113 distinct variations. All 116 final test variations
are distinct. Repetitions give each task equal weight and do not add independent evidence.

The trainer reports metrics under `val/` and `test/`. Use `sciworld_macro_success_rate` and
`sciworld_macro_score` for the means across task types, and `sciworld/task_<id>/success_rate` and
`sciworld/task_<id>/score` for each task. The counts `sciworld_episodes` and `sciworld_unique_variations`
include only simulator episodes, excluding any padding for parallel generation.
The `text/test_score` metric under both prefixes averages the binary terminal reward once per episode, so it equals the success rate.
An episode that takes 30 actions has the same weight as one that takes a single action.

## Rewards and success

An episode ends when the simulator finishes it or after `env.max_steps` policy steps.
The environment gives **1** on the final step if `raw_score == 100` and **0** otherwise.
All intermediate steps, failures and partial-score timeouts earn zero. This applies to training, validation and testing.

Raw scores remain available for monitoring progress. The legacy metric follows BEACON's
[positive-score criterion](https://github.com/ZJU-REAL/BEACON/issues/8) for comparison only.

| Metric | Meaning |
|---|---|
| `success_rate` | Strict success, used by the success masks |
| `sciworld_task_reward (not success_rate)` | Mean binary reward, equal to the success rate. The metric name is retained for existing dashboards. |
| `sciworld_eval_score (not success_rate)` | Mean of the last nonnegative raw score, 0-100 |
| `sciworld_episode_length (not success_rate)` | Mean number of policy steps |
| `sciworld_legacy_success_rate` | BEACON's criterion (finished by the simulator with a positive score), for comparison only |

## Observations and actions

The prompt contains the task, the last response of the simulator, the inventory, the action templates and the visible
objects, as in BEACON plus the inventory. It does not contain the list of valid commands, the score or a reference
solution. States are grouped by the room description and the inventory.

Commands are lower-cased and stripped. An invalid command goes to the simulator, which rejects it; nothing is substituted.
