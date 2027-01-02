# ScienceWorld

Text-based science tasks from [ScienceWorld](https://github.com/allenai/ScienceWorld), selected with `env.env_name=sciworld`.
The prompt, worker layout, variation splits and default environment rewards are adapted from
[BEACON](https://github.com/ZJU-REAL/BEACON) (commit `c88af45`, Apache-2.0). RELACE uses its own credit assignment.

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
| `env.sciworld.reward_mode` | `beacon` | Also supports `strict_milestones` and `binary` |
| `env.sciworld.simplifications_preset` | `easy` | Teleporting, open doors, self-watering pots, no electrical actions |

## Fixed evaluation

```bash
bash examples/relace_trainer/run_sciworld.sh trainer.total_training_steps=180
```

The launcher evaluates greedily before training, every five training steps and at the last step.
The last step also runs the held-out test once. For 180 steps this gives 37 validation passes and one test pass.
Training samples 16 variations at random per iteration with 8 rollouts each. Dynamic sampling is off by default.
Use `episode/success_rate` for every training update and `val/success_rate` for the fixed validation curve.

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
The `text/test_score` metric under both prefixes averages the sum of environment rewards once per episode.
It can exceed 1. Use `success_rate` for the fraction solved.
An episode that takes 30 actions has the same weight as one that takes a single action.

## Rewards and success

An episode ends when the simulator finishes it or after `env.max_steps` policy steps.
Strict success, the no-harm mask and the graph success marker require a final raw score of 100 in every mode.
Select a mode with a Hydra override such as `env.sciworld.reward_mode=strict_milestones`.

| Mode | Progress per action | Completion bonus |
|---|---|---|
| `beacon` | +1 whenever the score increases, using zero as the first baseline | +10 if the simulator reports done with a positive score |
| `strict_milestones` | +1 whenever the score increases, using the reset score as the first baseline | +10 for strict success |
| `binary` | 0 | +1 for strict success |

Progress and completion can both pay on the same step. A score increase from 5 to 72 earns the same
progress reward as one from 5 to 6. Earlier rewards survive a later failure. Reset and padding earn zero.
The [BEACON rule](https://github.com/ZJU-REAL/BEACON/blob/main/agent_system/environments/env_package/sciworld/envs.py#L72-L100)
can give +10 for a simulator timeout after repeated `wait` actions, even with a partial score.
Reaching the policy limit alone does not trigger that bonus.

RELACE uses the undiscounted episode total for its macro advantage. For local credit it works backward
within each trajectory, starting from `G_{T+1} = 0`, with `G_t = r_t + gamma * G_{t+1}`.
It computes `Q_t = rho_t * G_t` before state grouping. For example, rewards `[1, 0, 11]` at gamma 0.95
give `G = [10.9275, 10.45, 11]`. The ScienceWorld launcher defaults to gamma 0.95 and smoothing off.

| Metric | Meaning |
|---|---|
| `success_rate` | Strict success, used by the success masks |
| `sciworld_task_reward (not success_rate)` | Mean undiscounted episode return |
| `sciworld_eval_score (not success_rate)` | Mean of the last nonnegative raw score, 0-100 |
| `sciworld_episode_length (not success_rate)` | Mean number of policy steps |
| `sciworld_legacy_success_rate` | BEACON's criterion (finished by the simulator with a positive score), for comparison only |

## Observations and actions

The prompt contains the task, the last response of the simulator, the inventory, the action templates and the visible
objects, as in BEACON plus the inventory. It does not contain the list of valid commands, the score or a reference
solution. States are grouped by the room description and the inventory.

Commands are lower-cased and stripped. An invalid command goes to the simulator, which rejects it; nothing is substituted.
