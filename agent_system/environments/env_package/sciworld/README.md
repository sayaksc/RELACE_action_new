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

Every environment starts its own JVM and uses 300-400 MB of RAM. The default batch (16 tasks x 8 rollouts + 128
validation environments) needs 256 JVMs, about 100 GB. Reduce `data.val_batch_size` if that is too much.

## Settings

| Setting | Default | Meaning |
|---|---|---|
| `env.max_steps` | 30 in the launchers | Policy steps per episode, also passed to the simulator as its move limit |
| `env.history_length` | 2 | Previous observations and actions in the prompt |
| `env.sciworld.split` | `L0` | See below |
| `env.sciworld.simplifications_preset` | `easy` | Teleporting, open doors, self-watering pots, no electrical actions |

Training groups are sampled from the training pool, validation episodes from the validation pool. The pools share no variation.

| Split | Training | Validation |
|---|---|---|
| `L0` | 3322 variations of 29 tasks | 1661 dev variations of the same tasks |
| `L1` | same as `L0` | 1684 test variations of the same tasks |
| `L2` | 2242 variations of 19 tasks | 549 test variations of 10 other tasks |

## Rewards and success

An episode ends when the simulator finishes it or after `env.max_steps` policy steps. With the raw ScienceWorld score
(up to 100, or -100 after an irreversible mistake):

- reward = `max(0, min(1, raw_score / 100))` on the last step, 0 on every other step;
- success = the episode ended and `raw_score == 100`.

Partial credit is therefore never a success, unlike BEACON's `score > 0` criterion
([issue 8](https://github.com/ZJU-REAL/BEACON/issues/8)). Some tasks start with a score above 0 (up to 50 for the lifespan
tasks), so an idle episode can earn a small reward.

| Metric | Meaning |
|---|---|
| `success_rate` | Strict success, used by the success masks |
| `sciworld_task_reward (not success_rate)` | Mean terminal reward |
| `sciworld_eval_score (not success_rate)` | Mean of the last nonnegative raw score, 0-100 |
| `sciworld_episode_length (not success_rate)` | Mean number of policy steps |
| `sciworld_legacy_success_rate` | BEACON's criterion (finished by the simulator with a positive score), for comparison only |

## Observations and actions

The prompt contains the task, the last response of the simulator, the inventory, the action templates and the visible
objects, as in BEACON plus the inventory. It does not contain the list of valid commands, the score or a reference
solution. States are grouped by the room description and the inventory.

Commands are lower-cased and stripped. An invalid command goes to the simulator, which rejects it; nothing is substituted.
