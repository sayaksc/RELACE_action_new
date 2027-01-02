# RELACE

**Retrospective Likelihood-based Action Credit Estimation for Long-Horizon Language Agents**

**Authors:** Sayak Chakrabarti ([sayaksc@gmail.com](mailto:sayaksc@gmail.com)) and Sathish Indurthi ([sathish.indurthi@gmail.com](mailto:sathish.indurthi@gmail.com)).

RELACE is a critic-free reinforcement-learning method for multi-turn language agents. It uses the observed outcome of a trajectory to reassess its executed actions, then combines this retrospective signal with comparisons between actions taken from matching environment states.

**This repository is modified from [Lang Feng and collaborators' verl-agent](https://github.com/langfengQ/verl-agent), which is built on [veRL](https://github.com/volcengine/verl).** We retain its agent-environment rollout infrastructure, PPO training components, and GiGPO grouping utilities, and add RELACE advantage estimation and hindsight scoring. Original copyright and license notices are preserved.

## Method

For each task, RELACE samples a group of trajectories. After termination:

1. The frozen behavior policy scores each executed action under its original context and an outcome-augmented context. The default `relace` uses matched multiple-choice probes when available and falls back to teacher forcing on the sampled response. `relace_old` always uses teacher forcing on the sampled response.
2. The ratio of the two likelihood scores is normalized within its trajectory and clipped.
3. This retrospective factor reweights the discounted task return. Optional adjacent-step smoothing stabilizes the resulting targets.
4. Weighted targets are compared within state-matched groups to form local advantages. A success-protecting mask suppresses negative local corrections on successful trajectories.
5. The local signal is added to the episode-level relative advantage for the policy update.

RELACE changes advantage-estimation targets; it does not require an auxiliary critic, a learned reward model, or extra autoregressive rollouts for credit scoring. Terminal outcomes are used only for training-time credit estimation.

The implementation is in [relace/core_relace.py](relace/core_relace.py), with hindsight scoring integrated into [ray_trainer.py](verl/trainer/ppo/ray_trainer.py).

## Results reported in the manuscript

The accompanying manuscript is titled *RELACE: Retrospective Likelihood-based Action Credit Estimation for Long-Horizon Language Agents*. Its Table 1 reports:

| Initial policy | ALFWorld success (%) | WebShop success (%) | WebShop score |
|---|---:|---:|---:|
| Qwen2.5-1.5B-Instruct | 96.35 ± 0.45 | 79.43 ± 2.74 | 90.90 ± 1.04 |
| Qwen2.5-7B-Instruct | 97.66 ± 0.78 | 82.29 ± 1.80 | 90.34 ± 0.80 |

These are manuscript results, not results produced by the repository's smoke tests. The release launchers use Appendix C's listed algorithm settings; reproducing the reported aggregates also requires the manuscript's evaluation and seed protocol.

## Installation

Training requires Linux, NVIDIA GPUs, a CUDA-compatible driver/toolkit, and Python 3.10 or newer. WebShop defaults to eight GPUs. ALFWorld uses the GPUs assigned in `CUDA_VISIBLE_DEVICES` or selects two idle GPUs on the shared host. The manuscript's timing experiment used eight H100 80 GB GPUs.

If you already have a working WebShop training environment, skip to [ALFWorld](#alfworld). For a new training environment, run the following from the repository root.

```bash
conda create -n relace python=3.10 -y
conda activate relace
python -m pip install --upgrade pip setuptools wheel
python -m pip install -r requirements.txt
python -m pip install flash-attn==2.7.4.post1 --no-build-isolation
python -m pip check
```

The requirements select vLLM 0.11.0 with PyTorch 2.8.0 and torchvision 0.23.0, following [vLLM's versioned CUDA requirements](https://github.com/vllm-project/vllm/blob/v0.11.0/requirements/cuda.txt), and Transformers 4.57.1. Build FlashAttention against this installed PyTorch/CUDA stack. The package and Python namespace remain `verl` for compatibility with the inherited framework.

### ALFWorld

The launcher prepares the text-based `alfworld/AlfredTWEnv` automatically. To prepare it without starting Ray or training, run

```bash
bash examples/relace_trainer/run_alfworld.sh --setup-only
```

Set `PYTHON_BIN` to select a training interpreter. By default the launcher uses `.venv/alfworld/bin/python` when available, then the active Python, with a fallback to the shared host's `dense_rl` Conda environment if the active Python lacks vLLM. To isolate new packages while sharing the active Conda environment's training stack, run `python -m venv --system-site-packages .venv/alfworld` once before setup.

Setup installs only missing ALFWorld dependencies in the selected interpreter. It checks `$ALFWORLD_DATA` (default `~/.cache/alfworld`) for trajectories and TextWorld games in the training, seen validation, and unseen validation splits. Existing files are preserved. A populated cache requires no downloads.

To choose specific GPUs, run

```bash
CUDA_VISIBLE_DEVICES=0,1 bash examples/relace_trainer/run_alfworld.sh
```

With no GPU assignment, ALFWorld selects the first `NUM_GPUS` devices with less than 512 MiB in use and stops if too few are available. Set `RAY_NUM_CPUS` to change the local Ray CPU count (default 80).

### WebShop

Install OpenJDK 11, then run the environment setup helper:

```bash
conda install -c conda-forge openjdk=11 -y
bash scripts/setup_webshop.sh
```

The helper installs WebShop-specific runtime dependencies, downloads the 1,000-product catalog and goal annotations, downloads the spaCy English model, and builds the Lucene search index. It preserves the training PyTorch/Transformers stack instead of installing the old vendored WebShop training requirements.

The supplied launcher uses `env.webshop.use_small=True`, matching the catalog prepared by this helper. Downloaded datasets and indexes are not included in the repository. Set `JAVA_HOME` to your Java 11 installation if Pyserini cannot locate the JVM.

#### Long WebShop runs with vLLM 0.8.5.post1

For the older Python 3.10 training stack, some vLLM wheels lose a reference to `None` on each CUDA mapping and unmapping call. Repeated sleep and wake cycles can abort the worker with `none_dealloc`. The following optional setup applies the [reference counting fix](https://github.com/vllm-project/vllm/pull/49950) to the allocator from that exact release. Run it once with the Conda Python that has vLLM 0.8.5.post1 installed.

```bash
python scripts/setup_webshop_vllm.py
CUDA_VISIBLE_DEVICES=0 .venv/webshop/bin/python scripts/check_vllm_cumem.py --gpu
```

The setup needs `patch`, a C++17 compiler, Python and CUDA headers, and the CUDA driver library. It verifies the source checksum and builds the allocator in a private vLLM copy under `.venv/webshop`. The [patch](scripts/vllm_0_8_5_post1_cumem.patch) also keeps callbacks and allocator owners alive through [pool teardown](https://docs.vllm.ai/en/stable/api/vllm/device_allocator/cumem/) and skips a second release of sleeping allocations. Other packages come from the base environment.

For an offline build, pass `--source /path/to/cumem_allocator.cpp` from the matching release. The GPU check uses the device you select and runs without a training job.

`run_webshop.sh` prefers this environment when present. An explicit `PYTHON_BIN` takes priority, so remove any assignment to the original interpreter in custom launchers or set `PYTHON_BIN="$PWD/.venv/webshop/bin/python"` from the repository root. Use a fresh experiment name and output directory to keep earlier results separate.

### ScienceWorld

```bash
python -m pip install scienceworld==1.2.3
conda install -c conda-forge openjdk=11 -y
```

Each environment runs its own JVM. The default profile needs about 100 GB of RAM for them.
ScienceWorld uses BEACON's score-increase and positive-terminal bonuses by default. Strict success still requires
a final score of 100. Set `env.sciworld.reward_mode=strict_milestones` to reserve the completion bonus for
full solves, or `env.sciworld.reward_mode=binary` to reproduce the earlier binary reward.
ScienceWorld validates on four fixed episodes per task before training and every five steps, then runs
a separate held-out test at the final step. The [ScienceWorld notes](agent_system/environments/env_package/sciworld/README.md)
describe the 113 distinct validation examples, 116 distinct test examples and how to reduce worker memory.

## Train RELACE

Run from the repository root after preparing the chosen environment:

```bash
# Qwen2.5-1.5B-Instruct
bash examples/relace_trainer/run_alfworld.sh
bash examples/relace_trainer/run_webshop.sh
bash examples/relace_trainer/run_sciworld.sh

# Qwen2.5-7B-Instruct
MODEL_PATH=Qwen/Qwen2.5-7B-Instruct bash examples/relace_trainer/run_alfworld.sh
MODEL_PATH=Qwen/Qwen2.5-7B-Instruct bash examples/relace_trainer/run_webshop.sh
```

Each launcher creates local placeholder Parquet rows under `data/relace/text/`. The environments provide the actual tasks at reset; no external dataset is downloaded to create these rows. Training logs and checkpoints are written to `outputs/<experiment-name>/`.

Useful environment-variable overrides:

```bash
MODEL_PATH=Qwen/Qwen2.5-1.5B-Instruct \
NUM_GPUS=8 SEED=1 \
OUTPUT_DIR="$PWD/outputs/relace_webshop_seed1" \
bash examples/relace_trainer/run_webshop.sh
```

Use `DATA_DIR`, `EXPERIMENT_NAME`, `TRAIN_BATCH_SIZE`, `VAL_BATCH_SIZE`, `GROUP_SIZE`, `PPO_MINI_BATCH_SIZE`, `PPO_MICRO_BATCH_SIZE`, and `GPU_MEMORY_UTILIZATION` to adjust storage and resource settings. If reducing GPU count, adjust batching and memory settings together.

Additional arguments are Hydra overrides and take precedence over the launch defaults:

```bash
bash examples/relace_trainer/run_webshop.sh \
  trainer.total_training_steps=200 \
  trainer.save_freq=25
```

To inspect the command without preparing data or starting training:

```bash
DRY_RUN=1 bash examples/relace_trainer/run_alfworld.sh
```

Runs log to Weights & Biases and the console by default. Set `WANDB_API_KEY`, keep your key in `~/.wandb_key`, or use a saved W&B login. Set `LOGGER=console` for a console-only launch.

### Dynamic sampling

Enable whole-group dynamic sampling as in GiGPO and GraphGPO with either launcher. It is off by default.

```bash
RELACE_DYNAMIC_SAMPLING=True bash examples/relace_trainer/run_webshop.sh
RELACE_DYNAMIC_SAMPLING=True RELACE_MAX_NUM_GEN_BATCHES=4 bash examples/relace_trainer/run_alfworld.sh
```

The [sampler](agent_system/dynamic_sampling.py) compares total environment rewards within each task before RELACE scores the actions. It keeps the entire group if any two returns differ. In ScienceWorld, two incomplete episodes can qualify by earning different milestone rewards. In the binary mode and the ALFWorld and WebShop text environments, a qualifying group contains both wins and losses. Equal returns give no episode-level contrast, though the local advantages can still differ.

Each attempt resets the full batch of environments. By default, it generates 16 groups of 8 trajectories. The sampler accumulates qualifying groups across attempts until it has at least 16. For example, if 10 groups qualify on the first attempt and 9 on the second, all 19 groups train together. If the sampler reaches the attempt limit, it adds the entire final batch, including all-success and all-failure groups. Validation always uses one ordinary pass.

`RELACE_DYNAMIC_SAMPLING` sets `algorithm.filter_groups.enable`. `RELACE_MAX_NUM_GEN_BATCHES` sets `algorithm.filter_groups.max_num_gen_batches` (default 10, including the first attempt). Dynamic sampling requires `GROUP_SIZE` of at least 2 and a positive attempt limit. Dynamic runs add `_dynamic` to the default experiment name to keep checkpoints separate. PPO clipping and RELACE scoring settings stay unchanged.

The trainer logs `sampling/num_gen_batches`, `sampling/generated_groups`, and `sampling/retained_groups`. The retained count is the sum of `sampling/mixed_reward_groups` and `sampling/fallback_groups` (equal-return groups from the final allowed attempt). Training reward and success metrics describe the selected trajectories.

## Configuration

The default estimator is `algorithm.adv_estimator=relace`. Select `algorithm.adv_estimator=relace_old` for the [original RELACE implementation](https://github.com/sayaksc/RELACE/tree/30b89ffb3a504144c47169656605e4fd0c7fa2dd). It computes length-normalized probabilities over the masked response tokens and uses `p_hindsight / (p_original + epsilon)` before trajectory normalization.

Set `ADV_ESTIMATOR` in either launcher to include the estimator in the default experiment name and output directory.

```bash
ADV_ESTIMATOR=relace_old bash examples/relace_trainer/run_alfworld.sh
ADV_ESTIMATOR=relace_old bash examples/relace_trainer/run_webshop.sh
```

Both estimators share `algorithm.relace` in [ppo_trainer.yaml](verl/trainer/config/ppo_trainer.yaml). The launchers set the following defaults from Appendix C:

| Setting | Default |
|---|---|
| Training tasks / rollouts per task | 16 / 8 |
| Validation batch size | 116 for ScienceWorld, 128 otherwise |
| Actor learning rate | `1e-6` |
| Actor KL coefficient | `0.01` |
| KL shaping of environment reward | Disabled |
| Discount `algorithm.relace.gamma` | `0.95` for ScienceWorld, `0.6` otherwise |
| Likelihood-score temperature `temp` | `1.0` |
| Retrospective clipping `clip_min`, `clip_max` | `0.8`, `1.2` |
| Local-advantage weight `omega` | `1.0` |
| Temporal smoothing `smooth`, `alpha` | Disabled for ScienceWorld, enabled with `0.5` otherwise |
| Success protection `no_harm` | Enabled |
| State similarity threshold | `0.95` |
| PPO mini-batch size | 64; 128 for WebShop 7B |
| Rollout / validation temperature | `1.0` / `0.4` (greedy validation for ScienceWorld) |
| Episode limit | ALFWorld: 50; WebShop: 15; ScienceWorld: 30 |
| Validation frequency | Every 5 training steps |

The score temperature is distinct from the generation temperature. State grouping is configured through `algorithm.gigpo.enable_similarity`, `algorithm.gigpo.similarity_thresh`, and `algorithm.gigpo.mode` because RELACE reuses GiGPO's grouping utilities.

ScienceWorld states have hundreds of valid commands (median about 200, maximum about 2,800). The action probes use only answer labels that are a single token (1,544 for Qwen2.5), which keeps scoring to one forward pass per prompt. The log-prob micro-batch is 4 because the probe prompts are long. Steps whose menu has more commands than labels, or whose probe prompt exceeds `data.max_prompt_length`, use sequence scoring instead: about 16% of states at 8,192 tokens and 2% at 16,384. The `relace/probe_*` metrics report how many steps were scored each way and why.

The launcher chooses the `alfworld`, `webshop` or `sciworld` hindsight template automatically. `RELACE_TEMP`, `RELACE_CLIP_MIN`, `RELACE_CLIP_MAX`, `RELACE_OMEGA`, `RELACE_GAMMA`, `RELACE_SMOOTH`, `RELACE_ALPHA`, `RELACE_NO_HARM`, and `RELACE_HINDSIGHT_TEMPLATE` override the corresponding settings. `RELACE_GAMMA` sets both the algorithm discount and the RELACE discount.

Metrics use the `relace/` prefix, including retrospective-ratio statistics, local-advantage magnitude, success-mask statistics, and hindsight scoring time.

## Evaluate or resume

To evaluate a saved training checkpoint, use the same initial model architecture and launch settings:

```bash
MODEL_PATH=Qwen/Qwen2.5-1.5B-Instruct \
bash examples/relace_trainer/run_webshop.sh \
  trainer.val_only=True \
  trainer.resume_mode=resume_path \
  trainer.resume_from_path="$PWD/outputs/relace_webshop_seed1/global_step_200"
```

Use an existing `global_step_<step>` directory from your run. Omit `trainer.val_only=True` to resume training. The inherited [model merger](scripts/model_merger.py) is available for exporting distributed checkpoints; run it with `--help` to see its supported options.

## Repository layout

```text
relace/                         RELACE advantage estimation
examples/relace_trainer/         ALFWorld, WebShop and ScienceWorld launchers
examples/data_preprocess/        Local placeholder-data preparation
agent_system/                   Environment adapters, memory, and rollouts
verl/                           Training framework and workers
  trainer/dataset.py            Shared dataset/sampler construction
gigpo/                          Reused grouping and normalization utilities
scripts/                        ALFWorld and WebShop setup, checkpoint export
tests/                          Focused RELACE and launcher checks
```

## Tests

The numerical and launcher tests run without GPUs or Ray:

```bash
python -m pip install pytest torch numpy pandas pyarrow
python -m pytest -q tests
```

These checks cover numerical invariants, success protection, padding, local data preparation, and launch configuration. They do not replace an end-to-end GPU training run.
