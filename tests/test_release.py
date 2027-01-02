import importlib.util
import os
from pathlib import Path
import shlex
import subprocess
import tempfile

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize('environment,model,mini_batch,max_steps', [
    ('alfworld', 'Qwen/Qwen2.5-1.5B-Instruct', '64', '50'),
    ('webshop', 'Qwen/Qwen2.5-1.5B-Instruct', '64', '15'),
    ('alfworld', 'Qwen/Qwen2.5-7B-Instruct', '64', '50'),
    ('webshop', 'Qwen/Qwen2.5-7B-Instruct', '128', '15'),
    ('sciworld', 'Qwen/Qwen2.5-1.5B-Instruct', '64', '30'),
])
def test_launch_profile(environment, model, mini_batch, max_steps):
    env = dict(os.environ, DRY_RUN='1', MODEL_PATH=model, LOGGER='console', RELACE_GAMMA='0.6')
    for name in ['PPO_MINI_BATCH_SIZE', 'PROJECT_DIR', 'RELACE_DYNAMIC_SAMPLING', 'ADV_ESTIMATOR', 'VAL_BATCH_SIZE']:
        env.pop(name, None)
    command = subprocess.check_output(['bash', str(ROOT / f'examples/relace_trainer/run_{environment}.sh'),
                                       'vllm', 'trainer.total_training_steps=7'], env=env, text=True)
    args = shlex.split(command)
    assert 'trainer.logger=[console]' in args
    assert 'algorithm.adv_estimator=relace' in args
    assert 'algorithm.filter_groups.enable=False' in args
    assert 'algorithm.relace.gamma=0.6' in args
    assert f'algorithm.relace.hindsight_template={environment}' in args
    assert f'actor_rollout_ref.actor.ppo_mini_batch_size={mini_batch}' in args
    assert f'env.max_steps={max_steps}' in args
    assert 'trainer.test_freq=5' in args and 'trainer.val_before_train=True' in args
    if environment == 'sciworld':
        assert 'data.val_batch_size=116' in args
        assert 'actor_rollout_ref.rollout.val_kwargs.do_sample=False' in args
        assert 'actor_rollout_ref.rollout.val_kwargs.temperature=0' in args
    else:
        assert 'data.val_batch_size=128' in args
        assert 'actor_rollout_ref.rollout.val_kwargs.do_sample=True' in args
    assert args[-1] == 'trainer.total_training_steps=7'
    assert Path(args[1]).is_file()


@pytest.mark.parametrize('mode', ['beacon', 'strict_milestones', 'binary'])
def test_scienceworld_launch_defaults_and_reward_names(mode):
    env = dict(os.environ, DRY_RUN='1')
    for name in ['RELACE_GAMMA', 'RELACE_SMOOTH', 'RELACE_DYNAMIC_SAMPLING', 'EXPERIMENT_NAME', 'OUTPUT_DIR']:
        env.pop(name, None)
    args = ['bash', str(ROOT / 'examples/relace_trainer/run_sciworld.sh')]
    if mode != 'beacon':
        args.append(f'env.sciworld.reward_mode={mode}')
    cmd = shlex.split(subprocess.check_output(args, env=env, text=True))
    assert 'algorithm.gamma=0.95' in cmd and 'algorithm.relace.gamma=0.95' in cmd
    assert 'algorithm.relace.smooth=False' in cmd and 'algorithm.filter_groups.enable=False' in cmd
    assert 'actor_rollout_ref.actor.use_invalid_action_penalty=False' in cmd
    assert any(f'_{mode}_seed' in arg for arg in cmd if arg.startswith('trainer.experiment_name='))


@pytest.mark.parametrize('environment', ['alfworld', 'webshop', 'sciworld'])
def test_dynamic_sampling_launcher(environment):
    env = dict(os.environ, DRY_RUN='1', LOGGER='console', RELACE_DYNAMIC_SAMPLING='True',
               RELACE_MAX_NUM_GEN_BATCHES='4')
    for name in ['EXPERIMENT_NAME', 'OUTPUT_DIR', 'PROJECT_DIR', 'ADV_ESTIMATOR']:
        env.pop(name, None)
    command = ['bash', str(ROOT / f'examples/relace_trainer/run_{environment}.sh')]
    args = shlex.split(subprocess.check_output(command, env=env, text=True))
    assert 'algorithm.adv_estimator=relace' in args
    assert 'algorithm.filter_groups.enable=True' in args
    assert 'algorithm.filter_groups.max_num_gen_batches=4' in args
    assert any(arg.startswith('trainer.default_local_dir=') and '_dynamic_seed' in arg for arg in args)
    overrides = ['algorithm.filter_groups.enable=False', 'algorithm.filter_groups.max_num_gen_batches=2']
    args = shlex.split(subprocess.check_output(command + overrides, env=env, text=True))
    assert args[-2:] == overrides
    assert all('_dynamic_seed' not in arg for arg in args if arg.startswith('trainer.default_local_dir='))


@pytest.mark.parametrize('environment', ['alfworld', 'webshop'])
def test_relace_old_launch(environment):
    env = dict(os.environ, DRY_RUN='1', ADV_ESTIMATOR='relace_old')
    env.pop('EXPERIMENT_NAME', None)
    env.pop('OUTPUT_DIR', None)
    command = subprocess.check_output(
        ['bash', str(ROOT / f'examples/relace_trainer/run_{environment}.sh')], env=env, text=True,
    )
    args = shlex.split(command)
    assert 'algorithm.adv_estimator=relace_old' in args
    assert f'algorithm.relace.hindsight_template={environment}' in args
    name = next(arg.split('=', 1)[1] for arg in args if arg.startswith('trainer.experiment_name='))
    assert name.startswith(f'relace_old_{environment}_')
    assert f'trainer.default_local_dir={ROOT}/outputs/{name}' in args


def test_webshop_uses_private_vllm_unless_python_is_explicit(tmp_path):
    python = tmp_path / ".venv/webshop/bin/python"
    python.parent.mkdir(parents=True)
    python.touch(mode=0o700)
    env = dict(os.environ, DRY_RUN="1", PROJECT_DIR=str(tmp_path))
    env.pop("PYTHON_BIN", None)
    launch = ["bash", str(ROOT / "examples/relace_trainer/run_webshop.sh")]

    def interpreter():
        return shlex.split(subprocess.check_output(launch, env=env, text=True))[0]

    assert interpreter() == str(python)
    env["PYTHON_BIN"] = "/explicit/python"
    assert interpreter() == "/explicit/python"


def test_launch_defaults_to_wandb(monkeypatch):
    monkeypatch.delenv('LOGGER', raising=False)
    monkeypatch.delenv('WANDB_API_KEY', raising=False)
    monkeypatch.setenv('DRY_RUN', '1')
    command = subprocess.check_output(
        ['bash', str(ROOT / 'examples/relace_trainer/run_webshop.sh')], text=True,
    )
    assert 'trainer.logger=[console,wandb]' in shlex.split(command)


def test_data_preparation_is_local_and_has_expected_schema():
    path = ROOT / 'examples/data_preprocess/prepare.py'
    spec = importlib.util.spec_from_file_location('prepare', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    # Keep even temporary test output inside this repository.
    with tempfile.TemporaryDirectory(dir=ROOT) as directory:
        output = module.prepare(directory, 3, 2)
        for split, count in [('train', 3), ('test', 2)]:
            rows = pd.read_parquet(output / f'{split}.parquet')
            assert len(rows) == count
            assert set(rows.columns) == {'data_source', 'prompt', 'ability', 'extra_info'}
            assert rows.iloc[0]['prompt'][0]['role'] == 'user'
            assert rows.iloc[0]['prompt'][0]['content'] == ''
