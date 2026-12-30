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
])
def test_launch_profile(environment, model, mini_batch, max_steps):
    env = dict(os.environ, DRY_RUN='1', MODEL_PATH=model, LOGGER='console', RELACE_GAMMA='0.6')
    for name in ['PPO_MINI_BATCH_SIZE', 'PROJECT_DIR', 'ADV_ESTIMATOR']:
        env.pop(name, None)
    command = subprocess.check_output(['bash', str(ROOT / f'examples/relace_trainer/run_{environment}.sh'),
                                       'vllm', 'trainer.total_training_steps=7'], env=env, text=True)
    args = shlex.split(command)
    assert 'trainer.logger=[console]' in args
    assert 'algorithm.adv_estimator=relace' in args
    assert 'algorithm.relace.gamma=0.6' in args
    assert f'algorithm.relace.hindsight_template={environment}' in args
    assert f'actor_rollout_ref.actor.ppo_mini_batch_size={mini_batch}' in args
    assert f'env.max_steps={max_steps}' in args
    assert args[-1] == 'trainer.total_training_steps=7'
    assert Path(args[1]).is_file()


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


def launch_args(script='run_webshop.sh', *arguments, **variables):
    env = {k: v for k, v in os.environ.items() if not k.startswith('RELACE_')}
    for name in ['EXPERIMENT_NAME', 'OUTPUT_DIR', 'ADV_ESTIMATOR', 'MODEL_PATH', 'SEED', 'PROJECT_DIR', 'LOGGER']:
        env.pop(name, None)
    env.update(DRY_RUN='1', **variables)
    command = subprocess.check_output(
        ['bash', str(ROOT / 'examples/relace_trainer' / script), *arguments], env=env, text=True, stderr=subprocess.PIPE)
    return dict(arg.split('=', 1) for arg in shlex.split(command) if '=' in arg)


def test_outcome_templates_change_only_the_template_and_run_name():
    default = launch_args()
    assert default['trainer.experiment_name'] == 'relace_webshop_Qwen2.5-1.5B-Instruct_seed0'
    # Existing templates keep their run names.
    result = launch_args(RELACE_HINDSIGHT_TEMPLATE='webshop_result')
    assert result == {**default, 'algorithm.relace.hindsight_template': 'webshop_result'}

    for template in ('webshop_goal_plus_state', 'webshop_state_only'):
        name = f'relace_{template}_Qwen2.5-1.5B-Instruct_seed0'
        output = f'{ROOT}/outputs/{name}'
        assert launch_args(RELACE_HINDSIGHT_TEMPLATE=template) == {
            **default,
            'algorithm.relace.hindsight_template': template,
            'trainer.experiment_name': name,
            'trainer.default_local_dir': output,
            'hydra.run.dir': f'{output}/hydra',
            'hydra.sweep.dir': f'{output}/hydra',
        }
        gamma = launch_args('run_webshop_gamma0.95.sh', RELACE_HINDSIGHT_TEMPLATE=template)
        assert gamma['trainer.experiment_name'] == f'relace_{template}_Qwen2.5-1.5B-Instruct_gamma0.95_seed0'


def test_outcome_template_respects_explicit_names_and_environment():
    args = launch_args('run_webshop.sh', 'trainer.experiment_name=cli', EXPERIMENT_NAME='mine', OUTPUT_DIR='/tmp/mine',
                       RELACE_HINDSIGHT_TEMPLATE='webshop_goal_plus_state')
    assert args['trainer.experiment_name'] == 'cli'  # Hydra keeps the last value.
    assert args['trainer.default_local_dir'] == '/tmp/mine'
    args = launch_args(EXPERIMENT_NAME='mine', RELACE_HINDSIGHT_TEMPLATE='webshop_state_only')
    assert args['trainer.experiment_name'] == 'mine'
    assert args['trainer.default_local_dir'] == f'{ROOT}/outputs/mine'
    with pytest.raises(subprocess.CalledProcessError) as error:
        launch_args('run.sh', 'alfworld', RELACE_HINDSIGHT_TEMPLATE='webshop_state_only')
    assert 'requires the webshop environment' in error.value.stderr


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
