# Copyright 2025 Nanyang Technological University (NTU), Singapore
# and the verl-agent (GiGPO) team.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
#
# Adapted from BEACON (https://github.com/ZJU-REAL/BEACON, commit c88af45, Apache-2.0).
# See README.md for reward modes and the separate strict success metric.

import os

import numpy as np
import ray

from .evaluation import SciWorldEvaluation
from .evaluation import load_variations as load_variations  # Retain the original public import path.


class SciWorldWorker:
    """Ray remote actor hosting one ScienceWorld simulator (one JVM)."""

    def __init__(self, env_kwargs):
        self.reward_mode = env_kwargs.get("reward_mode", "beacon")
        if self.reward_mode not in ("beacon", "strict_milestones", "binary"):
            raise ValueError(f"Unknown env.sciworld.reward_mode: {self.reward_mode}")
        java_home = os.environ.get('JAVA_HOME')
        if java_home:  # py4j starts `java` from PATH
            os.environ['PATH'] = os.path.join(java_home, 'bin') + os.pathsep + os.environ.get('PATH', '')
        # Lazy import: other environments do not need scienceworld or Java.
        from scienceworld import ScienceWorldEnv

        self.max_steps = env_kwargs['max_steps']
        self.simplifications = env_kwargs.get('simplifications_preset') or ''
        self.env = ScienceWorldEnv('', envStepLimit=self.max_steps)
        self.task_names = self.env.get_task_names()

    def _info(self, raw_info, ended, simulator_done):
        raw_score = raw_info['score']  # a missing score is an error, never a silent zero
        if raw_score >= 0:
            self.eval_score = raw_score
        won = bool(ended and raw_score == 100)
        legacy_won = bool(simulator_done and raw_score > 0)
        progress = bool(self.steps and raw_score > self.prev_score)
        if self.reward_mode == "binary":
            reward = float(won)
        else:
            # BEACON pays both bonuses on a score-increasing final action.
            bonus = legacy_won if self.reward_mode == "beacon" else won
            reward = float(progress) + 10.0 * float(bonus)
        return {
            'raw_score': raw_score,
            'eval_score': self.eval_score,  # most recent nonnegative score, for evaluation only
            'native_reward': raw_info['reward'],  # score delta, diagnostics only
            'task_reward': reward,
            'subgoal_completed': progress,
            'won': won,
            'legacy_won': legacy_won,
            'simulator_done': simulator_done,
            'truncated': ended and not simulator_done,
            'task_num': self.task_num,
            'variation': self.variation,
            'look': raw_info['look'],
            'inventory': raw_info['inv'],
            'valid_commands': list(raw_info['valid']),
            'available_actions': (
                f"Valid_actions: {self.env.get_possible_actions()}, "
                f"OBJ needs to be replaced with one of the following objects: {self.env.get_possible_objects()}\n"
                f"example: <action>focus on door</action>"
            ),
        }

    def reset(self, task_num, variation):
        """Load one task variation and return its initial observation."""
        self.task_num, self.variation = int(task_num), int(variation)
        self.steps, self.eval_score, self.final = 0, None, None
        self.env.load(self.task_names[self.task_num], self.variation, self.simplifications)
        obs, raw_info = self.env.reset()
        # The released BEACON wrapper compares the first action against zero.
        self.prev_score = 0 if self.reward_mode == "beacon" else raw_info["score"]
        info = self._info(raw_info, ended=False, simulator_done=False)
        info['task_description'] = self.env.get_task_description()
        return obs, info

    def step(self, action):
        """Execute one policy step."""
        if self.final is not None:
            # The rollout loop keeps stepping finished slots: repeat the final state without any reward.
            obs, info = self.final
            return obs, 0.0, True, dict(info, task_reward=0.0, subgoal_completed=False)

        obs, _, simulator_done, raw_info = self.env.step(action)
        # Policy steps, not simulator moves: look/inventory/unknown commands take 0 moves and `wait1` takes 2, so
        # the simulator's own step limit can end the episode before or long after max_steps.
        self.steps += 1
        ended = bool(simulator_done) or self.steps >= self.max_steps
        info = self._info(raw_info, ended, bool(simulator_done))
        self.prev_score = info["raw_score"]
        if ended:
            self.final = (obs, info)
        return obs, info['task_reward'], ended, dict(info)

    def close(self):
        """Shut down the simulator and its JVM."""
        self.env.close()


class SciWorldMultiProcessEnv:
    """Vectorised ScienceWorld: env_num groups of group_n independent simulators."""

    def __init__(self, seed, env_num, group_n, resources_per_worker, is_train=True, env_kwargs=None):
        # Initialize Ray if not already initialized
        if not ray.is_initialized():
            ray.init()

        self.group_n = group_n
        self.env_num = env_num
        self.num_processes = env_num * group_n
        self.is_train = is_train
        self._batch_size = self.num_processes
        if not is_train: assert group_n == 1

        self._rng = np.random.RandomState(seed)
        # env_kwargs is shared by the train and validation envs, so it must not be modified here.
        worker_kwargs = dict(env_kwargs)
        self.variations = worker_kwargs.pop('variations')['train' if is_train else 'test']
        settings = worker_kwargs.pop("sciworld", {})
        worker_kwargs["reward_mode"] = settings.get("reward_mode", "beacon")
        self.evaluation = None if is_train else SciWorldEvaluation(
            settings.get("split", "L0"), settings.get("eval_per_task", 4), settings.get("eval_seed", 0)
        )

        env_worker = ray.remote(**resources_per_worker)(SciWorldWorker)
        self._workers = [env_worker.remote(worker_kwargs) for _ in range(self.num_processes)]
        self._closed = False

    def step(self, actions: list[str]):
        if len(actions) != self._batch_size:
            raise ValueError(f'Expected {self._batch_size} actions, got {len(actions)}')
        results = ray.get([worker.step.remote(action) for worker, action in zip(self._workers, actions)])
        obs, rewards, dones, infos = map(list, zip(*results))
        return obs, rewards, dones, infos

    def reset(self, variations=None):
        if self.is_train:
            if variations is not None:
                raise ValueError("Training variations are sampled at reset")
            # One task variation per group; every member starts from the same initial state.
            idx = self._rng.choice(len(self.variations), size=self.env_num, replace=False)
            variations = [self.variations[i] for i in np.repeat(idx, self.group_n)]
        elif variations is None:
            # Even a direct reset uses the fixed development set. Only the final
            # test pass supplies IDs from the held-out test set.
            variations = self.evaluation.episodes["val"][:self.env_num]
        elif not 0 < len(variations) <= self.num_processes:
            raise ValueError("Explicit variations require a validation batch that fits the worker pool")
        self._batch_size = len(variations)
        results = ray.get([worker.reset.remote(*pair) for worker, pair in zip(self._workers, variations)])
        obs, infos = map(list, zip(*results))
        return obs, infos

    def close(self):
        if getattr(self, '_closed', True):
            return
        self._closed = True
        ray.get([worker.close.remote() for worker in self._workers])
        for worker in self._workers:
            ray.kill(worker)

    def __del__(self):
        self.close()


def build_sciworld_envs(seed, env_num, group_n, resources_per_worker, is_train=True, env_kwargs=None):
    return SciWorldMultiProcessEnv(seed, env_num, group_n, resources_per_worker, is_train, env_kwargs)
