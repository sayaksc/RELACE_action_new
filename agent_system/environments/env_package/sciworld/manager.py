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

from typing import Dict, List

from agent_system.environments.base import EnvironmentManagerBase, to_numpy
from agent_system.environments.prompts import SCIWORLD_TEMPLATE, SCIWORLD_TEMPLATE_NO_HIS
from agent_system.memory import SimpleMemory

from .projection import extract_action, normalize_command


class SciWorldEnvironmentManager(EnvironmentManagerBase):
    """
    Observation dict, besides the usual 'text' and 'image':
    - 'anchor': current room and inventory, the state used for step-level grouping.
    - 'final_state': raw observation of the state, used as the outcome in RELACE hindsight prompts.
    - 'task', 'probe_history', 'probe_observation': what the policy prompt shows, for action probes.
    """

    def __init__(self, envs, projection_f, config):
        self.memory = SimpleMemory()
        super().__init__(envs, projection_f, config)
        self.evaluation = envs.evaluation

    def reset(self, kwargs):
        text_obs, infos = self.envs.reset(kwargs if self.evaluation is not None else None)
        # "Your task is to boil water. ..." -> "boil water. ...", the template adds the prefix
        self.tasks = [
            " ".join(info['task_description'].split()).removeprefix("Your task is to ").rstrip(".") for info in infos
        ]
        self.memory.reset(batch_size=len(text_obs))
        return self._observations(text_obs, infos, init=True), infos

    def step(self, text_actions: List[str]):
        menus = self.menus  # commands that were valid in the state the actions were chosen in
        parsed = [extract_action(response)[1] for response in text_actions]
        actions, valids = self.projection_f(text_actions)
        text_obs, rewards, dones, infos = self.envs.step(actions)
        self.memory.store({'text_obs': self.pre_text_obs, 'action': actions})
        next_observations = self._observations(text_obs, infos)

        for i, info in enumerate(infos):
            info['is_action_valid'] = to_numpy(valids[i])  # format of the whole response
            info['is_action_parsed'] = parsed[i]  # only the <action> block
            info['executed_action'] = actions[i]
            info['probe_menu'] = {'candidates': menus[i], 'executed': actions[i] if parsed[i] else None}

        return next_observations, to_numpy(rewards), to_numpy(dones), infos

    def _observations(self, text_obs: List[str], infos: List[Dict], init: bool = False) -> Dict:
        text_obs = [obs.strip() for obs in text_obs]
        self.menus = [tuple(normalize_command(c) for c in info.pop('valid_commands')) for info in infos]
        current, anchors, finals = [], [], []
        for obs, info in zip(text_obs, infos):
            look, inventory = info['look'].strip(), info['inventory'].strip()
            state = f"{look}\n{inventory}"
            current.append(f"{obs}\n{inventory}")
            finals.append(state if obs == look else f"{obs}\n{state}")
            # While a command awaits disambiguation, the pending question is part of the state.
            anchors.append(f"{state}\n{obs}" if obs.startswith("Ambiguous request") else state)

        observations = {
            'text': self.build_text_obs(current, infos, init),
            'image': None,
            'anchor': anchors,
            'final_state': finals,
            'task': self.tasks,
            'probe_history': self.probe_history,
            'probe_observation': current,
        }
        self.pre_text_obs = text_obs
        return observations

    def build_text_obs(self, text_obs: List[str], infos: List[Dict], init: bool = False) -> List[str]:
        """
        This function builds the text observation for the agent.
        """
        postprocess_text_obs = []
        self.probe_history = [""] * len(text_obs)
        use_history = not init and self.config.env.history_length > 0
        if use_history:
            memory_contexts, valid_lens = self.memory.fetch(
                self.config.env.history_length, obs_key="text_obs", action_key="action")

        for i in range(len(text_obs)):
            fields = dict(
                task_description=self.tasks[i],
                current_observation=text_obs[i],
                available_actions=infos[i]['available_actions'],
            )
            obs = SCIWORLD_TEMPLATE_NO_HIS.format(**fields)
            if use_history:
                with_history = SCIWORLD_TEMPLATE.format(
                    step_count=len(self.memory[i]),
                    history_length=valid_lens[i],
                    action_history=memory_contexts[i],
                    current_step=len(self.memory[i]) + 1,
                    **fields,
                )
                if len(with_history) > 13000:  # same limit as WebShop
                    print(f"Warning len(obs)={len(with_history)} is too long")
                else:
                    obs = with_history
                    self.probe_history[i] = memory_contexts[i]
            postprocess_text_obs.append(obs)
        return postprocess_text_obs

    def _process_batch(self, batch_idx, total_batch_list, total_infos, success):
        # Count each episode once, including progress before a failure or timeout.
        for i in reversed(range(len(total_batch_list[batch_idx]))):
            if total_batch_list[batch_idx][i]['active_masks']:
                info = total_infos[batch_idx][i]
                success['success_rate'].append(float(info['won']))
                success['sciworld_legacy_success_rate'].append(float(info['legacy_won']))
                success['sciworld_eval_score (not success_rate)'].append(float(info['eval_score']))
                episode_return = sum(step['task_reward'] for step in total_infos[batch_idx][:i + 1])
                success['sciworld_task_reward (not success_rate)'].append(episode_return)
                success['sciworld_episode_length (not success_rate)'].append(float(i + 1))
                return
