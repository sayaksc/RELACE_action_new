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

"""Select complete task groups before flattening trajectories into training rows."""

from collections.abc import Callable
from typing import NamedTuple

import numpy as np
import torch


class RolloutBatch(NamedTuple):
    trajectories: list[list[dict]]
    rewards: np.ndarray
    lengths: np.ndarray
    success: dict[str, np.ndarray]
    traj_uid: np.ndarray
    tool_callings: np.ndarray
    final_obs: np.ndarray

    def select(self, indices: np.ndarray, *, retrying: bool) -> "RolloutBatch":
        trajectories = [self.trajectories[i] for i in indices]
        if retrying:
            # to_list_of_dict returns tensor views. Retaining one view would keep
            # the entire generation batch in memory throughout subsequent retries.
            for trajectory in trajectories:
                for step in trajectory:
                    for key, value in step.items():
                        if isinstance(value, torch.Tensor):
                            step[key] = value.clone()

        # ALFWorld also reports per-task aggregates that cannot be indexed by trajectory.
        success = {k: v[indices] for k, v in self.success.items() if len(v) == len(self.trajectories)}
        return RolloutBatch(
            trajectories, self.rewards[indices], self.lengths[indices], success,
            self.traj_uid[indices], self.tool_callings[indices], self.final_obs[indices],
        )


def collect_dynamic_rollouts(
    generate: Callable[[], RolloutBatch], *, num_groups: int, group_size: int, max_batches: int
) -> tuple[RolloutBatch, dict[str, int]]:
    """Accumulate whole groups as in GiGPO and GraphGPO, including any surplus."""
    if num_groups < 1:
        raise ValueError("data.train_batch_size must be at least 1")
    if group_size < 2:
        raise ValueError("Dynamic sampling requires env.rollout.n >= 2")
    if max_batches < 1:
        raise ValueError("algorithm.filter_groups.max_num_gen_batches must be at least 1")

    retained_count = 0
    fallback_count = 0
    kept = []
    for attempt in range(1, max_batches + 1):
        batch = generate()
        if len(batch.trajectories) != num_groups * group_size:
            raise ValueError("Expected train_batch_size * env.rollout.n trajectories per rollout")
        uids = np.array([trajectory[0]["uid"] for trajectory in batch.trajectories], dtype=object)
        uids = uids.reshape(num_groups, group_size)
        if not np.all(uids == uids[:, :1]):
            raise ValueError("Each rollout group must share one uid")

        rewards = batch.rewards.reshape(num_groups, group_size)
        mixed = np.any(rewards != rewards[:, :1], axis=1)
        if attempt == max_batches:
            # The reference collectors bypass filtering on the last allowed attempt.
            groups = np.arange(num_groups)
            fallback_count = int((~mixed).sum())
        else:
            groups = np.flatnonzero(mixed)
        if groups.size:
            indices = (groups[:, None] * group_size + np.arange(group_size)).ravel()
            retained_count += len(groups)
            kept.append(batch.select(indices, retrying=retained_count < num_groups))
        del batch
        if retained_count >= num_groups:
            break

    common_keys = set.intersection(*(set(part.success) for part in kept))
    result = RolloutBatch(
        [trajectory for part in kept for trajectory in part.trajectories],
        np.concatenate([part.rewards for part in kept]),
        np.concatenate([part.lengths for part in kept]),
        {key: np.concatenate([part.success[key] for part in kept]) for key in common_keys},
        np.concatenate([part.traj_uid for part in kept]),
        np.concatenate([part.tool_callings for part in kept]),
        np.concatenate([part.final_obs for part in kept]),
    )
    return result, {
        "sampling/num_gen_batches": attempt,
        "sampling/generated_groups": attempt * num_groups,
        "sampling/retained_groups": retained_count,
        "sampling/mixed_reward_groups": retained_count - fallback_count,
        "sampling/fallback_groups": fallback_count,
    }
