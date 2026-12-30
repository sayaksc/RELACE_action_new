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

import re
from typing import List, Tuple


def normalize_command(command: str) -> str:
    """Lower-case and collapse whitespace, like the ALFWorld projection. Object names are kept verbatim."""
    return " ".join(command.split()).lower()


def extract_action(response: str) -> Tuple[str, bool]:
    """Command between the first <action> tags, or the tail of the response and False if there is none."""
    text = response.lower()
    start, end = text.find("<action>"), text.find("</action>")
    if start == -1 or end < start:
        return normalize_command(text[-30:]), False
    command = normalize_command(text[start + len("<action>"):end])
    return command, bool(command)


def sciworld_projection(actions: List[str]):
    """
    Parse model responses into simulator commands. Same format rules as the ALFWorld and WebShop projections:
    a response is valid if it has <think> and <action> blocks and no Chinese characters. Invalid responses are
    still sent to the simulator, which rejects unknown commands; they are never replaced by another command.
    """
    commands, valids = [], []
    for response in actions:
        command, parsed = extract_action(response)
        commands.append(command)
        valids.append(int(
            parsed and "<think>" in response and "</think>" in response
            and not re.search(r'[\u4e00-\u9fff]', response)
        ))
    return commands, valids
