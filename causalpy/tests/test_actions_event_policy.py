#   Copyright 2026 - 2026 The PyMC Labs Developers
#
#   Licensed under the Apache License, Version 2.0 (the "License");
#   you may not use this file except in compliance with the License.
#   You may obtain a copy of the License at
#
#       http://www.apache.org/licenses/LICENSE-2.0
#
#   Unless required by applicable law or agreed to in writing, software
#   distributed under the License is distributed on an "AS IS" BASIS,
#   WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
#   See the License for the specific language governing permissions and
#   limitations under the License.
"""Check that the pull_request_target event policy matches the workflows."""

from __future__ import annotations

import json
from pathlib import Path

import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
WORKFLOWS = REPO_ROOT / ".github" / "workflows"
POLICY = REPO_ROOT / ".github" / "actions-policies" / "pull-request-target.json"


def _events(path: Path) -> set[str]:
    workflow = yaml.safe_load(path.read_text(encoding="utf-8"))
    # PyYAML reads the bare key `on` as the boolean True.
    triggers = workflow.get("on", workflow.get(True))
    if isinstance(triggers, str):
        return {triggers}
    return set(triggers)


def test_policy_matches_pull_request_target_workflows() -> None:
    policy = json.loads(POLICY.read_text(encoding="utf-8"))
    included = set(policy["conditions"]["workflow_path"]["include"])
    (rule,) = policy["rules"]
    allowed = set(rule["parameters"]["allowed_events"])

    users = {
        f".github/workflows/{path.name}"
        for path in WORKFLOWS.glob("*.y*ml")
        if "pull_request_target" in _events(path)
    }
    assert included == users

    used = set().union(*(_events(REPO_ROOT / path) for path in included))
    assert used <= allowed
