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
"""Tests for the pull-request issue-relation reminder."""

from __future__ import annotations

import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPT_PATH = REPO_ROOT / "scripts" / "pr_issue_mention.py"
SCRIPTS_DIR = REPO_ROOT / "scripts"
WORKFLOW_PATH = REPO_ROOT / ".github" / "workflows" / "pr-issue-mention.yml"
OWNER = "pymc-labs"
REPO = "CausalPy"


def _load_script_module():
    if str(SCRIPTS_DIR) not in sys.path:
        sys.path.insert(0, str(SCRIPTS_DIR))
    spec = importlib.util.spec_from_file_location("pr_issue_mention", SCRIPT_PATH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def script_module():
    return _load_script_module()


def _numbers(script_module, text: str) -> frozenset[int]:
    return script_module.related_issue_numbers(text, owner=OWNER, repo=REPO)


@pytest.mark.parametrize(
    "text",
    [
        "Fixes #1484",
        "closes: #10",
        "Towards #12",
        "toward #12",
        "Related to #12",
        "RELATED TO #12",
        "Partial on #12",
        "Addresses #12",
        "Implements #12",
        "Fix https://github.com/pymc-labs/CausalPy/issues/44",
        "Towards pymc-labs/CausalPy#7",
    ],
)
def test_relation_word_with_same_repo_issue_counts(script_module, text: str) -> None:
    assert _numbers(script_module, text)


def test_bare_and_see_references_do_not_count(script_module) -> None:
    assert _numbers(script_module, "See #1428 and #1428") == frozenset()


def test_other_repository_references_do_not_count(script_module) -> None:
    assert _numbers(script_module, "Fixes other/repo#7") == frozenset()
    assert (
        _numbers(script_module, "Towards https://github.com/other/repo/issues/123")
        == frozenset()
    )


def test_same_repository_url_is_case_insensitive(script_module) -> None:
    text = "Fixes https://GitHub.com/PyMC-Labs/causalpy/issues/44"
    assert _numbers(script_module, text) == frozenset({44})


def test_pull_url_and_newline_do_not_count(script_module) -> None:
    assert _numbers(script_module, "Fixes\n#8") == frozenset()
    text = "Fixes https://github.com/pymc-labs/CausalPy/pull/8"
    assert _numbers(script_module, text) == frozenset()


def test_keyword_must_be_a_whole_word(script_module) -> None:
    text = "prefix #1\nFixing #3\nFixes the bug in #5"
    assert _numbers(script_module, text) == frozenset()


def test_should_comment_when_body_lacks_relation(script_module) -> None:
    assert script_module.should_comment("WIP", owner=OWNER, repo=REPO) is True
    assert script_module.should_comment("Towards #12", owner=OWNER, repo=REPO) is False


@pytest.mark.parametrize(
    "actor",
    ["dependabot[bot]", "pre-commit-ci[bot]", "renovate[bot]"],
)
def test_bot_actors_are_skipped(script_module, actor: str) -> None:
    assert script_module.is_skipped_bot(actor) is True
    assert script_module.is_skipped_bot("drbenvincent") is False


def test_policy_comment_asks_for_issue_and_relation(script_module) -> None:
    comment = script_module.policy_comment()
    assert script_module.POLICY_COMMENT_MARKER in comment
    assert "Fixes #123" in comment
    assert "Towards #123" in comment
    assert "edit" in comment.lower()


def test_cli_reads_body_file(script_module, tmp_path: Path) -> None:
    del script_module
    body = tmp_path / "body.txt"
    body.write_text("Related to #9\n", encoding="utf-8")
    result = subprocess.run(
        [
            sys.executable,
            str(SCRIPT_PATH),
            "related-issues",
            "--body-file",
            str(body),
            "--owner",
            OWNER,
            "--repo",
            REPO,
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    assert json.loads(result.stdout) == [9]


def test_cli_should_comment(tmp_path: Path) -> None:
    body = tmp_path / "body.txt"
    body.write_text("no issue here\n", encoding="utf-8")
    result = subprocess.run(
        [
            sys.executable,
            str(SCRIPT_PATH),
            "should-comment",
            "--body-file",
            str(body),
            "--owner",
            OWNER,
            "--repo",
            REPO,
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    assert json.loads(result.stdout) == {"comment": True}


def test_workflow_comments_without_failing_and_without_pr_checkout() -> None:
    workflow = WORKFLOW_PATH.read_text(encoding="utf-8")
    assert "pull_request_target:" in workflow
    assert "persist-credentials: false" in workflow
    assert "github.event.pull_request.head" not in workflow
    assert "pr_issue_mention.py" in workflow
    assert "causalpy-pr-issue-mention" in workflow
    assert "Policy comment is missing its idempotency marker" in workflow
    assert "No closing keyword" not in workflow
