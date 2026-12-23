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
"""Tests for the issue-claim assignment and reply workflows."""

from __future__ import annotations

import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPTS_DIR = REPO_ROOT / "scripts"
SCRIPT_PATH = SCRIPTS_DIR / "issue_claims.py"


def _load_script_module():
    if str(SCRIPTS_DIR) not in sys.path:
        sys.path.insert(0, str(SCRIPTS_DIR))
    spec = importlib.util.spec_from_file_location("issue_claims", SCRIPT_PATH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


claims = _load_script_module()


def _issue(number=10, state="open", assignees=(), pull_request=None):
    issue = {
        "number": number,
        "state": state,
        "assignees": [{"login": login} for login in assignees],
    }
    if pull_request is not None:
        issue["pull_request"] = pull_request
    return issue


@pytest.mark.parametrize(
    "text",
    [
        "I'd like to take this one. Could you assign it to me?",
        "I'd like to work on this. The fix looks small. Could I be assigned?",
        "I'd like to fix this. Could a maintainer assign me?",
        "Can I work on this?",
        "Hi, is this issue still available?",
        "Please assign me",
        "I am interested in working on this issue.",
        "I'll take this if nobody else is.",
    ],
)
def test_claim_requests_are_detected(text):
    assert claims.is_claim_request(text)


@pytest.mark.parametrize(
    "text",
    [
        "This also fails for me with pandas 2.3.",
        "I can reproduce this on main.",
        "The column is assigned before the model is built.",
        "Thanks, the workaround in the description works.",
    ],
)
def test_ordinary_comments_are_not_claim_requests(text):
    assert not claims.is_claim_request(text)


@pytest.mark.parametrize("association", ["MEMBER", "OWNER", "COLLABORATOR"])
def test_maintainer_is_assigned_to_unassigned_open_issue(association):
    assert claims.issues_to_assign(
        author="maintainer",
        actor="maintainer",
        author_association=association,
        issues=[_issue(10)],
    ) == [10]


@pytest.mark.parametrize(
    "association", ["NONE", "FIRST_TIMER", "FIRST_TIME_CONTRIBUTOR", "CONTRIBUTOR", ""]
)
def test_non_maintainer_is_never_assigned(association):
    assert (
        claims.issues_to_assign(
            author="newcomer",
            actor="newcomer",
            author_association=association,
            issues=[_issue(10)],
        )
        == []
    )


def test_bot_author_is_not_assigned():
    assert (
        claims.issues_to_assign(
            author="pymc-daimon[bot]",
            actor="pymc-daimon[bot]",
            author_association="NONE",
            issues=[_issue(10)],
        )
        == []
    )


def test_assigned_closed_and_pull_request_references_are_skipped():
    issues = [
        _issue(10, assignees=["someone"]),
        _issue(11, state="closed"),
        _issue(12, pull_request={"url": "x"}),
        _issue(13),
    ]
    assert claims.issues_to_assign(
        author="maintainer",
        actor="maintainer",
        author_association="COLLABORATOR",
        issues=issues,
    ) == [13]


def _should_reply(**overrides):
    kwargs = {
        "commenter": "newcomer",
        "association": "NONE",
        "comment_body": "Could I be assigned to this?",
        "issue": _issue(10, assignees=["maintainer"]),
        "open_pull_requests": [],
        "existing_comment_bodies": [],
    }
    kwargs.update(overrides)
    return claims.should_reply_to_claim(**kwargs)


def test_reply_when_issue_has_assignee():
    assert _should_reply()


def test_reply_when_issue_has_open_pull_request():
    assert _should_reply(issue=_issue(10), open_pull_requests=[20])


def test_no_reply_when_issue_is_free():
    assert not _should_reply(issue=_issue(10), open_pull_requests=[])


@pytest.mark.parametrize("association", ["MEMBER", "OWNER", "COLLABORATOR"])
def test_no_reply_to_maintainers(association):
    assert not _should_reply(association=association)


def test_no_reply_to_the_assignee():
    assert not _should_reply(commenter="Maintainer")


def test_no_reply_to_ordinary_comment():
    assert not _should_reply(comment_body="This reproduces for me too.")


def test_no_reply_on_closed_issue_or_pull_request():
    assert not _should_reply(issue=_issue(10, state="closed", assignees=["m"]))
    assert not _should_reply(
        issue=_issue(10, assignees=["m"], pull_request={"url": "x"})
    )


def test_only_one_reply_per_commenter():
    marker = claims.claim_reply_marker("NewComer")
    assert not _should_reply(existing_comment_bodies=[f"earlier reply\n{marker}"])
    other = claims.claim_reply_marker("someone-else")
    assert _should_reply(existing_comment_bodies=[other])


def test_claim_reply_names_reasons_without_mentions():
    body = claims.claim_reply(
        commenter="newcomer", assigned=True, open_pull_requests=[21, 20]
    )
    assert "it already has an assignee" in body
    assert "pull requests #20, #21 will close it" in body
    assert claims.FREE_ISSUES_URL in body
    assert claims.claim_reply_marker("newcomer") in body
    assert "@" not in body


def _run(args, env=None):
    return subprocess.run(
        [sys.executable, str(SCRIPT_PATH), *args],
        capture_output=True,
        text=True,
        check=False,
        env={"PATH": "", **(env or {})},
    )


def test_cli_issues_to_assign(tmp_path):
    issues_file = tmp_path / "issues.json"
    issues_file.write_text(json.dumps([_issue(10), _issue(11, assignees=["a"])]))
    result = _run(
        ["issues-to-assign", "--issues-file", str(issues_file)],
        env={
            "PR_AUTHOR": "maintainer",
            "PR_ACTOR": "maintainer",
            "PR_ASSOCIATION": "COLLABORATOR",
        },
    )
    assert result.returncode == 0, result.stderr
    assert json.loads(result.stdout) == [10]


def test_cli_claim_reply(tmp_path):
    issue_file = tmp_path / "issue.json"
    issue_file.write_text(json.dumps(_issue(10)))
    pulls_file = tmp_path / "pulls.json"
    pulls_file.write_text(json.dumps([20]))
    comments_file = tmp_path / "comments.json"
    comments_file.write_text(json.dumps([]))
    comment_file = tmp_path / "comment.txt"
    comment_file.write_text("I'd like to work on this. Can I be assigned?")
    result = _run(
        [
            "claim-reply",
            "--issue-file",
            str(issue_file),
            "--pulls-file",
            str(pulls_file),
            "--comments-file",
            str(comments_file),
            "--comment-file",
            str(comment_file),
        ],
        env={"COMMENTER": "newcomer", "COMMENTER_ASSOCIATION": "NONE"},
    )
    assert result.returncode == 0, result.stderr
    payload = json.loads(result.stdout)
    assert payload["reply"] is True
    assert "#20" in payload["body"]


def test_cli_rejects_malformed_payload(tmp_path):
    issues_file = tmp_path / "issues.json"
    issues_file.write_text(json.dumps({"not": "a list"}))
    result = _run(["issues-to-assign", "--issues-file", str(issues_file)])
    assert result.returncode == 1
    assert "issue_claims:" in result.stderr
