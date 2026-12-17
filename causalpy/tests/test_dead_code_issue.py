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
import json

import pytest

from scripts.dead_code_issue import (
    FAILURE_MARKER,
    REVIEW_MARKER,
    _markdown,
    update,
)


class MockGitHub:
    def __init__(self, issues=None):
        self.data = issues or []
        self.calls = []

    def issues(self):
        self.calls.append(("list",))
        return self.data

    def create(self, title, body):
        self.calls.append(("create", title, body))

    def edit(self, number, **data):
        self.calls.append(("edit", number, data))


def report(revision="abc", candidates=None):
    candidates = candidates or []
    return {
        "schema_version": 1,
        "revision": "a" * 40,
        "roots": ["causalpy", "scripts"],
        "candidates": candidates,
        "full_scan": [
            {
                "path": item["path"],
                "line": item["line"],
                "name": item["symbol"],
                "kind": item["kind"],
                "confidence": item["confidence"],
            }
            for item in candidates
        ],
        "scanned_file_count": 4,
    }


def candidate(line=10):
    return {
        "id": "stable-id",
        "path": "causalpy/foo.py",
        "scope": "",
        "line": line,
        "url": f"https://example/{line}",
        "kind": "function",
        "symbol": "unused",
        "confidence": 100,
    }


def issue(title, marker, body="", number=1):
    return {
        "number": number,
        "title": title,
        "body": marker + body,
        "user": {"login": "github-actions[bot]"},
        "state": "open",
    }


def test_first_candidates_create_review_issue():
    gh = MockGitHub()
    update(report(candidates=[candidate()]), False, False, "run", gh, lambda _: None)
    assert gh.calls[1][0:2] == ("create", "Weekly dead-code review")
    assert REVIEW_MARKER in gh.calls[1][2]


def test_repeated_candidates_and_line_movement_leave_issue_untouched():
    prior = issue(
        "Weekly dead-code review",
        REVIEW_MARKER,
        '\n<!-- candidates-json:[{"id": "stable-id", "line": 10}] -->',
    )
    gh = MockGitHub([prior])
    update(report(candidates=[candidate(25)]), False, False, "run", gh, lambda _: None)
    assert not any(call[0] in {"edit", "create"} for call in gh.calls)


def test_candidate_change_updates_and_empty_set_closes_review():
    prior = issue(
        "Weekly dead-code review", REVIEW_MARKER, "\n<!-- candidates-json:[] -->"
    )
    gh = MockGitHub([prior])
    update(report(candidates=[candidate()]), False, False, "run", gh, lambda _: None)
    assert gh.calls[-1][0] == "edit"
    gh = MockGitHub([issue("Weekly dead-code review", REVIEW_MARKER)])
    update(report(), False, False, "run", gh, lambda _: None)
    assert gh.calls[-1] == ("edit", 1, {"state": "closed"})


def test_failure_then_recovery_tracks_separate_issue():
    gh = MockGitHub()
    update(None, True, False, "run", gh, lambda _: None)
    assert gh.calls[-1][1] == "Weekly dead-code scan failing"
    failure = issue("Weekly dead-code scan failing", FAILURE_MARKER)
    gh = MockGitHub([failure])
    update(report(), False, False, "run", gh, lambda _: None)
    assert gh.calls[-1] == ("edit", 1, {"state": "closed"})


def test_manual_dispatch_only_writes_summary():
    gh = MockGitHub()
    summaries = []
    update(report(candidates=[candidate()]), False, True, "run", gh, summaries.append)
    assert gh.calls == []
    assert summaries


def test_validation_rejects_incomplete_reports_before_issue_lookup():
    gh = MockGitHub()
    invalid = report()
    invalid["scanned_file_count"] = 0
    with pytest.raises(ValueError, match="incomplete scan"):
        update(invalid, False, False, "run", gh, lambda _: None)
    assert gh.calls == [("list",)]


def test_markdown_shows_candidate_additions_and_removals_and_preserves_notes():
    previous_candidate = {**candidate(), "id": "old-id", "line": 2}
    previous = issue(
        "Weekly dead-code review",
        REVIEW_MARKER,
        "\n<!-- candidates-json:"
        + json.dumps([previous_candidate])
        + " -->\n<!-- dead-code-generated:end -->\nHuman note",
    )
    body = _markdown(report(candidates=[candidate()]), "run", previous)
    assert "Removed" in body
    assert "Human note" in body
    assert "Added" in body


def test_markdown_preserves_human_notes_before_generated_section():
    previous = issue(
        "A renamed issue title",
        REVIEW_MARKER + "\nHuman note before generated section\n"
        "<!-- dead-code-generated:start -->\n<!-- candidates-json:[] -->\n"
        "<!-- dead-code-generated:end -->",
    )
    body = _markdown(report(candidates=[candidate()]), "run", previous)
    assert body.startswith(REVIEW_MARKER + "\nHuman note before generated section")


def test_managed_issue_matches_marker_and_bot_even_with_null_body_and_other_titles():
    gh = MockGitHub(
        [
            {
                "number": 1,
                "title": "Weekly dead-code review",
                "body": None,
                "user": {"login": "github-actions[bot]"},
                "state": "open",
            },
            issue("Renamed by maintainer", REVIEW_MARKER),
        ]
    )
    update(report(candidates=[candidate()]), False, False, "run", gh, lambda _: None)
    assert gh.calls[-1][0:2] == ("edit", 1)


def test_empty_scan_does_not_close_already_closed_review_issue():
    prior = issue("Weekly dead-code review", REVIEW_MARKER)
    prior["state"] = "closed"
    gh = MockGitHub([prior])
    update(report(), False, False, "run", gh, lambda _: None)
    assert not any(
        call[0] == "edit" and call[2].get("state") == "closed" for call in gh.calls
    )
