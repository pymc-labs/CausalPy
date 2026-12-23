"""Maintain the bot-owned weekly dead-code review issues."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any

REVIEW_TITLE = "Weekly dead-code review"
FAILURE_TITLE = "Weekly dead-code scan failing"
REVIEW_MARKER = "<!-- causalpy-weekly-dead-code-review -->"
FAILURE_MARKER = "<!-- causalpy-weekly-dead-code-failure -->"
GENERATED_START = "<!-- dead-code-generated:start -->"
GENERATED_END = "<!-- dead-code-generated:end -->"


def _managed(
    issues: list[dict[str, Any]], title: str, marker: str
) -> dict[str, Any] | None:
    return next(
        (
            issue
            for issue in issues
            if issue.get("user", {}).get("login") == "github-actions[bot]"
            and not issue.get("pull_request")
            and marker in (issue.get("body") or "")
        ),
        None,
    )


def _markdown(
    report: dict[str, Any], run_url: str, previous: dict[str, Any] | None
) -> str:
    candidates = report["candidates"]
    current = {item["id"]: item for item in candidates}
    old: dict[str, Any] = {}
    if previous:
        try:
            old = {
                item["id"]: item
                for item in json.loads(
                    previous["body"]
                    .split("<!-- candidates-json:", 1)[1]
                    .split("-->", 1)[0]
                )
            }
        except (IndexError, ValueError, TypeError):
            old = {}
    added, removed = current.keys() - old.keys(), old.keys() - current.keys()
    previous_body = previous.get("body", "") if previous else ""
    prefix = previous_body.split(GENERATED_START, 1)[0].strip()
    human_notes = (
        previous_body.split(GENERATED_END, 1)[-1].strip()
        if GENERATED_END in previous_body
        else ""
    )
    lines = [
        REVIEW_MARKER,
        GENERATED_START,
        f"Weekly Vulture review for [`{report['revision'][:12]}`]({run_url}).",
        "",
        "Reproduce with `uv run make dead-code`.",
    ]
    if previous and not added and not removed:
        return ""  # Same stable identities: preserve issue, including human notes.
    if previous:
        lines.extend(
            ["", "### Changes", "", f"Added: {len(added)}; removed: {len(removed)}."]
        )
        lines.extend(
            f"- Added `{current[key]['symbol']}` ({current[key]['path']}:{current[key]['line']})"
            for key in sorted(added)
        )
        lines.extend(
            f"- Removed `{old[key]['symbol']}` ({old[key]['path']}:{old[key].get('line', '?')})"
            for key in sorted(removed)
        )
    lines.extend(["", "### Candidates", ""])
    if candidates:
        lines.extend(
            f"- [{c['path']}:{c['line']}]({c['url']}) `{c['kind']}` `{c['symbol']}` ({c['confidence']}%) — `{c['id']}`"
            for c in candidates
        )
    else:
        lines.append("No review candidates.")
    if prefix:
        lines[:1] = [prefix, ""]
    lines.extend(
        [
            "",
            "### Full scan",
            "",
            f"{report['scanned_file_count']} files; {len(report['full_scan'])} findings. See [workflow run]({run_url}) for the complete report.",
            "",
            f"<!-- candidates-json:{json.dumps(candidates, sort_keys=True)} -->",
            GENERATED_END,
        ]
    )
    return "\n".join([*lines, *(["", human_notes] if human_notes else [])])


class GitHub:
    def __init__(self, repo: str):
        self.repo = repo

    def api(
        self, endpoint: str, method: str = "GET", data: dict[str, Any] | None = None
    ) -> Any:
        cmd = ["gh", "api", f"repos/{self.repo}/{endpoint}", "--method", method]
        if data is not None:
            cmd.extend(["--input", "-"])
        result = subprocess.run(
            cmd,
            input=json.dumps(data) if data is not None else None,
            text=True,
            capture_output=True,
            check=True,
        )
        return json.loads(result.stdout) if result.stdout else None

    def issues(self) -> list[dict[str, Any]]:
        result: list[dict[str, Any]] = []
        page = 1
        while True:
            batch = self.api(f"issues?state=all&per_page=100&page={page}")
            result.extend(batch)
            if len(batch) < 100:
                return result
            page += 1

    def create(self, title: str, body: str) -> None:
        self.api("issues", "POST", {"title": title, "body": body})

    def edit(self, number: int, **data: Any) -> None:
        self.api(f"issues/{number}", "PATCH", data)


def update(
    report: dict[str, Any] | None,
    failed: bool,
    manual: bool,
    run_url: str,
    gh: Any,
    summary: Callable[[str], None],
) -> None:
    issues = gh.issues() if not manual else []
    if failed:
        summary(f"Dead-code scan failed. {run_url}")
        if manual:
            return
        issue = _managed(issues, FAILURE_TITLE, FAILURE_MARKER)
        body = f"{FAILURE_MARKER}\nThe weekly dead-code scan failed. See [workflow run]({run_url})."
        if issue:
            if issue.get("state") != "open":
                gh.edit(issue["number"], state="open")
            gh.edit(issue["number"], body=body)
        else:
            gh.create(FAILURE_TITLE, body)
        return
    assert report is not None
    _validate_report(report)
    body = _markdown(report, run_url, _managed(issues, REVIEW_TITLE, REVIEW_MARKER))
    summary(
        f"Dead-code scan succeeded at `{report['revision']}` with {len(report['candidates'])} candidates. {run_url}"
    )
    if manual:
        return
    review = _managed(issues, REVIEW_TITLE, REVIEW_MARKER)
    if report["candidates"]:
        if not body and review.get("state") != "open":
            gh.edit(review["number"], state="open")
        elif not body:
            pass
        elif review:
            gh.edit(review["number"], body=body, state="open")
        else:
            gh.create(REVIEW_TITLE, body)
    elif review and review.get("state") == "open":
        gh.edit(review["number"], state="closed")
    failure = _managed(issues, FAILURE_TITLE, FAILURE_MARKER)
    if failure and failure.get("state") == "open":
        gh.edit(failure["number"], state="closed")


def _validate_report(
    report: dict[str, Any], expected_revision: str | None = None
) -> None:
    if (
        report.get("schema_version") != 1
        or not isinstance(report.get("revision"), str)
        or len(report["revision"]) != 40
    ):
        raise ValueError("Invalid dead-code report metadata")
    if expected_revision and report["revision"] != expected_revision:
        raise ValueError("Report revision does not match workflow revision")
    if (
        report.get("roots") != ["causalpy", "scripts"]
        or not isinstance(report.get("scanned_file_count"), int)
        or report["scanned_file_count"] <= 0
    ):
        raise ValueError("Invalid or incomplete scan")
    if not isinstance(report.get("candidates"), list) or not isinstance(
        report.get("full_scan"), list
    ):
        raise ValueError("Invalid dead-code findings")
    ids: set[str] = set()
    findings = report["full_scan"]
    if any(
        not isinstance(item, dict)
        or not {"path", "line", "name", "kind", "confidence"} <= item.keys()
        for item in findings
    ):
        raise ValueError("Malformed full scan findings")

    def eligible(item: dict[str, Any]) -> bool:
        name = item["name"]
        return (
            item["path"].startswith("causalpy/")
            and not item["path"].startswith("causalpy/tests/")
            and (
                item["confidence"] == 100
                or (
                    item["kind"] in {"function", "method", "class"}
                    and name.startswith("_")
                    and not name.startswith("__")
                )
            )
        )

    expected_rows = sorted(
        (item["path"], item["line"], item["name"], item["kind"], item["confidence"])
        for item in findings
        if eligible(item)
    )
    actual_rows = sorted(
        (item["path"], item["line"], item["symbol"], item["kind"], item["confidence"])
        for item in report["candidates"]
        if isinstance(item, dict)
    )
    if expected_rows != actual_rows:
        raise ValueError("Candidate list does not match full scan")
    for candidate in report["candidates"]:
        if (
            not isinstance(candidate, dict)
            or not {
                "id",
                "path",
                "scope",
                "kind",
                "symbol",
                "line",
                "confidence",
                "url",
            }
            <= candidate.keys()
            or not isinstance(candidate["line"], int)
        ):
            raise ValueError("Malformed candidate")
        if candidate["id"] in ids:
            raise ValueError("Duplicate candidate identity")
        ids.add(candidate["id"])


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--failed", action="store_true")
    args = parser.parse_args()
    manual = os.environ.get("GITHUB_EVENT_NAME") == "workflow_dispatch"
    run_url = f"{os.environ['GITHUB_SERVER_URL']}/{os.environ['GITHUB_REPOSITORY']}/actions/runs/{os.environ['GITHUB_RUN_ID']}"
    summary_path = Path(os.environ["GITHUB_STEP_SUMMARY"])
    report = None
    invalid_report = False
    report_error = ""
    if not args.failed:
        try:
            report = json.loads(Path("dead-code-report.json").read_text())
            _validate_report(report, os.environ.get("GITHUB_SHA"))
        except (
            OSError,
            json.JSONDecodeError,
            ValueError,
            KeyError,
            AttributeError,
            TypeError,
        ) as exc:
            report_error = f"Dead-code report invalid: {exc}\n\n"
            invalid_report = True
    update(
        report,
        args.failed or invalid_report,
        manual,
        run_url,
        GitHub(os.environ["GITHUB_REPOSITORY"]),
        lambda text: summary_path.write_text(report_error + text + "\n"),
    )
    return int(args.failed or invalid_report)


if __name__ == "__main__":
    sys.exit(main())
