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


def _managed(
    issues: list[dict[str, Any]], title: str, marker: str
) -> dict[str, Any] | None:
    return next(
        (
            issue
            for issue in issues
            if issue.get("title") == title
            and issue.get("user", {}).get("login") == "github-actions[bot]"
            and marker in issue.get("body", "")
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
    lines = [
        REVIEW_MARKER,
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
    lines.extend(["", "### Candidates", ""])
    if candidates:
        lines.extend(
            f"- [{c['path']}:{c['line']}]({c['url']}) `{c['kind']}` `{c['symbol']}` ({c['confidence']}%) — `{c['id']}`"
            for c in candidates
        )
    else:
        lines.append("No review candidates.")
    lines.extend(
        [
            "",
            "### Full scan",
            "",
            f"{report['scanned_file_count']} files; {len(report['full_scan'])} findings. See [workflow run]({run_url}) for the complete report.",
            "",
            f"<!-- candidates-json:{json.dumps(candidates, sort_keys=True)} -->",
        ]
    )
    return "\n".join(lines)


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
        return self.api("issues?state=all&per_page=100")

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
        (
            gh.edit(issue["number"], body=body)
            if issue
            else gh.create(FAILURE_TITLE, body)
        )
        return
    assert report is not None
    body = _markdown(report, run_url, _managed(issues, REVIEW_TITLE, REVIEW_MARKER))
    summary(
        f"Dead-code scan succeeded at `{report['revision']}` with {len(report['candidates'])} candidates. {run_url}"
    )
    if manual:
        return
    review = _managed(issues, REVIEW_TITLE, REVIEW_MARKER)
    if report["candidates"]:
        if not body:
            pass
        elif review:
            gh.edit(review["number"], body=body)
        else:
            gh.create(REVIEW_TITLE, body)
    elif review:
        gh.edit(review["number"], state="closed")
    failure = _managed(issues, FAILURE_TITLE, FAILURE_MARKER)
    if failure:
        gh.edit(failure["number"], state="closed")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--failed", action="store_true")
    args = parser.parse_args()
    manual = os.environ.get("GITHUB_EVENT_NAME") == "workflow_dispatch"
    run_url = f"{os.environ['GITHUB_SERVER_URL']}/{os.environ['GITHUB_REPOSITORY']}/actions/runs/{os.environ['GITHUB_RUN_ID']}"
    summary_path = Path(os.environ["GITHUB_STEP_SUMMARY"])
    try:
        report = (
            None
            if args.failed
            else json.loads(Path("dead-code-report.json").read_text())
        )
        update(
            report,
            args.failed,
            manual,
            run_url,
            GitHub(os.environ["GITHUB_REPOSITORY"]),
            lambda text: summary_path.write_text(text + "\n"),
        )
    except Exception as exc:
        error_text = str(exc)
        update(
            None,
            True,
            manual,
            run_url,
            GitHub(os.environ["GITHUB_REPOSITORY"]),
            lambda text: summary_path.write_text(text + f"\n\n{error_text}\n"),
        )
        if not manual:
            raise
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
