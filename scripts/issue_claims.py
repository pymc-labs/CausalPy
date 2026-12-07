#!/usr/bin/env python3
"""Issue-claim checks for the assignment workflows.

Two workflows use this module. Both decide only from GitHub's own fields:
``author_association``, issue assignees, and closing references.

``assign-pr-author``: when a maintainer opens a pull request that closes an
issue with no assignee, assign the maintainer, so the issue shows as taken.
Only MEMBER, OWNER, and COLLABORATOR authors are assigned. Everyone else
still needs a maintainer to assign them first (see first_pr_assignment.py).

``issue-claim-reply``: when someone who is not a maintainer asks to take an
issue that already has an assignee or an open pull request, post one reply
that says so and points to issues that are free.

User-controlled text is read from files, not argv.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
from collections.abc import Iterable, Mapping
from pathlib import Path

from first_pr_assignment import is_skipped_bot

TRUSTED_ASSOCIATIONS = frozenset({"MEMBER", "OWNER", "COLLABORATOR"})
CLAIM_REPLY_MARKER_PREFIX = "<!-- causalpy-issue-claim-reply:"
POLICY_SECTION_URL = (
    "https://github.com/pymc-labs/CausalPy/blob/main/"
    "CONTRIBUTING.md#first-pull-requests"
)
FREE_ISSUES_URL = (
    "https://github.com/pymc-labs/CausalPy/issues"
    "?q=is%3Aissue%20is%3Aopen%20no%3Aassignee%20-linked%3Apr"
)

# Phrases people use to ask for an issue. Matching is deliberately literal:
# a missed request costs nothing, a false match posts a reply nobody needed.
_CLAIM_PATTERNS = (
    r"\bassign(?:ed)?\b[^.?!\n]{0,20}\bme\b",
    r"\bbe\s+assigned\b",
    r"\b(?:i'?d|i\s+would|i'?m|i\s+am)\s+(?:like|love|happy|keen|interested|willing|glad)\s+(?:to|in)\s+(?:work(?:ing)?\s+on|tak(?:e|ing)|pick(?:ing)?\s+up|tackl(?:e|ing)|fix(?:ing)?|handl(?:e|ing)|contribut(?:e|ing)\s+to)\b",
    r"\b(?:can|could|may)\s+i\s+(?:work\s+on|take|pick\s+up|tackle|fix|handle|be\s+assigned)\b",
    r"\bi\s*(?:will|'ll|can)\s+(?:work\s+on|take|pick\s+up|tackle|fix|handle)\s+(?:this|it)\b",
    r"\bis\s+(?:this|it)\s+(?:issue\s+)?(?:still\s+)?(?:open|available|free|taken)\b",
)
_CLAIM_REQUEST = re.compile("|".join(_CLAIM_PATTERNS), re.IGNORECASE)


def is_trusted(association: str) -> bool:
    """Return whether ``association`` is a maintainer role."""
    return association in TRUSTED_ASSOCIATIONS


def issues_to_assign(
    *,
    author: str,
    actor: str,
    author_association: str,
    issues: Iterable[Mapping[str, object]],
) -> list[int]:
    """Return closing issues to assign to a pull request's author.

    ``issues`` are closing references loaded from this repository. Only a
    maintainer author is assigned, and only to an open issue with no
    assignee. An issue that already has an assignee is left alone.
    """
    if not author or is_skipped_bot(actor) or is_skipped_bot(author):
        return []
    if not is_trusted(author_association):
        return []
    numbers: list[int] = []
    for issue in issues:
        if _is_pull_request(issue) or issue.get("state") != "open":
            continue
        if _assignee_logins(issue):
            continue
        number = issue.get("number")
        if isinstance(number, int):
            numbers.append(number)
    return sorted(numbers)


def is_claim_request(text: str) -> bool:
    """Return whether ``text`` asks to take or be assigned an issue."""
    return bool(_CLAIM_REQUEST.search(text))


def claim_reply_marker(login: str) -> str:
    """Return the marker that makes one reply per commenter per issue."""
    return f"{CLAIM_REPLY_MARKER_PREFIX}{login.casefold()} -->"


def should_reply_to_claim(
    *,
    commenter: str,
    association: str,
    comment_body: str,
    issue: Mapping[str, object],
    open_pull_requests: Iterable[int],
    existing_comment_bodies: Iterable[str],
) -> bool:
    """Return whether to tell ``commenter`` the issue is already taken."""
    if not commenter or is_skipped_bot(commenter) or is_trusted(association):
        return False
    if _is_pull_request(issue) or issue.get("state") != "open":
        return False
    if not is_claim_request(comment_body):
        return False
    folded = commenter.casefold()
    assignees = [login.casefold() for login in _assignee_logins(issue)]
    if folded in assignees:
        return False
    if not assignees and not list(open_pull_requests):
        return False
    marker = claim_reply_marker(commenter)
    return not any(marker in body for body in existing_comment_bodies)


def claim_reply(
    *, commenter: str, assigned: bool, open_pull_requests: Iterable[int]
) -> str:
    """Return the reply for a request to take an issue that is taken."""
    pulls = sorted(open_pull_requests)
    reasons: list[str] = []
    if assigned:
        reasons.append("it already has an assignee")
    if pulls:
        refs = ", ".join(f"#{number}" for number in pulls)
        noun = "pull request" if len(pulls) == 1 else "pull requests"
        reasons.append(f"{noun} {refs} will close it")
    paragraphs = [
        (
            "Thank you for offering to help. This issue is already being "
            f"worked on: {' and '.join(reasons)}."
        ),
        (
            "Issues that are free to pick up are the open ones with no "
            f"assignee and no linked pull request ([search]({FREE_ISSUES_URL})). "
            "Comment on one with your plan and wait for a maintainer to assign "
            "you before you open a pull request. The policy is in "
            f"[CONTRIBUTING.md]({POLICY_SECTION_URL})."
        ),
        claim_reply_marker(commenter),
    ]
    return "\n\n".join(paragraphs) + "\n"


def _is_pull_request(issue: Mapping[str, object]) -> bool:
    return "pull_request" in issue and issue.get("pull_request") is not None


def _assignee_logins(issue: Mapping[str, object]) -> list[str]:
    raw = issue.get("assignees") or []
    if not isinstance(raw, list):
        raise ValueError("issue assignees must be a list")
    logins: list[str] = []
    for assignee in raw:
        if isinstance(assignee, str):
            logins.append(assignee)
        elif isinstance(assignee, dict) and isinstance(assignee.get("login"), str):
            logins.append(assignee["login"])
        else:
            raise ValueError("issue assignee must be a login or an object with login")
    return logins


def _read_json(path: str) -> object:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _read_object(path: str) -> dict[str, object]:
    payload = _read_json(path)
    if not isinstance(payload, dict):
        raise ValueError(f"{path} must hold a JSON object")
    return payload


def _read_list(path: str) -> list[object]:
    payload = _read_json(path)
    if not isinstance(payload, list):
        raise ValueError(f"{path} must hold a JSON list")
    return payload


def _command_assign(args: argparse.Namespace) -> int:
    issues = _read_list(args.issues_file)
    if not all(isinstance(item, dict) for item in issues):
        raise ValueError("issues payload must be a JSON list of objects")
    numbers = issues_to_assign(
        author=args.author,
        actor=args.actor,
        author_association=args.association,
        issues=[item for item in issues if isinstance(item, dict)],
    )
    json.dump(numbers, sys.stdout)
    sys.stdout.write("\n")
    return 0


def _command_claim_reply(args: argparse.Namespace) -> int:
    issue = _read_object(args.issue_file)
    pulls = [int(str(number)) for number in _read_list(args.pulls_file)]
    comments = [str(body) for body in _read_list(args.comments_file)]
    body = Path(args.comment_file).read_text(encoding="utf-8")
    reply = should_reply_to_claim(
        commenter=args.commenter,
        association=args.association,
        comment_body=body,
        issue=issue,
        open_pull_requests=pulls,
        existing_comment_bodies=comments,
    )
    result: dict[str, object] = {"reply": reply}
    if reply:
        result["body"] = claim_reply(
            commenter=args.commenter,
            assigned=bool(_assignee_logins(issue)),
            open_pull_requests=pulls,
        )
    json.dump(result, sys.stdout)
    sys.stdout.write("\n")
    return 0


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)

    assign = commands.add_parser("issues-to-assign")
    assign.add_argument("--issues-file", required=True)
    assign.add_argument("--author", default="")
    assign.add_argument("--actor", default="")
    assign.add_argument("--association", default="")
    assign.set_defaults(func=_command_assign)

    claim = commands.add_parser("claim-reply")
    claim.add_argument("--issue-file", required=True)
    claim.add_argument("--pulls-file", required=True)
    claim.add_argument("--comments-file", required=True)
    claim.add_argument("--comment-file", required=True)
    claim.add_argument("--commenter", default="")
    claim.add_argument("--association", default="")
    claim.set_defaults(func=_command_claim_reply)
    return parser


def main(argv: list[str] | None = None) -> int:
    """Run a subcommand. Logins and roles may also come from the environment."""
    args = _parser().parse_args(argv)
    if args.command == "issues-to-assign":
        args.author = args.author or _env("PR_AUTHOR")
        args.actor = args.actor or _env("PR_ACTOR")
        args.association = args.association or _env("PR_ASSOCIATION")
    else:
        args.commenter = args.commenter or _env("COMMENTER")
        args.association = args.association or _env("COMMENTER_ASSOCIATION")
    try:
        return args.func(args)
    except (OSError, ValueError, json.JSONDecodeError) as exc:
        print(f"issue_claims: {exc}", file=sys.stderr)
        return 1


def _env(name: str) -> str:
    return os.environ.get(name, "")


if __name__ == "__main__":
    raise SystemExit(main())
