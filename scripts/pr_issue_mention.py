#!/usr/bin/env python3
"""Issue-relation mentions for the pull-request reminder workflow.

A qualifying mention is a relation word next to a same-repository issue
reference in the pull request body. Closing keywords count. So do
``Towards``, ``Related to``, ``Partial``, ``Addresses``, and ``Implements``.
The title and commit messages are ignored. A bare ``#123`` is not enough.

The workflow passes the body as a file. This module does not read that
text from the shell.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

POLICY_COMMENT_MARKER = "<!-- causalpy-pr-issue-mention -->"

# Same substring checks as .github/workflows/welcome.yml.
BOT_ACTOR_MARKERS = ("[bot]", "dependabot", "renovate")

_NAME = r"[A-Za-z0-9_.-]+"
_RELATION = (
    r"(?:close[sd]?|fix(?:e[sd])?|resolve[sd]?|towards?|related|partial|"
    r"address(?:es)?|implement(?:s)?)"
)
_RELATED_REFERENCE = re.compile(
    r"(?<![A-Za-z0-9_])"
    rf"{_RELATION}"
    r"(?:[ \t]*:[ \t]*|[ \t]+)"
    r"(?:(?:to|on|for)[ \t]+)?"
    r"(?:"
    r"https?://(?:www\.)?github\.com/"
    rf"(?P<url_owner>{_NAME})/(?P<url_repo>{_NAME})/issues/(?P<url_num>\d+)(?!/)"
    r"|"
    rf"(?P<qual_owner>{_NAME})/(?P<qual_repo>{_NAME})#(?P<qual_num>\d+)"
    r"|"
    r"#(?P<num>\d+)"
    r")"
    r"\b",
    re.IGNORECASE,
)


def related_issue_numbers(text: str, *, owner: str, repo: str) -> frozenset[int]:
    """Return same-repo issue numbers the body relates with a relation word."""
    expected_owner = owner.casefold()
    expected_repo = repo.casefold()
    found: set[int] = set()
    for match in _RELATED_REFERENCE.finditer(text):
        number = _number_for_this_repo(match, expected_owner, expected_repo)
        if number is not None:
            found.add(number)
    return frozenset(found)


def should_comment(text: str, *, owner: str, repo: str) -> bool:
    """Return whether the body is missing a qualifying issue relation."""
    return not related_issue_numbers(text, owner=owner, repo=repo)


def is_skipped_bot(actor: str) -> bool:
    """Return whether ``actor`` matches the welcome-workflow bot skip."""
    return any(marker in actor for marker in BOT_ACTOR_MARKERS)


def policy_comment() -> str:
    """Return the one comment posted when the body has no issue relation."""
    paragraphs = [
        "This is an automated reminder from CausalPy maintainers.",
        "Please edit this pull request body so it names a CausalPy issue and how this change relates to it. Use `Fixes #123` if this completes the issue, or `Towards #123` (or `Related to #123`) if this is partial progress on a larger or meta issue.",
        "A bare `#123` is not enough. References to other repositories do not count.",
    ]
    paragraphs.append(POLICY_COMMENT_MARKER)
    return "\n\n".join(paragraphs) + "\n"


def _number_for_this_repo(
    match: re.Match[str], expected_owner: str, expected_repo: str
) -> int | None:
    url_number = match.group("url_num")
    if url_number:
        if not _same_repo(
            match.group("url_owner"),
            match.group("url_repo"),
            expected_owner,
            expected_repo,
        ):
            return None
        return int(url_number)
    qual_number = match.group("qual_num")
    if qual_number:
        if not _same_repo(
            match.group("qual_owner"),
            match.group("qual_repo"),
            expected_owner,
            expected_repo,
        ):
            return None
        return int(qual_number)
    return int(match.group("num"))


def _same_repo(owner: str, repo: str, expected_owner: str, expected_repo: str) -> bool:
    return owner.casefold() == expected_owner and repo.casefold() == expected_repo


def _read_text(path: str) -> str:
    return Path(path).read_text(encoding="utf-8")


def _command_related_issues(args: argparse.Namespace) -> int:
    numbers = sorted(
        related_issue_numbers(
            _read_text(args.body_file), owner=args.owner, repo=args.repo
        )
    )
    json.dump(numbers, sys.stdout)
    sys.stdout.write("\n")
    return 0


def _command_should_comment(args: argparse.Namespace) -> int:
    comment = should_comment(
        _read_text(args.body_file), owner=args.owner, repo=args.repo
    )
    json.dump({"comment": comment}, sys.stdout)
    sys.stdout.write("\n")
    return 0


def _command_policy_comment(_args: argparse.Namespace) -> int:
    sys.stdout.write(policy_comment())
    return 0


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    related = sub.add_parser("related-issues", help="Print related issue numbers")
    related.add_argument("--body-file", required=True)
    related.add_argument("--owner", required=True)
    related.add_argument("--repo", required=True)
    related.set_defaults(func=_command_related_issues)
    should = sub.add_parser("should-comment", help="Print whether to comment")
    should.add_argument("--body-file", required=True)
    should.add_argument("--owner", required=True)
    should.add_argument("--repo", required=True)
    should.set_defaults(func=_command_should_comment)
    comment = sub.add_parser("policy-comment", help="Print the reminder comment")
    comment.set_defaults(func=_command_policy_comment)
    return parser


def main(argv: list[str] | None = None) -> int:
    """Run a subcommand. User-controlled text is read from files, not argv."""
    parser = _parser()
    args = parser.parse_args(argv)
    try:
        return args.func(args)
    except OSError as error:
        print(error, file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
