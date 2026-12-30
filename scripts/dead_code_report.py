"""Build a stable, review-oriented Vulture report for CausalPy sources."""

from __future__ import annotations

import argparse
import ast
import hashlib
import json
import sys
from pathlib import Path

import vulture

ROOTS = (Path("causalpy"), Path("scripts"))


def _relative_path(filename: str) -> Path:
    path = Path(filename).resolve()
    try:
        return path.relative_to(Path.cwd())
    except ValueError:
        return path


def _source_files(roots: tuple[Path, ...]) -> list[Path]:
    files: list[Path] = []
    for root in roots:
        if not root.is_dir():
            raise ValueError(f"Scan root does not exist: {root}")
        root_files = list(root.rglob("*.py"))
        if not root_files:
            raise ValueError(f"No Python files found under scan root: {root}")
        files.extend(root_files)
    for path in files:
        ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    return sorted(files)


def _scope(path: Path, line: int) -> str:
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    scopes: list[tuple[int, str]] = []

    def visit(node: ast.AST, parents: list[str]) -> None:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            name = node.name
            if node.lineno <= line <= getattr(node, "end_lineno", node.lineno):
                scopes.append((len(parents) + 1, ".".join([*parents, name])))
                for child in ast.iter_child_nodes(node):
                    visit(child, [*parents, name])
            return
        for child in ast.iter_child_nodes(node):
            visit(child, parents)

    visit(tree, [])
    return max(scopes, default=(0, ""))[1]


def _source_fingerprint(path: Path, first_line: int, last_line: int) -> str:
    lines = path.read_text(encoding="utf-8").splitlines()
    span = " ".join(line.strip() for line in lines[first_line - 1 : last_line])
    digest = hashlib.sha256(span.encode()).hexdigest()[:16]
    preceding_matches = sum(
        " ".join(
            line.strip() for line in lines[index : index + last_line - first_line + 1]
        )
        == span
        for index in range(0, first_line - 1)
    )
    return f"{digest}:{preceding_matches + 1}"


def _candidate(item: vulture.Item, revision: str) -> dict[str, object]:
    path = _relative_path(item.filename)
    scope = _scope(path, item.first_lineno)
    identity = {
        "path": path.as_posix(),
        "scope": scope,
        "kind": item.typ,
        "symbol": item.name,
    }
    if item.typ == "unreachable_code":
        identity["node"] = _source_fingerprint(
            path, item.first_lineno, item.last_lineno
        )
    candidate_id = hashlib.sha256(
        json.dumps(identity, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()[:16]
    return {
        "id": candidate_id,
        **identity,
        "line": item.first_lineno,
        "confidence": item.confidence,
        "url": f"https://github.com/pymc-labs/CausalPy/blob/{revision}/{path.as_posix()}#L{item.first_lineno}",
    }


def _require_unique_ids(candidates: list[dict[str, object]]) -> None:
    ids = [candidate["id"] for candidate in candidates]
    if len(ids) != len(set(ids)):
        raise ValueError(
            "Candidate identities are ambiguous; refusing to publish an incomplete report"
        )


def build_report(revision: str, roots: tuple[Path, ...] = ROOTS) -> dict[str, object]:
    files = _source_files(roots)
    scanner = vulture.Vulture()
    scanner.scavenge([str(path) for path in files])
    if scanner.exit_code == vulture.core.ExitCode.InvalidInput:
        raise ValueError("Vulture rejected one or more scan inputs")
    findings = scanner.get_unused_code(min_confidence=0)
    full_scan = [
        {
            "path": _relative_path(item.filename).as_posix(),
            "line": item.first_lineno,
            "name": item.name,
            "kind": item.typ,
            "confidence": item.confidence,
        }
        for item in findings
    ]
    selected = []
    for item in findings:
        path = _relative_path(item.filename)
        if not path.as_posix().startswith("causalpy/") or path.as_posix().startswith(
            "causalpy/tests/"
        ):
            continue
        underscored = item.name.startswith("_") and not item.name.startswith("__")
        eligible_kind = item.typ in {"function", "method", "class"}
        if item.confidence == 100 or (eligible_kind and underscored):
            selected.append(_candidate(item, revision))
    _require_unique_ids(selected)
    return {
        "schema_version": 1,
        "revision": revision,
        "roots": [root.as_posix() for root in roots],
        "scanned_file_count": len(files),
        "full_scan": full_scan,
        "candidates": sorted(
            selected, key=lambda row: (row["path"], row["line"], row["symbol"])
        ),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--revision", default="HEAD", help="commit used for source links"
    )
    parser.add_argument("--format", choices=("json", "markdown"), default="markdown")
    args = parser.parse_args()
    try:
        report = build_report(args.revision)
    except (OSError, SyntaxError, ValueError) as exc:
        print(f"dead-code scan failed: {exc}", file=sys.stderr)
        return 1
    if args.format == "json":
        json.dump(report, sys.stdout, indent=2)
        print()
    else:
        print(f"# Vulture scan at `{report['revision']}`")
        print(
            f"\nScanned {report['scanned_file_count']} Python files; {len(report['full_scan'])} total findings."
        )
        print("\n## Full scan")
        for item in report["full_scan"]:
            print(
                f"- `{item['path']}:{item['line']}` {item['kind']} `{item['name']}` ({item['confidence']}%)"
            )
        print("\n## Review candidates")
        for item in report["candidates"]:
            print(
                f"- [{item['path']}:{item['line']}]({item['url']}) `{item['kind']}` `{item['symbol']}` ({item['confidence']}%) — `{item['id']}`"
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
