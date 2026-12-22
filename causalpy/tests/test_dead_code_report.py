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
from pathlib import Path
from types import SimpleNamespace

import pytest

from scripts.dead_code_report import (
    _candidate,
    _require_unique_ids,
    _scope,
    build_report,
)


def test_candidate_identity_does_not_depend_on_line_number(tmp_path: Path) -> None:
    source = tmp_path / "example.py"
    source.write_text("def helper():\n    pass\n", encoding="utf-8")
    item = SimpleNamespace(
        name="helper",
        filename=str(source),
        first_lineno=1,
        typ="function",
        confidence=60,
    )
    first = _candidate(item, "abc123")
    source.write_text("\n" * 98 + "def helper():\n    pass\n", encoding="utf-8")
    item.first_lineno = 99
    second = _candidate(item, "abc123")

    assert first["id"] == second["id"]
    assert first["line"] == 1
    assert second["line"] == 99
    assert first["url"].endswith("#L1")


def test_scope_names_nested_definitions(tmp_path: Path) -> None:
    source = tmp_path / "example.py"
    source.write_text(
        "class Example:\n    def _helper(self):\n        pass\n", encoding="utf-8"
    )

    assert _scope(source, 3) == "Example._helper"


def test_report_fails_when_vulture_rejects_a_type_comment(tmp_path: Path) -> None:
    package = tmp_path / "causalpy"
    package.mkdir()
    (package / "bad.py").write_text("value = 1  # type:\n", encoding="utf-8")
    scripts = tmp_path / "scripts"
    scripts.mkdir()
    (scripts / "valid.py").write_text("value = 1\n", encoding="utf-8")

    with pytest.raises(ValueError, match="Vulture rejected"):
        build_report("abc123", roots=(package, scripts))


def test_candidate_identity_distinguishes_unreachable_blocks(tmp_path: Path) -> None:
    source = tmp_path / "example.py"
    source.write_text(
        "if False:\n    print('first')\nif False:\n    print('second')\n",
        encoding="utf-8",
    )
    first = SimpleNamespace(
        name="if",
        filename=str(source),
        first_lineno=1,
        last_lineno=2,
        typ="unreachable_code",
        confidence=100,
    )
    second = SimpleNamespace(
        name="if",
        filename=str(source),
        first_lineno=3,
        last_lineno=4,
        typ="unreachable_code",
        confidence=100,
    )

    assert _candidate(first, "abc123")["id"] != _candidate(second, "abc123")["id"]


def test_report_rejects_duplicate_candidate_ids() -> None:
    with pytest.raises(ValueError, match="identities are ambiguous"):
        _require_unique_ids([{"id": "same"}, {"id": "same"}])
