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
"""Publication checks for the ordinary suite's Numba cache."""

import pickle
from types import SimpleNamespace

import numba
import pytest

from scripts.validate_numba_cache import validate_cache


def test_validate_numba_overloads(tmp_path):
    """An index and its objects must agree even when both writes completed."""
    target = ("x86_64-unknown-linux-gnu", "generic", "")
    entries = {}
    for i, dtype in enumerate(("float32", "float64"), start=1):
        name = f"graph.py312.{i}.nbc"
        args = (dtype,)
        entries[args, target, ()] = name
        payload = (None, None, None, SimpleNamespace(args=args))
        (tmp_path / name).write_bytes(pickle.dumps(payload))
    with (tmp_path / "graph.py312.nbi").open("wb") as stream:
        pickle.dump(numba.__version__, stream)
        pickle.dump((0, entries), stream)

    validate_cache(tmp_path)

    first = tmp_path / "graph.py312.1.nbc"
    second = tmp_path / "graph.py312.2.nbc"
    first.write_bytes(second.read_bytes())
    with pytest.raises(ValueError, match="signature"):
        validate_cache(tmp_path)

    first.unlink()
    with pytest.raises(ValueError, match="Invalid reference"):
        validate_cache(tmp_path)
