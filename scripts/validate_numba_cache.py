"""Check a locally produced PyTensor Numba cache before publishing it on main.

Numba writes its index and object separately. Two xdist workers can pick the
same object filename for different overloads. Check the saved signatures in
a fresh process. If Numba changes its private format, skip the cache upload.
Only read pickles produced in this trusted job, never downloaded artifacts.
"""

import pickle
from pathlib import Path

import numba


def validate_cache(directory: Path) -> None:
    """Reject incomplete snapshots and indexes pointing at the wrong overload."""
    objects = set(directory.glob("*.nbc"))
    if not objects:
        raise ValueError("No Numba objects to publish")
    for index in directory.glob("*.nbi"):
        with index.open("rb") as stream:
            version = pickle.load(stream)
            if version != numba.__version__:
                raise ValueError(f"Wrong Numba version in {index.name}")
            _, entries = pickle.load(stream)
        for (signature, target, _), name in entries.items():
            path = directory / name
            if path not in objects or path.with_suffix("").with_suffix(".nbi") != index:
                raise ValueError(f"Invalid reference to {name} in {index.name}")
            objects.remove(path)
            # Numba CompileResult._reduce stores the compiled signature at 3.
            with path.open("rb") as stream:
                compiled = pickle.load(stream)[3]
            if target[1:] != ("generic", "") or compiled.args != signature:
                raise ValueError(f"Unexpected target or signature in {name}")
    if objects:
        raise ValueError(f"Found {len(objects)} unindexed Numba objects")


if __name__ == "__main__":
    validate_cache(Path.home() / ".pytensor" / "numba")
