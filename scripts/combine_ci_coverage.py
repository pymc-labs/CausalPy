"""Combine the two mandatory branch-coverage inputs from one CI environment."""

from pathlib import Path

from coverage import CoverageData


def combine(directory: Path) -> None:
    """Read both inputs strictly. A partial report could still exceed the 80% floor."""
    combined = CoverageData()
    combined.erase()
    for suite in ("ordinary", "correctness"):
        path = directory / suite / "coverage-data"
        if not path.is_file():
            raise FileNotFoundError(path)
        data = CoverageData(basename=str(path))
        data.read()
        if not data.has_arcs() or not any(data.arcs(f) for f in data.measured_files()):
            raise ValueError(f"Missing branch coverage from {suite}")
        combined.update(data)
    combined.write()


if __name__ == "__main__":
    combine(Path("coverage-inputs"))
