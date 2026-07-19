"""Tests that guard the project's stated design invariants.

The "everything is vectorized" claim in the README is a correctness and
performance promise, so it is enforced here rather than left to review.
"""

from __future__ import annotations

import re
import subprocess
import sys
from pathlib import Path

import pytest

SRC = Path(__file__).resolve().parents[1] / "src" / "geometry_repair"
EXAMPLES = Path(__file__).resolve().parents[1] / "examples"

#: Patterns that indicate per-row iteration over a pandas or GeoPandas object.
ROW_WISE_PATTERNS = {
    ".apply(lambda": "per-row apply with a lambda",
    ".applymap(": "per-element applymap",
    ".iterrows(": "row-wise iteration with iterrows",
    ".itertuples(": "row-wise iteration with itertuples",
    ".map(lambda": "per-element map with a lambda",
}


def source_files() -> list[Path]:
    """Every Python module in the package."""
    return sorted(SRC.rglob("*.py"))


class TestNoRowWiseOperations:
    """The package must never fall back to per-row pandas operations."""

    def test_package_has_modules(self) -> None:
        assert source_files()

    @pytest.mark.parametrize("pattern,description", list(ROW_WISE_PATTERNS.items()))
    def test_pattern_is_absent(self, pattern: str, description: str) -> None:
        offenders = [
            f"{path.relative_to(SRC)}:{number}"
            for path in source_files()
            for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1)
            if pattern in line
        ]
        assert not offenders, f"{description} found at: {', '.join(offenders)}"

    def test_geoseries_apply_is_never_used(self) -> None:
        # `stage.apply(gdf, ctx)` is this package's own stage protocol and is
        # fine; what must not appear is `.apply(` on a frame, series, or
        # geometry column.
        forbidden = re.compile(r"\.(geometry|geoms|values|iloc|loc)\s*\.apply\(|gdf\.apply\(")
        offenders = [
            str(path.relative_to(SRC))
            for path in source_files()
            if forbidden.search(path.read_text(encoding="utf-8"))
        ]
        assert not offenders, f"frame-level .apply() found in: {offenders}"


class TestNoPrintInLibraryCode:
    """Library code logs; only the CLI writes to the terminal."""

    def test_no_bare_print_calls(self) -> None:
        offenders = []
        for path in source_files():
            if path.name == "cli.py":
                continue
            for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
                stripped = line.strip()
                if stripped.startswith("#"):
                    continue
                if re.search(r"(?<![\w.])print\(", line):
                    offenders.append(f"{path.relative_to(SRC)}:{number}")
        assert not offenders, f"print() found in library code at: {', '.join(offenders)}"

    def test_modules_define_a_logger(self) -> None:
        skip = {"__init__.py", "__main__.py", "errors.py"}
        for path in source_files():
            if path.name in skip:
                continue
            text = path.read_text(encoding="utf-8")
            assert "logging.getLogger" in text, f"{path.name} has no logger"


class TestPublicApiIsDocumented:
    """Every public module member carries a docstring."""

    def test_all_stages_document_apply(self) -> None:
        from geometry_repair.stages import STAGE_REGISTRY

        for name, stage_class in STAGE_REGISTRY.items():
            assert stage_class.__doc__, f"{name} has no class docstring"
            assert stage_class.apply.__doc__, f"{name}.apply has no docstring"
            assert stage_class.Options.__doc__, f"{name} options have no docstring"

    def test_every_stage_option_has_a_description(self) -> None:
        from geometry_repair.stages import STAGE_REGISTRY

        for name, stage_class in STAGE_REGISTRY.items():
            for field_name, field in stage_class.Options.model_fields.items():
                assert field.description, f"{name}.{field_name} has no description"

    def test_exported_names_all_resolve(self) -> None:
        import geometry_repair

        for name in geometry_repair.__all__:
            assert hasattr(geometry_repair, name), f"{name} is exported but missing"


@pytest.fixture(scope="module")
def example_run() -> subprocess.CompletedProcess[str]:
    """Run the bundled example once for the whole module."""
    return subprocess.run(
        [sys.executable, str(EXAMPLES / "repair_example.py")],
        capture_output=True,
        text=True,
        timeout=300,
        cwd=str(EXAMPLES),
    )


class TestExamplesRun:
    """The bundled example must actually work, with no network access."""

    def test_synthesizer_builds_broken_data(self) -> None:
        from conftest import build_broken_frame

        frame = build_broken_frame()
        assert len(frame) == 13
        assert frame.crs.to_authority() == ("EPSG", "3857")

    def test_example_script_exits_cleanly(
        self, example_run: subprocess.CompletedProcess[str]
    ) -> None:
        assert example_run.returncode == 0, example_run.stderr
        assert "invalid after" in example_run.stdout

    def test_example_produces_a_clean_dataset(
        self, example_run: subprocess.CompletedProcess[str]
    ) -> None:
        import numpy as np
        import shapely

        from geometry_repair.io import read_dataset

        assert example_run.returncode == 0, example_run.stderr
        geometries = np.asarray(
            read_dataset(EXAMPLES / "output" / "repaired.gpkg").geometry.values, dtype=object
        )
        assert shapely.is_valid(geometries).all()

    def test_example_writes_both_report_formats(
        self, example_run: subprocess.CompletedProcess[str]
    ) -> None:
        import json

        assert example_run.returncode == 0, example_run.stderr
        output = EXAMPLES / "output"
        assert (output / "report.html").read_text(encoding="utf-8").startswith("<!DOCTYPE html>")
        assert json.loads((output / "report.json").read_text(encoding="utf-8"))["ok"] is True
