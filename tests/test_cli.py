"""CLI tests, with particular attention to the documented exit codes."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import yaml
from typer.testing import CliRunner

from geometry_repair.cli import app
from geometry_repair.errors import (
    EXIT_CONFIG,
    EXIT_INVALID_GEOMETRY,
    EXIT_OK,
    EXIT_USAGE,
)
from geometry_repair.io import read_dataset

from conftest import bowtie, make_frame

runner = CliRunner()


@pytest.fixture
def broken_source(tmp_path: Path) -> Path:
    """A tiny dataset containing one invalid geometry."""
    from shapely import box

    path = tmp_path / "broken.gpkg"
    make_frame([bowtie(), box(20, 20, 21, 21)], name=["bad", "good"]).to_file(
        path, driver="GPKG", engine="pyogrio"
    )
    return path


class TestRunCommand:
    """`geometry-repair run`."""

    def test_repairs_and_exits_zero(self, broken_source: Path, tmp_path: Path) -> None:
        out = tmp_path / "clean.gpkg"
        result = runner.invoke(app, ["run", str(broken_source), str(out)])
        assert result.exit_code == EXIT_OK
        assert out.exists()

    def test_output_is_valid(self, broken_source: Path, tmp_path: Path) -> None:
        import shapely
        import numpy as np

        out = tmp_path / "clean.gpkg"
        runner.invoke(app, ["run", str(broken_source), str(out)])
        geometries = np.asarray(read_dataset(out).geometry.values, dtype=object)
        assert shapely.is_valid(geometries).all()

    def test_verify_succeeds_on_repaired_output(
        self, broken_source: Path, tmp_path: Path
    ) -> None:
        result = runner.invoke(
            app, ["run", str(broken_source), str(tmp_path / "clean.gpkg"), "--verify"]
        )
        assert result.exit_code == EXIT_OK

    def test_verify_fails_when_repair_is_skipped(
        self, broken_source: Path, tmp_path: Path
    ) -> None:
        result = runner.invoke(
            app,
            [
                "run", str(broken_source), str(tmp_path / "out.gpkg"),
                "--only", "validate", "--verify",
            ],
        )
        assert result.exit_code == EXIT_INVALID_GEOMETRY

    def test_missing_input_exits_config_error(self, tmp_path: Path) -> None:
        result = runner.invoke(
            app, ["run", str(tmp_path / "nope.gpkg"), str(tmp_path / "out.gpkg")]
        )
        assert result.exit_code == EXIT_CONFIG

    def test_missing_arguments_exit_usage(self) -> None:
        assert runner.invoke(app, ["run"]).exit_code == EXIT_USAGE

    def test_unknown_stage_in_only_is_an_error(
        self, broken_source: Path, tmp_path: Path
    ) -> None:
        result = runner.invoke(
            app,
            ["run", str(broken_source), str(tmp_path / "out.gpkg"), "--only", "teleport"],
        )
        assert result.exit_code != EXIT_OK

    def test_unknown_report_format_is_an_error(
        self, broken_source: Path, tmp_path: Path
    ) -> None:
        result = runner.invoke(
            app,
            ["run", str(broken_source), str(tmp_path / "out.gpkg"), "--report", "runes"],
        )
        assert result.exit_code != EXIT_OK

    def test_skip_disables_a_stage(self, broken_source: Path, tmp_path: Path) -> None:
        result = runner.invoke(
            app,
            [
                "run", str(broken_source), str(tmp_path / "out.gpkg"),
                "--skip", "dedupe", "--report", "json",
            ],
        )
        payload = json.loads(result.stdout)
        assert "dedupe" not in [s["stage"] for s in payload["stages"]]

    def test_only_runs_a_single_stage(self, broken_source: Path, tmp_path: Path) -> None:
        result = runner.invoke(
            app,
            [
                "run", str(broken_source), str(tmp_path / "out.gpkg"),
                "--only", "make_valid", "--report", "json",
            ],
        )
        payload = json.loads(result.stdout)
        assert [s["stage"] for s in payload["stages"]] == ["make_valid"]

    def test_target_crs_flag(self, broken_source: Path, tmp_path: Path) -> None:
        out = tmp_path / "wgs84.gpkg"
        result = runner.invoke(
            app, ["run", str(broken_source), str(out), "--target-crs", "EPSG:4326"]
        )
        assert result.exit_code == EXIT_OK
        assert read_dataset(out).crs.to_authority() == ("EPSG", "4326")

    def test_assume_crs_flag_handles_crs_less_input(self, tmp_path: Path) -> None:
        from shapely import box

        source = tmp_path / "nocrs.parquet"
        make_frame([box(0, 0, 1, 1)], crs=None).to_parquet(source)
        out = tmp_path / "out.gpkg"
        result = runner.invoke(
            app, ["run", str(source), str(out), "--assume-crs", "EPSG:4326"]
        )
        assert result.exit_code == EXIT_OK
        assert read_dataset(out).crs.to_authority() == ("EPSG", "4326")

    def test_crs_less_input_fails_without_assume(self, tmp_path: Path) -> None:
        from shapely import box

        source = tmp_path / "nocrs.parquet"
        make_frame([box(0, 0, 1, 1)], crs=None).to_parquet(source)
        result = runner.invoke(app, ["run", str(source), str(tmp_path / "out.gpkg")])
        assert result.exit_code == EXIT_CONFIG

    def test_min_area_flag_removes_slivers(self, tmp_path: Path) -> None:
        from shapely import box

        from conftest import sliver

        source = tmp_path / "slivers.gpkg"
        make_frame([sliver(), box(0, 0, 10, 10)]).to_file(
            source, driver="GPKG", engine="pyogrio"
        )
        out = tmp_path / "out.gpkg"
        result = runner.invoke(
            app, ["run", str(source), str(out), "--min-area", "1.0", "--report", "json"]
        )
        assert json.loads(result.stdout)["after"]["feature_count"] == 1

    def test_chunk_size_flag(self, broken_source: Path, tmp_path: Path) -> None:
        result = runner.invoke(
            app,
            [
                "run", str(broken_source), str(tmp_path / "out.gpkg"),
                "--chunk-size", "1", "--report", "json",
            ],
        )
        assert json.loads(result.stdout)["chunk_count"] == 2

    def test_config_file_is_honoured(self, broken_source: Path, tmp_path: Path) -> None:
        config = tmp_path / "pipeline.yaml"
        config.write_text(
            yaml.safe_dump({"stages": ["drop_empty", "make_valid"]}), encoding="utf-8"
        )
        result = runner.invoke(
            app,
            [
                "run", str(broken_source), str(tmp_path / "out.gpkg"),
                "--config", str(config), "--report", "json",
            ],
        )
        payload = json.loads(result.stdout)
        assert [s["stage"] for s in payload["stages"]] == ["drop_empty", "make_valid"]

    def test_bad_config_file_exits_config_error(
        self, broken_source: Path, tmp_path: Path
    ) -> None:
        config = tmp_path / "bad.yaml"
        config.write_text(yaml.safe_dump({"stages": ["teleport"]}), encoding="utf-8")
        result = runner.invoke(
            app,
            ["run", str(broken_source), str(tmp_path / "out.gpkg"), "--config", str(config)],
        )
        assert result.exit_code == EXIT_CONFIG


class TestReportOutput:
    """Report formats and destinations."""

    def test_json_to_stdout_is_parseable(self, broken_source: Path, tmp_path: Path) -> None:
        result = runner.invoke(
            app,
            ["run", str(broken_source), str(tmp_path / "out.gpkg"), "--report", "json"],
        )
        payload = json.loads(result.stdout)
        assert payload["before"]["invalid"] == 1
        assert payload["after"]["invalid"] == 0

    def test_html_to_stdout(self, broken_source: Path, tmp_path: Path) -> None:
        result = runner.invoke(
            app,
            ["run", str(broken_source), str(tmp_path / "out.gpkg"), "--report", "html"],
        )
        assert result.stdout.startswith("<!DOCTYPE html>")

    def test_html_to_file(self, broken_source: Path, tmp_path: Path) -> None:
        report = tmp_path / "report.html"
        runner.invoke(
            app,
            [
                "run", str(broken_source), str(tmp_path / "out.gpkg"),
                "--report", "html", "--report-path", str(report),
            ],
        )
        assert report.read_text(encoding="utf-8").startswith("<!DOCTYPE html>")

    def test_json_to_file(self, broken_source: Path, tmp_path: Path) -> None:
        report = tmp_path / "report.json"
        runner.invoke(
            app,
            [
                "run", str(broken_source), str(tmp_path / "out.gpkg"),
                "--report", "json", "--report-path", str(report),
            ],
        )
        assert json.loads(report.read_text(encoding="utf-8"))["ok"] is True

    def test_table_is_the_default(self, broken_source: Path, tmp_path: Path) -> None:
        result = runner.invoke(app, ["run", str(broken_source), str(tmp_path / "out.gpkg")])
        assert "Geometry repair summary" in result.stdout

    def test_table_mode_writes_json_sidecar(self, broken_source: Path, tmp_path: Path) -> None:
        report = tmp_path / "sidecar.json"
        runner.invoke(
            app,
            [
                "run", str(broken_source), str(tmp_path / "out.gpkg"),
                "--report-path", str(report),
            ],
        )
        assert json.loads(report.read_text(encoding="utf-8"))["ok"] is True


class TestInspectCommand:
    """`geometry-repair inspect`."""

    def test_exits_zero_even_on_broken_data(self, broken_source: Path) -> None:
        result = runner.invoke(app, ["inspect", str(broken_source)])
        assert result.exit_code == EXIT_OK

    def test_reports_invalidity(self, broken_source: Path) -> None:
        result = runner.invoke(app, ["inspect", str(broken_source), "--report", "json"])
        payload = json.loads(result.stdout)
        assert payload["before"]["invalid"] == 1
        assert payload["before"]["reasons"]["self_intersection"] == 1

    def test_writes_no_output_dataset(self, broken_source: Path, tmp_path: Path) -> None:
        before = set(tmp_path.iterdir())
        runner.invoke(app, ["inspect", str(broken_source)])
        assert set(tmp_path.iterdir()) == before

    def test_missing_input_exits_config_error(self, tmp_path: Path) -> None:
        result = runner.invoke(app, ["inspect", str(tmp_path / "nope.gpkg")])
        assert result.exit_code == EXIT_CONFIG


class TestVerifyCommand:
    """`geometry-repair verify`, the CI gate."""

    def test_exits_three_on_invalid_geometry(self, broken_source: Path) -> None:
        result = runner.invoke(app, ["verify", str(broken_source)])
        assert result.exit_code == EXIT_INVALID_GEOMETRY

    def test_exits_zero_on_clean_data(self, valid_gpkg: Path) -> None:
        result = runner.invoke(app, ["verify", str(valid_gpkg)])
        assert result.exit_code == EXIT_OK

    def test_verifies_repaired_output(self, broken_source: Path, tmp_path: Path) -> None:
        out = tmp_path / "clean.gpkg"
        runner.invoke(app, ["run", str(broken_source), str(out)])
        assert runner.invoke(app, ["verify", str(out)]).exit_code == EXIT_OK

    def test_missing_input_exits_config_error(self, tmp_path: Path) -> None:
        result = runner.invoke(app, ["verify", str(tmp_path / "nope.gpkg")])
        assert result.exit_code == EXIT_CONFIG

    def test_json_report(self, broken_source: Path) -> None:
        result = runner.invoke(app, ["verify", str(broken_source), "--report", "json"])
        assert json.loads(result.stdout)["verified"] is False


class TestStagesCommand:
    """`geometry-repair stages`."""

    def test_lists_every_stage(self) -> None:
        result = runner.invoke(app, ["stages"])
        assert result.exit_code == EXIT_OK
        for name in ("validate", "make_valid", "normalize_crs", "snap_slivers", "dedupe"):
            assert name in result.stdout

    def test_shows_options_for_one_stage(self) -> None:
        result = runner.invoke(app, ["stages", "dedupe"])
        assert "tie_break_column" in result.stdout
        assert "min_iou" in result.stdout

    def test_unknown_stage_exits_usage(self) -> None:
        assert runner.invoke(app, ["stages", "teleport"]).exit_code == EXIT_USAGE

    def test_yaml_output_is_loadable(self, tmp_path: Path) -> None:
        result = runner.invoke(app, ["stages", "--yaml"])
        payload = yaml.safe_load(result.stdout)
        assert "stages" in payload
        assert payload["stages"][0]["name"] == "drop_empty"

    def test_yaml_output_round_trips_as_a_config(self, tmp_path: Path) -> None:
        from geometry_repair.config import load_config

        config = tmp_path / "generated.yaml"
        config.write_text(runner.invoke(app, ["stages", "--yaml"]).stdout, encoding="utf-8")
        assert len(load_config(config).stages) == 9


class TestVersionCommand:
    """`geometry-repair version`."""

    def test_prints_a_version(self) -> None:
        from geometry_repair import __version__

        result = runner.invoke(app, ["version"])
        assert result.exit_code == EXIT_OK
        assert __version__ in result.stdout


class TestHelp:
    """Help text."""

    def test_top_level_help_documents_exit_codes(self) -> None:
        result = runner.invoke(app, ["--help"])
        assert "Exit codes" in result.stdout

    def test_no_arguments_shows_help(self) -> None:
        assert runner.invoke(app, []).exit_code != EXIT_OK

    @pytest.mark.parametrize("command", ["run", "inspect", "verify", "stages"])
    def test_each_command_has_help(self, command: str) -> None:
        result = runner.invoke(app, [command, "--help"])
        assert result.exit_code == EXIT_OK
