"""End-to-end pipeline tests, including chunking and verification."""

from __future__ import annotations

from pathlib import Path

import geopandas as gpd
import numpy as np
import pytest
import shapely
from shapely import MultiPolygon, box

from geometry_repair import RepairConfig, StageSpec, default_config
from geometry_repair.errors import InputError, ValidationFailed
from geometry_repair.io import read_dataset
from geometry_repair.pipeline import (
    RepairPipeline,
    inspect_dataset,
    repair_dataset,
    verify_dataset,
)

from conftest import bowtie, make_frame, sliver


def write(frame: gpd.GeoDataFrame, path: Path) -> Path:
    """Write a frame to a GeoPackage and return its path."""
    frame.to_file(path, driver="GPKG", engine="pyogrio")
    return path


class TestRepairEndToEnd:
    """Repairing a dataset from disk to disk."""

    def test_output_is_valid(self, broken_gpkg: Path, tmp_path: Path) -> None:
        out = tmp_path / "clean.gpkg"
        report = repair_dataset(broken_gpkg, out)
        assert report.after.invalid == 0
        assert report.before.invalid > 0

    def test_output_file_is_readable(self, broken_gpkg: Path, tmp_path: Path) -> None:
        out = tmp_path / "clean.gpkg"
        report = repair_dataset(broken_gpkg, out)
        restored = read_dataset(out)
        assert len(restored) == report.after.feature_count
        assert shapely.is_valid(np.asarray(restored.geometry.values, dtype=object)).all()

    def test_attributes_are_preserved(self, broken_gpkg: Path, tmp_path: Path) -> None:
        out = tmp_path / "clean.gpkg"
        repair_dataset(broken_gpkg, out)
        restored = read_dataset(out)
        assert "name" in restored.columns
        assert "priority" in restored.columns

    def test_report_records_every_stage(self, broken_gpkg: Path, tmp_path: Path) -> None:
        report = repair_dataset(broken_gpkg, tmp_path / "clean.gpkg")
        names = [s.name for s in report.stages]
        assert names == list(default_config().stages[i].name for i in range(len(names)))
        assert report.stage("make_valid").changed > 0

    def test_no_output_path_writes_nothing(self, broken_gpkg: Path, tmp_path: Path) -> None:
        out = tmp_path / "not-written.gpkg"
        report = RepairPipeline().run(broken_gpkg, None)
        assert not out.exists()
        assert report.after.feature_count > 0

    def test_null_geometry_is_dropped(self, broken_gpkg: Path, tmp_path: Path) -> None:
        report = repair_dataset(broken_gpkg, tmp_path / "clean.gpkg")
        assert report.stage("drop_empty").dropped >= 1

    def test_missing_input_raises(self, tmp_path: Path) -> None:
        with pytest.raises(InputError):
            repair_dataset(tmp_path / "nope.gpkg", tmp_path / "out.gpkg")


class TestChunking:
    """Chunk size must not change the result."""

    def test_result_is_independent_of_chunk_size(
        self, broken_gpkg: Path, tmp_path: Path
    ) -> None:
        # Chunking is an implementation detail: every chunk size must produce
        # byte-identical output, including the stages that carry state across
        # chunk boundaries.
        results = {}
        for chunk_size in (1, 2, 3, 5, 1000):
            out = tmp_path / f"clean_{chunk_size}.gpkg"
            report = repair_dataset(
                broken_gpkg, out, config=default_config(chunk_size=chunk_size)
            )
            assert report.after.invalid == 0
            restored = read_dataset(out)
            results[chunk_size] = (
                report.after.feature_count,
                sorted(str(name) for name in restored["name"]),
                pytest.approx(restored.geometry.area.sum()),
            )

        reference = results[1000]
        for chunk_size, actual in results.items():
            assert actual == reference, f"chunk_size={chunk_size} diverged"

    def test_every_input_feature_is_accounted_for(
        self, broken_gpkg: Path, tmp_path: Path
    ) -> None:
        report = repair_dataset(broken_gpkg, tmp_path / "clean.gpkg")
        assert report.before.feature_count == 13
        assert report.after.feature_count == report.before.feature_count + sum(
            s.added - s.dropped for s in report.stages
        )

    def test_chunk_count_is_reported(self, broken_gpkg: Path, tmp_path: Path) -> None:
        report = repair_dataset(
            broken_gpkg, tmp_path / "clean.gpkg", config=default_config(chunk_size=5)
        )
        assert report.chunk_count == 3

    def test_dedupe_works_across_chunk_boundaries(self, tmp_path: Path) -> None:
        # The two duplicates land in different chunks.
        frame = make_frame([box(0, 0, 1, 1), box(5, 5, 6, 6), box(0, 0, 1, 1)])
        source = write(frame, tmp_path / "dupes.gpkg")
        report = repair_dataset(
            source, tmp_path / "clean.gpkg", config=default_config(chunk_size=1)
        )
        assert report.after.feature_count == 2

    def test_buffered_dedupe_works_across_chunks(self, tmp_path: Path) -> None:
        frame = make_frame([box(0, 0, 1, 1)] * 3, score=[1, 9, 4])
        source = write(frame, tmp_path / "dupes.gpkg")
        config = RepairConfig(
            chunk_size=1,
            stages=[
                StageSpec(
                    name="dedupe",
                    options={"tie_break_column": "score", "tie_break": "max"},
                )
            ],
        )
        out = tmp_path / "clean.gpkg"
        report = repair_dataset(source, out, config=config)
        assert report.after.feature_count == 1
        assert list(read_dataset(out)["score"]) == [9]

    def test_flushed_features_pass_through_downstream_stages(self, tmp_path: Path) -> None:
        # dedupe buffers, then explode_multipart must still see the survivors.
        multi = MultiPolygon([box(0, 0, 1, 1), box(5, 5, 6, 6)])
        source = write(make_frame([multi, multi], score=[1, 2]), tmp_path / "in.gpkg")
        config = RepairConfig(
            chunk_size=1,
            stages=[
                StageSpec(name="dedupe", options={"tie_break_column": "score",
                                                  "tie_break": "max"}),
                StageSpec(name="explode_multipart"),
            ],
        )
        out = tmp_path / "out.gpkg"
        report = repair_dataset(source, out, config=config)
        # One multipart survives deduplication, then explodes into two parts.
        assert report.after.feature_count == 2
        assert len(read_dataset(out)) == 2


class TestVerification:
    """The --verify gate."""

    def test_passes_on_repaired_output(self, broken_gpkg: Path, tmp_path: Path) -> None:
        report = repair_dataset(
            broken_gpkg, tmp_path / "clean.gpkg", config=default_config(verify=True)
        )
        assert report.verified is True

    def test_fails_when_repair_is_skipped(self, tmp_path: Path) -> None:
        source = write(make_frame([bowtie()]), tmp_path / "broken.gpkg")
        config = RepairConfig(verify=True, stages=[StageSpec(name="validate")])
        with pytest.raises(ValidationFailed, match="verification failed"):
            repair_dataset(source, tmp_path / "out.gpkg", config=config)

    def test_verification_reads_back_from_disk(self, tmp_path: Path) -> None:
        # No stages at all: whatever is written is what gets verified.
        source = write(make_frame([bowtie(), box(0, 0, 1, 1)]), tmp_path / "broken.gpkg")
        config = RepairConfig(verify=True, stages=[])
        with pytest.raises(ValidationFailed):
            repair_dataset(source, tmp_path / "out.gpkg", config=config)

    def test_no_verification_by_default(self, broken_gpkg: Path, tmp_path: Path) -> None:
        report = repair_dataset(broken_gpkg, tmp_path / "clean.gpkg")
        assert report.verified is None

    def test_idempotency_repairing_twice_changes_nothing(
        self, broken_gpkg: Path, tmp_path: Path
    ) -> None:
        first = tmp_path / "first.gpkg"
        second = tmp_path / "second.gpkg"
        report_one = repair_dataset(broken_gpkg, first, config=default_config(verify=True))
        report_two = repair_dataset(first, second, config=default_config(verify=True))
        assert report_two.before.invalid == 0
        assert report_two.after.feature_count == report_one.after.feature_count


class TestCrsHandling:
    """CRS normalization across the pipeline."""

    def test_mixed_inputs_are_normalized(self, mixed_crs_dir: Path, tmp_path: Path) -> None:
        out = tmp_path / "clean.gpkg"
        config = default_config()
        config.stages = [
            s.model_copy(update={"options": {"target": "EPSG:3857"}})
            if s.name == "normalize_crs"
            else s
            for s in config.stages
        ]
        report = repair_dataset(mixed_crs_dir, out, config=config)
        assert report.after.crs == "EPSG:3857"
        assert read_dataset(out).crs.to_authority() == ("EPSG", "3857")

    def test_source_crs_histogram_is_reported(self, mixed_crs_dir: Path, tmp_path: Path) -> None:
        report = repair_dataset(mixed_crs_dir, tmp_path / "clean.gpkg")
        assert set(report.source_crs_counts) == {"EPSG:3857", "EPSG:4326"}

    def test_target_crs_changes_output(self, broken_gpkg: Path, tmp_path: Path) -> None:
        config = default_config()
        config.stages = [
            s.model_copy(update={"options": {"target": "EPSG:4326"}})
            if s.name == "normalize_crs"
            else s
            for s in config.stages
        ]
        out = tmp_path / "wgs84.gpkg"
        repair_dataset(broken_gpkg, out, config=config)
        assert read_dataset(out).crs.to_authority() == ("EPSG", "4326")


class TestStageSelection:
    """Running a subset of stages."""

    def test_single_stage_pipeline(self, broken_gpkg: Path, tmp_path: Path) -> None:
        config = RepairConfig(stages=[StageSpec(name="drop_empty")])
        report = repair_dataset(broken_gpkg, tmp_path / "out.gpkg", config=config)
        assert [s.name for s in report.stages] == ["drop_empty"]

    def test_empty_pipeline_copies_data(self, valid_gpkg: Path, tmp_path: Path) -> None:
        out = tmp_path / "copy.gpkg"
        report = repair_dataset(valid_gpkg, out, config=RepairConfig(stages=[]))
        assert report.after.feature_count == report.before.feature_count
        assert len(read_dataset(out)) == 3

    def test_disabled_stage_does_not_run(self, broken_gpkg: Path, tmp_path: Path) -> None:
        config = default_config()
        for spec in config.stages:
            if spec.name == "dedupe":
                spec.enabled = False
        report = repair_dataset(broken_gpkg, tmp_path / "out.gpkg", config=config)
        assert report.stage("dedupe") is None

    def test_sliver_removal_via_config(self, tmp_path: Path) -> None:
        source = write(make_frame([sliver(), box(0, 0, 10, 10)]), tmp_path / "in.gpkg")
        config = RepairConfig(
            stages=[StageSpec(name="snap_slivers", options={"min_polsby_popper": 0.2})]
        )
        report = repair_dataset(source, tmp_path / "out.gpkg", config=config)
        assert report.after.feature_count == 1


class TestInspectAndVerifyHelpers:
    """The read-only helpers behind `inspect` and `verify`."""

    def test_inspect_reports_invalidity(self, broken_gpkg: Path) -> None:
        report = inspect_dataset(broken_gpkg)
        assert report.before.invalid > 0
        assert report.before.reasons

    def test_inspect_writes_nothing(self, broken_gpkg: Path, tmp_path: Path) -> None:
        before = set(tmp_path.iterdir())
        inspect_dataset(broken_gpkg)
        assert set(tmp_path.iterdir()) == before

    def test_inspect_mirrors_before_into_after(self, broken_gpkg: Path) -> None:
        report = inspect_dataset(broken_gpkg)
        assert report.after is report.before

    def test_inspect_reports_crs_counts(self, mixed_crs_dir: Path) -> None:
        report = inspect_dataset(mixed_crs_dir)
        assert set(report.source_crs_counts) == {"EPSG:3857", "EPSG:4326"}

    def test_verify_fails_on_broken_data(self, broken_gpkg: Path) -> None:
        assert verify_dataset(broken_gpkg).verified is False

    def test_verify_passes_on_clean_data(self, valid_gpkg: Path) -> None:
        assert verify_dataset(valid_gpkg).verified is True

    def test_verify_respects_chunk_size(self, broken_gpkg: Path) -> None:
        assert verify_dataset(broken_gpkg, chunk_size=2).verified is False


class TestReportTiming:
    """Timings recorded by the pipeline."""

    def test_stage_times_are_recorded(self, broken_gpkg: Path, tmp_path: Path) -> None:
        report = repair_dataset(broken_gpkg, tmp_path / "out.gpkg")
        assert all(s.seconds >= 0.0 for s in report.stages)
        assert report.total_seconds > 0.0

    def test_stage_times_accumulate_across_chunks(self, broken_gpkg: Path, tmp_path: Path) -> None:
        report = repair_dataset(
            broken_gpkg, tmp_path / "out.gpkg", config=default_config(chunk_size=2)
        )
        assert sum(s.seconds for s in report.stages) <= report.total_seconds
