"""Tests for report accuracy and the three renderers."""

from __future__ import annotations

import json
import re

import numpy as np
import pytest
from rich.console import Console
from shapely import box

from geometry_repair.geometry import GeometrySnapshot
from geometry_repair.report import (
    RepairReport,
    _details_text,
    _format_number,
    render_html,
    render_json,
    render_table,
)
from geometry_repair.stages.base import StageResult, merge_details

from conftest import bowtie


def snapshot(*geometries, crs: str = "EPSG:3857") -> GeometrySnapshot:
    """Build a snapshot from geometries."""
    return GeometrySnapshot.from_geometries(np.array(list(geometries), dtype=object), crs)


@pytest.fixture
def report() -> RepairReport:
    """A populated report covering an actual repair."""
    report = RepairReport(input_path="in.gpkg", output_path="out.gpkg")
    report.before = snapshot(bowtie(), box(0, 0, 2, 2), box(0, 0, 2, 2))
    report.after = snapshot(box(0, 0, 2, 2))
    report.chunk_count = 2
    report.total_seconds = 1.25
    report.source_crs_counts = {"EPSG:3857": 2, "EPSG:4326": 1}
    report.warnings = ["something was odd"]
    report.record_stage(
        StageResult(name="make_valid", features_in=3, features_out=3, changed=1, seconds=0.5,
                    details={"attempted": 1, "repaired": 1, "method": "structure"})
    )
    report.record_stage(
        StageResult(name="dedupe", features_in=3, features_out=1, dropped=2, seconds=0.25,
                    details={"duplicates_removed": 2, "mode": "streaming"})
    )
    return report


class TestStageResultMerging:
    """Accumulating a stage's results across chunks."""

    def test_merge_sums_counters(self) -> None:
        first = StageResult(name="dedupe", features_in=10, features_out=8, dropped=2, seconds=1.0)
        second = StageResult(name="dedupe", features_in=5, features_out=4, dropped=1, seconds=0.5)
        first.merge(second)
        assert (first.features_in, first.features_out, first.dropped) == (15, 12, 3)
        assert first.seconds == pytest.approx(1.5)

    def test_merge_rejects_different_stages(self) -> None:
        with pytest.raises(ValueError, match="cannot merge"):
            StageResult(name="a").merge(StageResult(name="b"))

    def test_merge_details_sums_numbers(self) -> None:
        assert merge_details({"n": 2}, {"n": 3}) == {"n": 5}

    def test_merge_details_recurses_into_dicts(self) -> None:
        merged = merge_details(
            {"reasons": {"self_intersection": 1}}, {"reasons": {"self_intersection": 2, "x": 1}}
        )
        assert merged == {"reasons": {"self_intersection": 3, "x": 1}}

    def test_merge_details_concatenates_lists_without_duplicates(self) -> None:
        assert merge_details({"a": ["x"]}, {"a": ["x", "y"]}) == {"a": ["x", "y"]}

    def test_merge_details_overwrites_strings(self) -> None:
        assert merge_details({"method": "structure"}, {"method": "linework"})["method"] == "linework"

    def test_merge_details_keeps_booleans_boolean(self) -> None:
        # Booleans are ints in Python; summing them would be wrong.
        assert merge_details({"flag": True}, {"flag": True}) == {"flag": True}

    def test_record_stage_merges_repeat_entries(self) -> None:
        report = RepairReport()
        report.record_stage(StageResult(name="dedupe", features_in=3, dropped=1))
        report.record_stage(StageResult(name="dedupe", features_in=2, dropped=1))
        assert len(report.stages) == 1
        assert report.stage("dedupe").features_in == 5
        assert report.stage("dedupe").dropped == 2

    def test_record_stage_preserves_order(self) -> None:
        report = RepairReport()
        report.record_stage(StageResult(name="validate"))
        report.record_stage(StageResult(name="make_valid"))
        report.record_stage(StageResult(name="validate"))
        assert [s.name for s in report.stages] == ["validate", "make_valid"]

    def test_stage_lookup_returns_none_for_unknown(self) -> None:
        assert RepairReport().stage("nope") is None


class TestReportAccuracy:
    """The derived figures the report exposes."""

    def test_feature_delta(self, report: RepairReport) -> None:
        assert report.before.feature_count == 3
        assert report.after.feature_count == 1
        assert report.feature_delta == -2

    def test_invalid_counts(self, report: RepairReport) -> None:
        assert report.before.invalid == 1
        assert report.after.invalid == 0
        assert report.before.reasons == {"self_intersection": 1}

    def test_area_delta(self, report: RepairReport) -> None:
        # Before: bowtie (0) + two 2x2 squares (8). After: one square (4).
        assert report.before.total_area == pytest.approx(8.0)
        assert report.after.total_area == pytest.approx(4.0)
        assert report.area_delta == pytest.approx(-4.0)
        assert report.area_delta_pct == pytest.approx(-50.0)

    def test_area_delta_pct_handles_zero_before(self) -> None:
        assert RepairReport().area_delta_pct == 0.0

    def test_length_delta(self, report: RepairReport) -> None:
        assert report.length_delta == pytest.approx(report.after.total_length - report.before.total_length)

    def test_ok_is_true_when_output_is_clean(self, report: RepairReport) -> None:
        assert report.ok is True

    def test_ok_is_false_when_invalid_remains(self) -> None:
        report = RepairReport()
        report.after = snapshot(bowtie())
        assert report.ok is False

    def test_ok_is_false_when_verification_failed(self, report: RepairReport) -> None:
        report.verified = False
        assert report.ok is False

    def test_geometry_type_histograms(self, report: RepairReport) -> None:
        assert report.before.geometry_types == {"Polygon": 3}
        assert report.after.geometry_types == {"Polygon": 1}


class TestJsonRenderer:
    """The JSON report."""

    def test_output_is_valid_json(self, report: RepairReport) -> None:
        assert isinstance(json.loads(render_json(report)), dict)

    def test_carries_the_key_figures(self, report: RepairReport) -> None:
        payload = json.loads(render_json(report))
        assert payload["before"]["feature_count"] == 3
        assert payload["after"]["feature_count"] == 1
        assert payload["deltas"]["features"] == -2
        assert payload["before"]["reasons"]["self_intersection"] == 1

    def test_includes_every_stage(self, report: RepairReport) -> None:
        payload = json.loads(render_json(report))
        assert [s["stage"] for s in payload["stages"]] == ["make_valid", "dedupe"]
        assert payload["stages"][1]["dropped"] == 2

    def test_includes_crs_histogram_and_warnings(self, report: RepairReport) -> None:
        payload = json.loads(render_json(report))
        assert payload["source_crs_counts"] == {"EPSG:3857": 2, "EPSG:4326": 1}
        assert payload["warnings"] == ["something was odd"]

    def test_has_a_schema_version(self, report: RepairReport) -> None:
        assert json.loads(render_json(report))["schema_version"]

    def test_empty_report_serializes(self) -> None:
        assert isinstance(json.loads(render_json(RepairReport())), dict)


class TestHtmlRenderer:
    """The HTML report."""

    def test_is_a_complete_document(self, report: RepairReport) -> None:
        html = render_html(report)
        assert html.startswith("<!DOCTYPE html>")
        assert "</html>" in html

    def test_is_self_contained(self, report: RepairReport) -> None:
        html = render_html(report)
        # No external stylesheets, scripts, images, or fonts of any kind.
        assert "<link" not in html
        assert "<script" not in html
        assert "<img" not in html
        assert not re.search(r'(src|href)\s*=\s*["\']https?://', html)

    def test_styles_are_inline(self, report: RepairReport) -> None:
        assert "<style>" in render_html(report)

    def test_contains_the_key_figures(self, report: RepairReport) -> None:
        html = render_html(report)
        assert "Geometry repair report" in html
        assert "self_intersection" in html
        assert "make_valid" in html
        assert "dedupe" in html

    def test_shows_crs_histogram_when_mixed(self, report: RepairReport) -> None:
        assert "Source CRS histogram" in render_html(report)

    def test_hides_crs_histogram_when_single(self, report: RepairReport) -> None:
        report.source_crs_counts = {"EPSG:3857": 3}
        assert "Source CRS histogram" not in render_html(report)

    def test_reports_status(self, report: RepairReport) -> None:
        assert "All geometries valid" in render_html(report)
        report.verified = False
        assert "Invalid geometries remain" in render_html(report)

    def test_escapes_html_in_warnings(self) -> None:
        report = RepairReport(input_path="x.gpkg")
        report.warnings = ["<script>alert(1)</script>"]
        html = render_html(report)
        assert "<script>alert(1)</script>" not in html
        assert "&lt;script&gt;" in html

    def test_escapes_html_in_paths(self) -> None:
        report = RepairReport(input_path="<b>evil</b>.gpkg")
        assert "<b>evil</b>.gpkg" not in render_html(report)

    def test_wide_tables_scroll(self, report: RepairReport) -> None:
        assert 'class="scroll"' in render_html(report)

    def test_supports_dark_mode(self, report: RepairReport) -> None:
        assert "prefers-color-scheme: dark" in render_html(report)

    def test_empty_report_renders(self) -> None:
        assert "<!DOCTYPE html>" in render_html(RepairReport())


class TestTableRenderer:
    """The terminal renderer."""

    def render(self, report: RepairReport) -> str:
        """Render to a fixed-width string buffer."""
        console = Console(record=True, width=200, force_terminal=False)
        render_table(report, console=console)
        return console.export_text()

    def test_shows_the_main_sections(self, report: RepairReport) -> None:
        text = self.render(report)
        assert "Geometry repair summary" in text
        assert "Invalidity by reason" in text
        assert "Geometry types" in text
        assert "Stages" in text

    def test_shows_stage_names(self, report: RepairReport) -> None:
        text = self.render(report)
        assert "make_valid" in text
        assert "dedupe" in text

    def test_shows_crs_histogram_when_mixed(self, report: RepairReport) -> None:
        assert "Source CRS histogram" in self.render(report)

    def test_shows_warnings(self, report: RepairReport) -> None:
        assert "something was odd" in self.render(report)

    def test_bracketed_details_are_not_eaten_as_markup(self) -> None:
        # Square brackets are rich style markup; nested detail histograms are
        # rendered with them and must survive to the terminal.
        report = RepairReport()
        report.record_stage(
            StageResult(name="validate", details={"reasons": {"self_intersection": 2}})
        )
        text = self.render(report)
        assert "self_intersection=2" in text

    def test_bracketed_warnings_are_not_eaten_as_markup(self) -> None:
        report = RepairReport()
        report.warnings = ["odd value [bold] seen"]
        assert "[bold]" in self.render(report)

    def test_reports_verification_result(self, report: RepairReport) -> None:
        report.verified = True
        assert "Verification passed" in self.render(report)
        report.verified = False
        assert "Verification failed" in self.render(report)

    def test_renders_report_with_no_invalidity(self) -> None:
        report = RepairReport()
        report.before = snapshot(box(0, 0, 1, 1))
        report.after = snapshot(box(0, 0, 1, 1))
        assert "none" in self.render(report)

    def test_empty_report_renders(self) -> None:
        assert "Geometry repair summary" in self.render(RepairReport())


class TestFormatting:
    """Small formatting helpers."""

    @pytest.mark.parametrize(
        ("value", "expected"), [(0, "0"), (1.5, "1.5"), (1000, "1,000")]
    )
    def test_format_number(self, value: float, expected: str) -> None:
        assert _format_number(value) == expected

    def test_format_number_uses_scientific_for_extremes(self) -> None:
        assert "e" in _format_number(1e9)
        assert "e" in _format_number(1e-9)

    def test_details_text_skips_zero_and_empty(self) -> None:
        text = _details_text({"a": 0, "b": 3, "c": {}, "d": "", "e": False})
        assert text == "b=3"

    def test_details_text_renders_nested_dicts(self) -> None:
        assert _details_text({"reasons": {"x": 2}}) == "reasons[x=2]"

    def test_details_text_omits_wkt_examples(self) -> None:
        assert "POLYGON" not in _details_text({"examples": {"x": ["POLYGON ((...))"]}, "n": 1})
