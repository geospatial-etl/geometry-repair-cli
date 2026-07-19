"""Behavioural tests for each repair stage on crafted broken geometries."""

from __future__ import annotations

import numpy as np
import pytest
import shapely
from shapely import LineString, MultiPolygon, Point, Polygon, box

from geometry_repair.errors import ConfigError, InputError, ValidationFailed
from geometry_repair.stages import (
    STAGE_REGISTRY,
    CloseRingsStage,
    DedupeStage,
    DropEmptyStage,
    ExplodeMultipartStage,
    Force2DStage,
    MakeValidStage,
    NormalizeCrsStage,
    SnapSliversStage,
    StageContext,
    ValidateStage,
    build_stage,
)

from conftest import bowtie, make_frame, sliver, too_few_points


@pytest.fixture
def ctx() -> StageContext:
    """A fresh stage context."""
    return StageContext()


def geoms(gdf) -> np.ndarray:
    """Return a frame's geometries as an object array."""
    return np.asarray(gdf.geometry.values, dtype=object)


class TestValidateStage:
    """The validate stage classifies without changing anything."""

    def test_reports_reasons(self, ctx: StageContext) -> None:
        frame = make_frame([bowtie(), box(0, 0, 1, 1), too_few_points()])
        out, result = ValidateStage().apply(frame, ctx)
        assert result.details["reasons"] == {"self_intersection": 1, "too_few_points": 1}
        assert result.details["invalid"] == 2
        assert result.details["valid"] == 1

    def test_does_not_modify_geometry(self, ctx: StageContext) -> None:
        frame = make_frame([bowtie()])
        out, result = ValidateStage().apply(frame, ctx)
        assert out.geometry.iloc[0].equals_exact(frame.geometry.iloc[0], 0.0)
        assert result.changed == 0
        assert result.dropped == 0

    def test_fail_policy_raises(self, ctx: StageContext) -> None:
        stage = build_stage("validate", {"on_invalid": "fail"})
        with pytest.raises(ValidationFailed, match="self_intersection"):
            stage.apply(make_frame([bowtie()]), ctx)

    def test_fail_policy_passes_on_valid_data(self, ctx: StageContext) -> None:
        stage = build_stage("validate", {"on_invalid": "fail"})
        out, result = stage.apply(make_frame([box(0, 0, 1, 1)]), ctx)
        assert result.details["invalid"] == 0

    def test_warn_policy_records_warning(self, ctx: StageContext) -> None:
        stage = build_stage("validate", {"on_invalid": "warn"})
        stage.apply(make_frame([bowtie()]), ctx)
        assert any("self_intersection" in w for w in ctx.warnings)

    def test_collects_wkt_examples(self, ctx: StageContext) -> None:
        stage = build_stage("validate", {"max_examples": 1})
        _, result = stage.apply(make_frame([bowtie(), bowtie((50, 50))]), ctx)
        examples = result.details["examples"]
        assert len(examples["self_intersection"]) == 1
        assert examples["self_intersection"][0].startswith("POLYGON")

    def test_example_wkt_is_truncated(self, ctx: StageContext) -> None:
        stage = build_stage("validate", {"max_examples": 1, "example_wkt_chars": 30})
        _, result = stage.apply(make_frame([bowtie()]), ctx)
        assert len(result.details["examples"]["self_intersection"][0]) <= 30

    def test_no_examples_when_disabled(self, ctx: StageContext) -> None:
        stage = build_stage("validate", {"max_examples": 0})
        _, result = stage.apply(make_frame([bowtie()]), ctx)
        assert "examples" not in result.details

    def test_rejects_unknown_option(self) -> None:
        with pytest.raises(ConfigError):
            build_stage("validate", {"nonsense": True})

    def test_rejects_bad_policy(self) -> None:
        with pytest.raises(ConfigError):
            build_stage("validate", {"on_invalid": "explode"})


class TestMakeValidStage:
    """The make_valid stage repairs geometry."""

    def test_repairs_bowtie(self, ctx: StageContext) -> None:
        frame = make_frame([bowtie()])
        out, result = MakeValidStage().apply(frame, ctx)
        assert shapely.is_valid(geoms(out)).all()
        assert result.details["attempted"] == 1
        assert result.details["repaired"] == 1

    def test_bowtie_gains_area(self, ctx: StageContext) -> None:
        # An invalid bow-tie measures zero area; the repaired pair of triangles
        # measures the real thing.
        frame = make_frame([bowtie(size=2.0)])
        out, _ = MakeValidStage().apply(frame, ctx)
        assert shapely.area(geoms(out)[0]) == pytest.approx(2.0)

    def test_leaves_valid_geometry_untouched(self, ctx: StageContext) -> None:
        frame = make_frame([box(0, 0, 1, 1)])
        out, result = MakeValidStage().apply(frame, ctx)
        assert result.details["attempted"] == 0
        assert out.geometry.iloc[0].equals_exact(frame.geometry.iloc[0], 0.0)

    def test_linework_method_preserves_edges(self, ctx: StageContext) -> None:
        stage = build_stage("make_valid", {"method": "linework"})
        out, result = stage.apply(make_frame([bowtie()]), ctx)
        assert result.details["method"] == "linework"
        assert shapely.is_valid(geoms(out)).all()

    def test_structure_method_is_default(self, ctx: StageContext) -> None:
        _, result = MakeValidStage().apply(make_frame([bowtie()]), ctx)
        assert result.details["method"] == "structure"

    def test_collapsed_geometry_dropped_by_default(self, ctx: StageContext) -> None:
        # A zero-area degenerate polygon collapses to nothing under `structure`.
        frame = make_frame([too_few_points(), box(0, 0, 1, 1)])
        out, result = MakeValidStage().apply(frame, ctx)
        assert len(out) == 1
        assert result.dropped == 1

    def test_collapsed_geometry_kept_under_keep_policy(self, ctx: StageContext) -> None:
        stage = build_stage("make_valid", {"on_collapse": "keep"})
        out, result = stage.apply(make_frame([too_few_points(), box(0, 0, 1, 1)]), ctx)
        assert len(out) == 2
        assert result.dropped == 0

    def test_nan_coordinates_dropped(self, ctx: StageContext) -> None:
        frame = make_frame([Point(float("nan"), float("nan")), box(0, 0, 1, 1)])
        out, result = MakeValidStage().apply(frame, ctx)
        assert len(out) == 1
        assert result.details["nan_coord_features"] == 1

    def test_nan_coordinates_kept_when_disabled(self, ctx: StageContext) -> None:
        stage = build_stage("make_valid", {"drop_nan_coords": False, "on_collapse": "keep"})
        out, _ = stage.apply(make_frame([Point(float("nan"), float("nan"))]), ctx)
        assert len(out) == 1

    def test_buffer_zero_fallback_is_recorded(self, ctx: StageContext) -> None:
        stage = build_stage("make_valid", {"buffer_zero_fallback": True})
        _, result = stage.apply(make_frame([bowtie()]), ctx)
        assert "buffer_zero_fallback_used" in result.details

    def test_missing_geometry_survives_without_error(self, ctx: StageContext) -> None:
        stage = build_stage("make_valid", {"on_collapse": "keep"})
        out, _ = stage.apply(make_frame([None, box(0, 0, 1, 1)]), ctx)
        assert len(out) == 2

    def test_empty_frame(self, ctx: StageContext) -> None:
        frame = make_frame([])
        out, result = MakeValidStage().apply(frame, ctx)
        assert len(out) == 0
        assert result.features_in == 0


class TestNormalizeCrsStage:
    """The normalize_crs stage reprojects and records source CRS."""

    def test_reprojects_to_target(self, ctx: StageContext) -> None:
        stage = build_stage("normalize_crs", {"target": "EPSG:4326"})
        frame = make_frame([box(0, 0, 1000, 1000)], crs="EPSG:3857")
        out, result = stage.apply(frame, ctx)
        assert out.crs.to_authority() == ("EPSG", "4326")
        assert result.details["reprojected"] == 1

    def test_no_op_when_already_in_target(self, ctx: StageContext) -> None:
        stage = build_stage("normalize_crs", {"target": "EPSG:3857"})
        out, result = stage.apply(make_frame([box(0, 0, 1, 1)], crs="EPSG:3857"), ctx)
        assert result.details["reprojected"] == 0
        assert result.changed == 0

    def test_adopts_first_crs_when_no_target(self, ctx: StageContext) -> None:
        stage = NormalizeCrsStage()
        stage.apply(make_frame([box(0, 0, 1, 1)], crs="EPSG:3857"), ctx)
        assert ctx.target_crs.to_authority() == ("EPSG", "3857")

    def test_second_chunk_reprojected_onto_adopted_target(self, ctx: StageContext) -> None:
        stage = NormalizeCrsStage()
        stage.apply(make_frame([box(0, 0, 1, 1)], crs="EPSG:3857"), ctx)
        out, _ = stage.apply(make_frame([box(0, 0, 1, 1)], crs="EPSG:4326"), ctx)
        assert out.crs.to_authority() == ("EPSG", "3857")

    def test_missing_crs_fails_by_default(self, ctx: StageContext) -> None:
        with pytest.raises(InputError, match="no CRS"):
            NormalizeCrsStage().apply(make_frame([box(0, 0, 1, 1)], crs=None), ctx)

    def test_missing_crs_assumed_when_configured(self, ctx: StageContext) -> None:
        stage = build_stage(
            "normalize_crs",
            {"on_missing_crs": "assume", "assume_crs": "EPSG:4326", "target": "EPSG:4326"},
        )
        out, _ = stage.apply(make_frame([box(0, 0, 1, 1)], crs=None), ctx)
        assert out.crs.to_authority() == ("EPSG", "4326")
        assert any("assuming" in w for w in ctx.warnings)

    def test_assume_without_crs_is_an_error(self, ctx: StageContext) -> None:
        stage = build_stage("normalize_crs", {"on_missing_crs": "assume"})
        with pytest.raises(InputError, match="assume_crs"):
            stage.apply(make_frame([box(0, 0, 1, 1)], crs=None), ctx)

    def test_source_crs_histogram_accumulates(self, ctx: StageContext) -> None:
        stage = build_stage("normalize_crs", {"target": "EPSG:3857"})
        stage.apply(make_frame([box(0, 0, 1, 1)] * 3, crs="EPSG:3857"), ctx)
        stage.apply(make_frame([box(0, 0, 1, 1)] * 2, crs="EPSG:4326"), ctx)
        assert ctx.source_crs_counts == {"EPSG:3857": 3, "EPSG:4326": 2}

    def test_round_trip_preserves_area_approximately(self, ctx: StageContext) -> None:
        stage = build_stage("normalize_crs", {"target": "EPSG:4326"})
        frame = make_frame([box(0, 0, 1000, 1000)], crs="EPSG:3857")
        out, _ = stage.apply(frame, ctx)
        back = out.to_crs("EPSG:3857")
        assert back.geometry.iloc[0].area == pytest.approx(1_000_000, rel=1e-6)


class TestSnapSliversStage:
    """The snap_slivers stage reduces precision and removes slivers."""

    def test_grid_snapping_rounds_coordinates(self, ctx: StageContext) -> None:
        stage = build_stage("snap_slivers", {"grid_size": 1.0})
        frame = make_frame([Polygon([(0.4, 0.4), (2.6, 0.4), (2.6, 2.6), (0.4, 2.6)])])
        out, result = stage.apply(frame, ctx)
        coords = shapely.get_coordinates(geoms(out)[0])
        assert np.allclose(coords, np.round(coords))
        assert result.details["snapped"] == 1

    def test_snapping_reports_zero_when_already_on_grid(self, ctx: StageContext) -> None:
        stage = build_stage("snap_slivers", {"grid_size": 1.0})
        _, result = stage.apply(make_frame([box(0, 0, 2, 2)]), ctx)
        assert result.details["snapped"] == 0

    def test_min_area_drops_small_polygon(self, ctx: StageContext) -> None:
        stage = build_stage("snap_slivers", {"min_area": 1.0})
        frame = make_frame([box(0, 0, 0.5, 0.5), box(10, 10, 20, 20)])
        out, result = stage.apply(frame, ctx)
        assert len(out) == 1
        assert result.details["sliver_parts_removed"] == 1

    def test_polsby_popper_drops_sliver_but_keeps_square(self, ctx: StageContext) -> None:
        stage = build_stage("snap_slivers", {"min_polsby_popper": 0.2})
        frame = make_frame([sliver(), box(0, 0, 10, 10)])
        out, _ = stage.apply(frame, ctx)
        assert len(out) == 1
        assert out.geometry.iloc[0].area == pytest.approx(100.0)

    def test_removes_only_the_sliver_part_of_a_multipolygon(self, ctx: StageContext) -> None:
        stage = build_stage("snap_slivers", {"min_area": 1.0})
        multi = MultiPolygon([box(0, 0, 10, 10), box(50, 50, 50.1, 50.1)])
        out, result = stage.apply(make_frame([multi]), ctx)
        assert result.details["sliver_parts_removed"] == 1
        assert len(out) == 1
        assert out.geometry.iloc[0].area == pytest.approx(100.0)

    def test_keeps_multipolygon_parts_that_pass(self, ctx: StageContext) -> None:
        stage = build_stage("snap_slivers", {"min_area": 1.0})
        multi = MultiPolygon([box(0, 0, 10, 10), box(50, 50, 60, 60)])
        out, result = stage.apply(make_frame([multi]), ctx)
        assert result.details.get("sliver_parts_removed", 0) == 0
        assert out.geometry.iloc[0].area == pytest.approx(200.0)

    def test_non_polygonal_geometry_is_never_filtered(self, ctx: StageContext) -> None:
        stage = build_stage("snap_slivers", {"min_area": 1000.0, "min_polsby_popper": 0.9})
        out, _ = stage.apply(make_frame([LineString([(0, 0), (1, 1)]), Point(5, 5)]), ctx)
        assert len(out) == 2

    def test_all_thresholds_zero_is_a_no_op(self, ctx: StageContext) -> None:
        frame = make_frame([sliver(), box(0, 0, 1, 1)])
        out, result = SnapSliversStage().apply(frame, ctx)
        assert len(out) == 2
        assert result.changed == 0

    def test_remove_repeated_points(self, ctx: StageContext) -> None:
        stage = build_stage("snap_slivers", {"remove_repeated_points_tolerance": 0.5})
        # Two vertices 0.1 apart collapse under a 0.5 tolerance.
        frame = make_frame([Polygon([(0, 0), (5, 0), (5.1, 0), (5, 5), (0, 5)])])
        _, result = stage.apply(frame, ctx)
        assert result.details["repeated_points_removed"] >= 1

    def test_emptied_features_dropped(self, ctx: StageContext) -> None:
        stage = build_stage("snap_slivers", {"min_area": 1e9})
        out, result = stage.apply(make_frame([box(0, 0, 1, 1)]), ctx)
        assert len(out) == 0
        assert result.details["emptied_dropped"] == 1

    def test_snapping_keeps_geometry_valid(self, ctx: StageContext) -> None:
        stage = build_stage("snap_slivers", {"grid_size": 0.5})
        out, _ = stage.apply(make_frame([box(0, 0, 10, 10), box(1.1, 1.1, 3.3, 3.3)]), ctx)
        assert shapely.is_valid(geoms(out)).all()

    def test_empty_frame(self, ctx: StageContext) -> None:
        out, result = SnapSliversStage().apply(make_frame([]), ctx)
        assert len(out) == 0


class TestExplodeMultipartStage:
    """The explode_multipart stage splits collections."""

    def test_splits_multipolygon(self, ctx: StageContext) -> None:
        multi = MultiPolygon([box(0, 0, 1, 1), box(5, 5, 6, 6)])
        out, result = ExplodeMultipartStage().apply(make_frame([multi]), ctx)
        assert len(out) == 2
        assert result.added == 1
        assert result.details["multipart_features"] == 1

    def test_copies_attributes_to_every_part(self, ctx: StageContext) -> None:
        multi = MultiPolygon([box(0, 0, 1, 1), box(5, 5, 6, 6)])
        frame = make_frame([multi], name=["parcel-a"])
        out, _ = ExplodeMultipartStage().apply(frame, ctx)
        assert list(out["name"]) == ["parcel-a", "parcel-a"]

    def test_single_part_geometry_untouched(self, ctx: StageContext) -> None:
        out, result = ExplodeMultipartStage().apply(make_frame([box(0, 0, 1, 1)]), ctx)
        assert len(out) == 1
        assert result.added == 0
        assert result.details["multipart_features"] == 0

    def test_records_source_index_when_configured(self, ctx: StageContext) -> None:
        stage = build_stage("explode_multipart", {"index_column": "src"})
        multi = MultiPolygon([box(0, 0, 1, 1), box(5, 5, 6, 6)])
        out, _ = stage.apply(make_frame([box(9, 9, 10, 10), multi]), ctx)
        assert list(out["src"]) == [0, 1, 1]

    def test_preserves_total_area(self, ctx: StageContext) -> None:
        multi = MultiPolygon([box(0, 0, 2, 2), box(5, 5, 8, 8)])
        out, _ = ExplodeMultipartStage().apply(make_frame([multi]), ctx)
        assert out.geometry.area.sum() == pytest.approx(4 + 9)


class TestCloseRingsStage:
    """The close_rings stage handles unclosed rings."""

    def test_valid_polygon_is_untouched(self, ctx: StageContext) -> None:
        out, result = CloseRingsStage().apply(make_frame([box(0, 0, 1, 1)]), ctx)
        assert result.details["unclosed_found"] == 0
        assert result.changed == 0

    def test_report_only_never_modifies(self, ctx: StageContext) -> None:
        stage = build_stage("close_rings", {"report_only": True})
        frame = make_frame([box(0, 0, 1, 1)])
        out, result = stage.apply(frame, ctx)
        assert result.details["rings_closed"] == 0
        assert out.geometry.iloc[0].equals_exact(frame.geometry.iloc[0], 0.0)

    def test_handles_polygons_with_holes(self, ctx: StageContext) -> None:
        shell = [(0, 0), (10, 0), (10, 10), (0, 10)]
        hole = [(2, 2), (4, 2), (4, 4), (2, 4)]
        out, result = CloseRingsStage().apply(make_frame([Polygon(shell, [hole])]), ctx)
        assert result.details["unclosed_found"] == 0
        assert out.geometry.iloc[0].area == pytest.approx(100 - 4)

    def test_handles_non_polygonal_input(self, ctx: StageContext) -> None:
        out, result = CloseRingsStage().apply(
            make_frame([Point(0, 0), LineString([(0, 0), (1, 1)])]), ctx
        )
        assert len(out) == 2
        assert result.details["unclosed_found"] == 0

    def test_handles_missing_geometry(self, ctx: StageContext) -> None:
        out, result = CloseRingsStage().apply(make_frame([None]), ctx)
        assert len(out) == 1


class TestDropEmptyStage:
    """The drop_empty stage removes null and empty geometry."""

    def test_drops_null_geometry(self, ctx: StageContext) -> None:
        out, result = DropEmptyStage().apply(make_frame([None, box(0, 0, 1, 1)]), ctx)
        assert len(out) == 1
        assert result.details["missing"] == 1

    def test_drops_empty_geometry(self, ctx: StageContext) -> None:
        out, result = DropEmptyStage().apply(make_frame([Polygon(), box(0, 0, 1, 1)]), ctx)
        assert len(out) == 1
        assert result.details["empty"] == 1

    def test_keeps_null_when_disabled(self, ctx: StageContext) -> None:
        stage = build_stage("drop_empty", {"drop_missing": False})
        out, _ = stage.apply(make_frame([None, box(0, 0, 1, 1)]), ctx)
        assert len(out) == 2

    def test_keeps_empty_when_disabled(self, ctx: StageContext) -> None:
        stage = build_stage("drop_empty", {"drop_empty": False})
        out, _ = stage.apply(make_frame([Polygon(), box(0, 0, 1, 1)]), ctx)
        assert len(out) == 2

    def test_nothing_to_drop(self, ctx: StageContext) -> None:
        out, result = DropEmptyStage().apply(make_frame([box(0, 0, 1, 1)]), ctx)
        assert len(out) == 1
        assert result.dropped == 0


class TestForce2DStage:
    """The force_2d stage flattens Z and M ordinates."""

    def test_drops_z(self, ctx: StageContext) -> None:
        raised = Polygon([(0, 0, 5), (1, 0, 5), (1, 1, 5), (0, 1, 5)])
        out, result = Force2DStage().apply(make_frame([raised]), ctx)
        assert shapely.get_coordinate_dimension(geoms(out)[0]) == 2
        assert result.details["flattened"] == 1

    def test_two_dimensional_input_untouched(self, ctx: StageContext) -> None:
        out, result = Force2DStage().apply(make_frame([box(0, 0, 1, 1)]), ctx)
        assert result.details["flattened"] == 0
        assert result.changed == 0

    def test_preserves_planar_area(self, ctx: StageContext) -> None:
        raised = Polygon([(0, 0, 5), (2, 0, 5), (2, 2, 5), (0, 2, 5)])
        out, _ = Force2DStage().apply(make_frame([raised]), ctx)
        assert out.geometry.iloc[0].area == pytest.approx(4.0)

    def test_handles_missing_geometry(self, ctx: StageContext) -> None:
        out, _ = Force2DStage().apply(make_frame([None]), ctx)
        assert len(out) == 1

    def test_takes_no_options(self) -> None:
        with pytest.raises(ConfigError):
            build_stage("force_2d", {"anything": 1})


class TestDedupeStage:
    """The dedupe stage removes duplicate features."""

    def test_removes_exact_duplicate(self, ctx: StageContext) -> None:
        frame = make_frame([box(0, 0, 1, 1), box(0, 0, 1, 1), box(5, 5, 6, 6)])
        out, result = DedupeStage().apply(frame, ctx)
        assert len(out) == 2
        assert result.dropped == 1

    def test_matches_across_vertex_order(self, ctx: StageContext) -> None:
        a = Polygon([(0, 0), (1, 0), (1, 1), (0, 1)])
        b = Polygon([(1, 1), (1, 0), (0, 0), (0, 1)])
        out, _ = DedupeStage().apply(make_frame([a, b]), ctx)
        assert len(out) == 1

    def test_keeps_distinct_geometry(self, ctx: StageContext) -> None:
        out, result = DedupeStage().apply(
            make_frame([box(0, 0, 1, 1), box(0, 0, 2, 2)]), ctx
        )
        assert len(out) == 2
        assert result.dropped == 0

    def test_deduplicates_across_chunks(self, ctx: StageContext) -> None:
        stage = DedupeStage()
        first, _ = stage.apply(make_frame([box(0, 0, 1, 1)]), ctx)
        second, result = stage.apply(make_frame([box(0, 0, 1, 1)]), ctx)
        assert len(first) == 1
        assert len(second) == 0
        assert result.dropped == 1

    def test_streaming_mode_keeps_first(self, ctx: StageContext) -> None:
        frame = make_frame([box(0, 0, 1, 1), box(0, 0, 1, 1)], name=["first", "second"])
        out, result = DedupeStage().apply(frame, ctx)
        assert list(out["name"]) == ["first"]
        assert result.details["mode"] == "streaming"

    def test_tie_break_max_keeps_highest(self, ctx: StageContext) -> None:
        stage = build_stage("dedupe", {"tie_break_column": "score", "tie_break": "max"})
        frame = make_frame([box(0, 0, 1, 1)] * 3, score=[1, 9, 5])
        emitted, result = stage.apply(frame, ctx)
        assert len(emitted) == 0
        assert result.details["mode"] == "buffered"
        flushed, _ = stage.finalize(ctx)
        assert list(flushed["score"]) == [9]

    def test_tie_break_min_keeps_lowest(self, ctx: StageContext) -> None:
        stage = build_stage("dedupe", {"tie_break_column": "score", "tie_break": "min"})
        stage.apply(make_frame([box(0, 0, 1, 1)] * 3, score=[7, 2, 5]), ctx)
        flushed, _ = stage.finalize(ctx)
        assert list(flushed["score"]) == [2]

    def test_tie_break_last_keeps_last(self, ctx: StageContext) -> None:
        stage = build_stage("dedupe", {"tie_break": "last"})
        stage.apply(make_frame([box(0, 0, 1, 1)] * 2, name=["a", "b"]), ctx)
        flushed, _ = stage.finalize(ctx)
        assert list(flushed["name"]) == ["b"]

    def test_tie_break_across_chunks(self, ctx: StageContext) -> None:
        stage = build_stage("dedupe", {"tie_break_column": "score", "tie_break": "max"})
        stage.apply(make_frame([box(0, 0, 1, 1)], score=[3]), ctx)
        stage.apply(make_frame([box(0, 0, 1, 1)], score=[8]), ctx)
        flushed, _ = stage.finalize(ctx)
        assert list(flushed["score"]) == [8]

    def test_tie_break_preserves_crs_and_columns(self, ctx: StageContext) -> None:
        stage = build_stage("dedupe", {"tie_break": "last"})
        stage.apply(make_frame([box(0, 0, 1, 1)] * 2, name=["a", "b"]), ctx)
        flushed, _ = stage.finalize(ctx)
        assert flushed.crs.to_authority() == ("EPSG", "3857")
        assert "name" in flushed.columns

    def test_null_tie_break_value_never_displaces(self, ctx: StageContext) -> None:
        stage = build_stage("dedupe", {"tie_break_column": "score", "tie_break": "max"})
        stage.apply(make_frame([box(0, 0, 1, 1)] * 2, score=[4, None]), ctx)
        flushed, _ = stage.finalize(ctx)
        assert list(flushed["score"]) == [4]

    def test_missing_tie_break_column_is_a_config_error(self, ctx: StageContext) -> None:
        stage = build_stage("dedupe", {"tie_break_column": "nope", "tie_break": "max"})
        with pytest.raises(ConfigError, match="tie_break_column"):
            stage.apply(make_frame([box(0, 0, 1, 1)]), ctx)

    def test_max_tie_break_requires_a_column(self) -> None:
        with pytest.raises(ConfigError, match="tie_break_column"):
            build_stage("dedupe", {"tie_break": "max"})

    def test_disabling_both_modes_is_an_error(self) -> None:
        with pytest.raises(ConfigError):
            build_stage("dedupe", {"exact": False, "fuzzy": False})

    def test_fuzzy_matches_near_duplicate(self, ctx: StageContext) -> None:
        stage = build_stage(
            "dedupe", {"fuzzy": True, "fuzzy_grid_size": 10.0, "min_iou": 0.9}
        )
        frame = make_frame([box(0, 0, 10, 10), box(0.01, 0.01, 10.01, 10.01)])
        out, result = stage.apply(frame, ctx)
        assert len(out) == 1
        assert result.details["fuzzy_matches"] == 1

    def test_fuzzy_keeps_genuinely_different_shapes(self, ctx: StageContext) -> None:
        stage = build_stage("dedupe", {"fuzzy": True, "fuzzy_grid_size": 10.0, "min_iou": 0.9})
        frame = make_frame([box(0, 0, 10, 10), box(0, 0, 5, 5)])
        out, _ = stage.apply(frame, ctx)
        assert len(out) == 2

    def test_fuzzy_respects_min_iou(self, ctx: StageContext) -> None:
        # 90% overlap passes at 0.5 but fails at 0.99.
        strict = build_stage("dedupe", {"fuzzy": True, "fuzzy_grid_size": 100.0, "min_iou": 0.99})
        loose = build_stage("dedupe", {"fuzzy": True, "fuzzy_grid_size": 100.0, "min_iou": 0.5})
        frame = make_frame([box(0, 0, 10, 10), box(0, 0, 10, 9)])
        assert len(strict.apply(frame, StageContext())[0]) == 2
        assert len(loose.apply(frame, StageContext())[0]) == 1

    def test_fuzzy_matches_across_grid_cell_boundary(self, ctx: StageContext) -> None:
        # Centroids sit either side of a cell edge, so neighbour search matters.
        stage = build_stage("dedupe", {"fuzzy": True, "fuzzy_grid_size": 1.0, "min_iou": 0.9})
        frame = make_frame([box(0.49, 0.49, 1.49, 1.49), box(0.5, 0.5, 1.5, 1.5)])
        out, _ = stage.apply(frame, ctx)
        assert len(out) == 1

    def test_fuzzy_only_mode_still_collapses(self, ctx: StageContext) -> None:
        stage = build_stage(
            "dedupe", {"exact": False, "fuzzy": True, "fuzzy_grid_size": 10.0, "min_iou": 0.9}
        )
        out, _ = stage.apply(make_frame([box(0, 0, 10, 10)] * 2), ctx)
        assert len(out) == 1

    def test_finalize_is_noop_in_streaming_mode(self, ctx: StageContext) -> None:
        stage = DedupeStage()
        stage.apply(make_frame([box(0, 0, 1, 1)]), ctx)
        assert stage.finalize(ctx) == (None, None)

    def test_missing_geometry_collapses_to_one(self, ctx: StageContext) -> None:
        # All null geometries share the empty digest, so only one survives.
        out, _ = DedupeStage().apply(make_frame([None, None]), ctx)
        assert len(out) == 1

    def test_empty_frame(self, ctx: StageContext) -> None:
        out, result = DedupeStage().apply(make_frame([]), ctx)
        assert len(out) == 0


class TestRegistry:
    """The stage registry itself."""

    def test_every_stage_is_registered_under_its_name(self) -> None:
        for name, stage_class in STAGE_REGISTRY.items():
            assert stage_class.name == name

    def test_every_stage_has_a_summary(self) -> None:
        for stage_class in STAGE_REGISTRY.values():
            assert stage_class.summary

    def test_unknown_stage_raises(self) -> None:
        with pytest.raises(ConfigError, match="unknown stage"):
            build_stage("does_not_exist")

    def test_all_stages_build_with_defaults(self) -> None:
        for name in STAGE_REGISTRY:
            assert build_stage(name) is not None
