"""Tests for the vectorized geometry inspection helpers."""

from __future__ import annotations

import numpy as np
import pytest
from shapely import LineString, Point, Polygon, box

from geometry_repair.geometry import (
    GeometrySnapshot,
    classify_invalidity,
    crs_label,
    geometry_type_histogram,
    normalized_wkb_digest,
    polsby_popper,
)
from geometry_repair.geometry import _canonical_reason

from conftest import bowtie, sliver, too_few_points


def arr(*geometries) -> np.ndarray:
    """Pack geometries into an object array."""
    return np.array(list(geometries), dtype=object)


class TestCanonicalReason:
    """The GEOS message normalizer."""

    @pytest.mark.parametrize(
        ("raw", "expected"),
        [
            ("Self-intersection[1 1]", "self_intersection"),
            ("Ring Self-intersection[0 0]", "ring_self_intersection"),
            ("Duplicate Rings[2 2]", "duplicate_rings"),
            ("Too few points in geometry component[45 0]", "too_few_points"),
            ("Invalid Coordinate[nan nan]", "invalid_coordinate"),
            ("Hole lies outside shell[3 3]", "hole_outside_shell"),
            ("Holes are nested[1 1]", "nested_holes"),
            ("Interior is disconnected[1 1]", "disconnected_interior"),
            ("Nested shells[0 0]", "nested_shells"),
            ("Ring Self-intersection", "ring_self_intersection"),
            ("Something GEOS invented later", "other"),
        ],
    )
    def test_maps_geos_messages_onto_slugs(self, raw: str, expected: str) -> None:
        assert _canonical_reason(raw) == expected

    def test_ring_self_intersection_wins_over_self_intersection(self) -> None:
        # The substring "self-intersection" appears in both messages, so pattern
        # order matters.
        assert _canonical_reason("Ring Self-intersection[0 0]") == "ring_self_intersection"


class TestClassifyInvalidity:
    """Counting invalid geometries by reason."""

    def test_empty_input_returns_empty_mapping(self) -> None:
        assert classify_invalidity(arr()) == {}

    def test_all_valid_returns_empty_mapping(self) -> None:
        assert classify_invalidity(arr(box(0, 0, 1, 1), Point(2, 2))) == {}

    def test_counts_self_intersection(self) -> None:
        assert classify_invalidity(arr(bowtie(), bowtie((10, 10)))) == {"self_intersection": 2}

    def test_counts_too_few_points(self) -> None:
        assert classify_invalidity(arr(too_few_points())) == {"too_few_points": 1}

    def test_counts_missing_separately(self) -> None:
        counts = classify_invalidity(arr(None, box(0, 0, 1, 1), None))
        assert counts == {"missing": 2}

    def test_counts_nan_coordinates_separately(self) -> None:
        nan_point = Point(float("nan"), float("nan"))
        counts = classify_invalidity(arr(nan_point, box(0, 0, 1, 1)))
        assert counts == {"nan_coords": 1}

    def test_mixes_reasons(self) -> None:
        counts = classify_invalidity(arr(bowtie(), too_few_points(), None, box(0, 0, 1, 1)))
        assert counts == {"self_intersection": 1, "too_few_points": 1, "missing": 1}

    def test_all_missing_short_circuits(self) -> None:
        assert classify_invalidity(arr(None, None)) == {"missing": 2}


class TestGeometryTypeHistogram:
    """Type name counting."""

    def test_counts_by_type(self) -> None:
        histogram = geometry_type_histogram(
            arr(box(0, 0, 1, 1), box(2, 2, 3, 3), Point(0, 0), LineString([(0, 0), (1, 1)]))
        )
        assert histogram == {"Polygon": 2, "Point": 1, "LineString": 1}

    def test_missing_reported_as_none(self) -> None:
        assert geometry_type_histogram(arr(None, Point(0, 0))) == {"None": 1, "Point": 1}

    def test_empty_input(self) -> None:
        assert geometry_type_histogram(arr()) == {}


class TestPolsbyPopper:
    """Compactness scoring."""

    def test_square_scores_below_circle(self) -> None:
        score = polsby_popper(arr(box(0, 0, 1, 1)))[0]
        assert score == pytest.approx(np.pi / 4, rel=1e-6)

    def test_circle_scores_near_one(self) -> None:
        circle = Point(0, 0).buffer(1.0, quad_segs=256)
        assert polsby_popper(arr(circle))[0] == pytest.approx(1.0, abs=1e-4)

    def test_sliver_scores_near_zero(self) -> None:
        assert polsby_popper(arr(sliver()))[0] < 0.001

    def test_zero_perimeter_scores_zero(self) -> None:
        assert polsby_popper(arr(Point(0, 0)))[0] == 0.0

    def test_empty_input(self) -> None:
        assert len(polsby_popper(arr())) == 0


class TestNormalizedWkbDigest:
    """Geometry hashing used by deduplication."""

    def test_identical_geometries_hash_equal(self) -> None:
        digests = normalized_wkb_digest(arr(box(0, 0, 1, 1), box(0, 0, 1, 1)))
        assert digests[0] == digests[1]

    def test_different_vertex_order_hashes_equal(self) -> None:
        # Same square, different starting vertex and winding order.
        a = Polygon([(0, 0), (1, 0), (1, 1), (0, 1)])
        b = Polygon([(1, 1), (1, 0), (0, 0), (0, 1)])
        digests = normalized_wkb_digest(arr(a, b))
        assert digests[0] == digests[1]

    def test_different_geometries_hash_differently(self) -> None:
        digests = normalized_wkb_digest(arr(box(0, 0, 1, 1), box(0, 0, 2, 2)))
        assert digests[0] != digests[1]

    def test_z_coordinate_changes_the_hash(self) -> None:
        flat = Polygon([(0, 0), (1, 0), (1, 1), (0, 1)])
        raised = Polygon([(0, 0, 5), (1, 0, 5), (1, 1, 5), (0, 1, 5)])
        digests = normalized_wkb_digest(arr(flat, raised))
        assert digests[0] != digests[1]

    def test_missing_hashes_to_empty_bytes(self) -> None:
        digests = normalized_wkb_digest(arr(None, box(0, 0, 1, 1)))
        assert digests[0] == b""
        assert digests[1] != b""

    def test_all_missing(self) -> None:
        assert list(normalized_wkb_digest(arr(None, None))) == [b"", b""]


class TestCrsLabel:
    """CRS labelling."""

    def test_none_is_labelled(self) -> None:
        assert crs_label(None) == "<none>"

    def test_authority_code_preferred(self) -> None:
        assert crs_label("EPSG:4326") == "EPSG:4326"
        assert crs_label("EPSG:3857") == "EPSG:3857"


class TestGeometrySnapshot:
    """Snapshot construction and merging."""

    def test_counts_valid_and_invalid(self) -> None:
        snapshot = GeometrySnapshot.from_geometries(
            arr(bowtie(), box(0, 0, 1, 1), box(2, 2, 3, 3)), "EPSG:3857"
        )
        assert snapshot.feature_count == 3
        assert snapshot.invalid == 1
        assert snapshot.valid == 2
        assert snapshot.reasons == {"self_intersection": 1}
        assert snapshot.crs == "EPSG:3857"

    def test_area_and_length_totals(self) -> None:
        snapshot = GeometrySnapshot.from_geometries(arr(box(0, 0, 2, 2), box(0, 0, 3, 3)))
        assert snapshot.total_area == pytest.approx(4 + 9)
        assert snapshot.total_length == pytest.approx(8 + 12)

    def test_nan_coordinates_excluded_from_totals(self) -> None:
        snapshot = GeometrySnapshot.from_geometries(
            arr(Point(float("nan"), float("nan")), box(0, 0, 2, 2))
        )
        assert snapshot.total_area == pytest.approx(4.0)
        assert snapshot.reasons == {"nan_coords": 1}

    def test_empty_geometries_counted(self) -> None:
        snapshot = GeometrySnapshot.from_geometries(arr(Polygon(), box(0, 0, 1, 1)))
        assert snapshot.empty == 1

    def test_empty_input_snapshot(self) -> None:
        snapshot = GeometrySnapshot.from_geometries(arr(), "EPSG:4326")
        assert snapshot.feature_count == 0
        assert snapshot.crs == "EPSG:4326"

    def test_merge_sums_counts(self) -> None:
        first = GeometrySnapshot.from_geometries(arr(bowtie()), "EPSG:3857")
        second = GeometrySnapshot.from_geometries(arr(box(0, 0, 1, 1)), "EPSG:3857")
        first.merge(second)
        assert first.feature_count == 2
        assert first.invalid == 1
        assert first.valid == 1
        assert first.total_area == pytest.approx(1.0)

    def test_merge_detects_mixed_crs(self) -> None:
        first = GeometrySnapshot.from_geometries(arr(box(0, 0, 1, 1)), "EPSG:3857")
        second = GeometrySnapshot.from_geometries(arr(box(0, 0, 1, 1)), "EPSG:4326")
        first.merge(second)
        assert first.crs == "<mixed>"

    def test_merge_adopts_crs_from_other_when_unset(self) -> None:
        first = GeometrySnapshot.from_geometries(arr(), None)
        second = GeometrySnapshot.from_geometries(arr(box(0, 0, 1, 1)), "EPSG:4326")
        first.merge(second)
        assert first.crs == "EPSG:4326"

    def test_to_dict_is_serializable(self) -> None:
        import json

        snapshot = GeometrySnapshot.from_geometries(arr(bowtie()), "EPSG:3857")
        payload = json.loads(json.dumps(snapshot.to_dict()))
        assert payload["invalid"] == 1
        assert payload["reasons"]["self_intersection"] == 1
