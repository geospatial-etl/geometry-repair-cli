"""Shared fixtures and geometry builders for the test suite."""

from __future__ import annotations

import sys
from pathlib import Path

import geopandas as gpd
import pytest
from shapely import box

# The example synthesizer is the canonical source of the broken shapes, so the
# tests import it rather than duplicating the definitions.
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "examples"))

from synthesize import (  # noqa: E402
    bowtie,
    build_broken_frame,
    build_second_crs_frame,
    duplicate_ring_polygon,
    sliver,
    too_few_points,
    unclosed_ring_polygon,
)

__all__ = [
    "bowtie",
    "sliver",
    "too_few_points",
    "duplicate_ring_polygon",
    "unclosed_ring_polygon",
    "build_broken_frame",
    "build_second_crs_frame",
]


@pytest.fixture
def broken_frame() -> gpd.GeoDataFrame:
    """The full deliberately broken dataset, in EPSG:3857."""
    return build_broken_frame()


@pytest.fixture
def wgs84_frame() -> gpd.GeoDataFrame:
    """A small companion dataset in EPSG:4326."""
    return build_second_crs_frame()


@pytest.fixture
def broken_gpkg(tmp_path: Path) -> Path:
    """The broken dataset written to a GeoPackage."""
    path = tmp_path / "broken.gpkg"
    build_broken_frame().to_file(path, driver="GPKG", engine="pyogrio")
    return path


@pytest.fixture
def mixed_crs_dir(tmp_path: Path) -> Path:
    """A directory holding two datasets with different CRS."""
    directory = tmp_path / "mixed"
    directory.mkdir()
    build_broken_frame().to_file(directory / "a_3857.gpkg", driver="GPKG", engine="pyogrio")
    build_second_crs_frame().to_file(directory / "b_4326.gpkg", driver="GPKG", engine="pyogrio")
    return directory


@pytest.fixture
def valid_frame() -> gpd.GeoDataFrame:
    """A small, entirely valid dataset."""
    return gpd.GeoDataFrame(
        {"name": ["a", "b", "c"], "priority": [3, 1, 2]},
        geometry=[box(0, 0, 1, 1), box(5, 5, 6, 6), box(10, 10, 11, 11)],
        crs="EPSG:3857",
    )


@pytest.fixture
def valid_gpkg(tmp_path: Path, valid_frame: gpd.GeoDataFrame) -> Path:
    """A valid dataset written to a GeoPackage."""
    path = tmp_path / "valid.gpkg"
    valid_frame.to_file(path, driver="GPKG", engine="pyogrio")
    return path


def make_frame(geometries: list, crs: str | None = "EPSG:3857", **columns) -> gpd.GeoDataFrame:
    """Build a GeoDataFrame from a list of geometries.

    Args:
        geometries: The geometries to wrap.
        crs: The CRS to attach, or ``None`` for no CRS.
        **columns: Additional attribute columns.

    Returns:
        A GeoDataFrame with an ``id`` column plus any extras.
    """
    data = {"id": list(range(len(geometries)))}
    data.update(columns)
    return gpd.GeoDataFrame(data, geometry=geometries, crs=crs)
