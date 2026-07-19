"""Synthesize a deliberately broken vector dataset.

Everything here is generated from constants, so the example runs with no network
access and no reference data. The same builders are used by the test suite, so
the broken shapes are documented in exactly one place.

Run this module directly to write the broken files into ``examples/output``:

    python examples/synthesize.py
"""

from __future__ import annotations

import logging
from pathlib import Path

import geopandas as gpd
from shapely import LineString, MultiPolygon, Point, Polygon, box
from shapely.geometry.base import BaseGeometry

logger = logging.getLogger(__name__)

__all__ = [
    "bowtie",
    "unclosed_ring_polygon",
    "duplicate_ring_polygon",
    "sliver",
    "too_few_points",
    "build_broken_frame",
    "build_second_crs_frame",
    "write_broken_dataset",
]


def bowtie(origin: tuple[float, float] = (0.0, 0.0), size: float = 2.0) -> Polygon:
    """Build a self-intersecting bow-tie polygon.

    The ring crosses itself in the middle, which GEOS reports as
    ``Self-intersection``. ``make_valid`` splits it into two triangles.

    Args:
        origin: Lower-left corner.
        size: Width and height of the bounding square.

    Returns:
        An invalid polygon.
    """
    x, y = origin
    return Polygon([(x, y), (x + size, y + size), (x + size, y), (x, y + size), (x, y)])


def unclosed_ring_polygon(origin: tuple[float, float] = (10.0, 0.0), size: float = 2.0) -> Polygon:
    """Build a polygon whose ring is described by non-repeating coordinates.

    Shapely closes the ring on construction, which is precisely the point: the
    ``close_rings`` stage exists to make that implicit repair explicit and
    countable rather than silent.

    Args:
        origin: Lower-left corner.
        size: Width and height of the square.

    Returns:
        A closed polygon built from an unclosed coordinate list.
    """
    x, y = origin
    return Polygon([(x, y), (x + size, y), (x + size, y + size), (x, y + size)])


def duplicate_ring_polygon(origin: tuple[float, float] = (20.0, 0.0), size: float = 4.0) -> Polygon:
    """Build a polygon whose interior ring duplicates its exterior ring.

    The exact wording GEOS uses for this varies by version (``Duplicate Rings``
    on some, ``Self-intersection`` on others); either way the polygon is invalid
    and ``make_valid`` collapses it.

    Args:
        origin: Lower-left corner.
        size: Width and height of the square.

    Returns:
        An invalid polygon.
    """
    x, y = origin
    shell = [(x, y), (x + size, y), (x + size, y + size), (x, y + size), (x, y)]
    return Polygon(shell, [shell])


def sliver(origin: tuple[float, float] = (30.0, 0.0), length: float = 10.0,
           width: float = 0.0005) -> Polygon:
    """Build a long, hairline-thin polygon.

    Its area and Polsby-Popper score are both near zero, so it is removed by the
    ``snap_slivers`` thresholds while a real feature of similar area would not be.

    Args:
        origin: Lower-left corner.
        length: Length of the sliver.
        width: Width of the sliver.

    Returns:
        A valid but degenerate polygon.
    """
    x, y = origin
    return Polygon([(x, y), (x + length, y), (x + length, y + width), (x, y + width)])


def too_few_points(origin: tuple[float, float] = (45.0, 0.0)) -> Polygon:
    """Build a polygon with too few distinct vertices to enclose area.

    GEOS reports this as ``Too few points in geometry component``.

    Args:
        origin: The location of the degenerate polygon.

    Returns:
        An invalid polygon.
    """
    x, y = origin
    return Polygon([(x, y), (x + 1.0, y), (x, y)])


def build_broken_frame() -> gpd.GeoDataFrame:
    """Build the primary broken dataset, in EPSG:3857.

    The frame mixes every failure mode this tool targets: self-intersection,
    duplicate rings, degenerate vertex counts, slivers, exact duplicates, 3D
    coordinates, multi-part geometry, and null geometry.

    Returns:
        A GeoDataFrame with a ``name``, ``category``, and ``priority`` column and
        a deliberately long attribute name that a shapefile cannot represent.
    """
    square = box(60.0, 0.0, 64.0, 4.0)
    geometries: list[BaseGeometry | None] = [
        bowtie(),
        unclosed_ring_polygon(),
        duplicate_ring_polygon(),
        sliver(),
        too_few_points(),
        square,
        # Exact duplicate of `square`, written with a different starting vertex
        # and the opposite winding order so that only normalized-WKB hashing
        # catches it.
        Polygon([(64.0, 4.0), (64.0, 0.0), (60.0, 0.0), (60.0, 4.0), (64.0, 4.0)]),
        MultiPolygon([box(70.0, 0.0, 72.0, 2.0), box(74.0, 0.0, 76.0, 2.0)]),
        Polygon([(80.0, 0.0, 5.0), (82.0, 0.0, 5.0), (82.0, 2.0, 5.0), (80.0, 2.0, 5.0)]),
        # Near-duplicate of `square`, offset by well under a metre. Only fuzzy
        # deduplication removes this one.
        box(60.0001, 0.0001, 64.0001, 4.0001),
        LineString([(90.0, 0.0), (95.0, 5.0)]),
        Point(100.0, 0.0),
        None,
    ]
    names = [
        "bowtie",
        "unclosed-ring",
        "duplicate-rings",
        "sliver",
        "too-few-points",
        "square",
        "square-duplicate",
        "multipart",
        "square-3d",
        "square-near-duplicate",
        "line",
        "point",
        "null-geometry",
    ]
    return gpd.GeoDataFrame(
        {
            "name": names,
            "category": ["parcel"] * len(names),
            "priority": list(range(len(names))),
            "a_very_long_attribute_name": [f"value-{i}" for i in range(len(names))],
        },
        geometry=geometries,
        crs="EPSG:3857",
    )


def build_second_crs_frame() -> gpd.GeoDataFrame:
    """Build a small companion dataset in a different CRS.

    Reading this alongside :func:`build_broken_frame` is what produces a mixed
    source-CRS histogram in the report.

    Returns:
        A GeoDataFrame in EPSG:4326.
    """
    return gpd.GeoDataFrame(
        {
            "name": ["wgs84-square", "wgs84-bowtie"],
            "category": ["parcel", "parcel"],
            "priority": [100, 101],
            "a_very_long_attribute_name": ["value-100", "value-101"],
        },
        geometry=[box(0.0, 0.0, 0.001, 0.001), bowtie(origin=(1.0, 1.0), size=0.001)],
        crs="EPSG:4326",
    )


def write_broken_dataset(directory: str | Path) -> tuple[Path, Path]:
    """Write both broken datasets into a directory.

    Args:
        directory: Where to write the files. Created if it does not exist.

    Returns:
        The paths of the EPSG:3857 and EPSG:4326 datasets.
    """
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)

    primary = directory / "broken_3857.gpkg"
    secondary = directory / "broken_4326.gpkg"
    build_broken_frame().to_file(primary, driver="GPKG", engine="pyogrio")
    build_second_crs_frame().to_file(secondary, driver="GPKG", engine="pyogrio")
    logger.info("wrote %s and %s", primary, secondary)
    return primary, secondary


def main() -> None:
    """Write the broken datasets into ``examples/output``."""
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    primary, secondary = write_broken_dataset(Path(__file__).parent / "output")
    logger.info("broken datasets ready: %s, %s", primary.name, secondary.name)


if __name__ == "__main__":
    main()
