"""Small, single-purpose normalizer stages.

These four stages do one obvious thing each. They are separate from the heavier
repair stages so they can be reordered or switched off individually, and so each
one is trivially testable.
"""

from __future__ import annotations

import logging
from typing import ClassVar

import geopandas as gpd
import numpy as np
import shapely
from pydantic import Field

from .base import BaseStage, StageContext, StageOptions, StageResult

logger = logging.getLogger(__name__)

__all__ = [
    "ExplodeMultipartStage",
    "ExplodeMultipartOptions",
    "CloseRingsStage",
    "CloseRingsOptions",
    "DropEmptyStage",
    "DropEmptyOptions",
    "Force2DStage",
    "Force2DOptions",
]

_MULTI_TYPE_IDS = (4, 5, 6, 7)


class ExplodeMultipartOptions(StageOptions):
    """Options for the ``explode_multipart`` stage.

    Attributes:
        index_column: Name of a column to write each part's original feature
            position into. Set to ``null`` to skip adding the column.
    """

    index_column: str | None = Field(
        default=None, description="Column to record the source feature index in."
    )


class ExplodeMultipartStage(BaseStage):
    """Split multi-part geometries into one feature per part.

    Attributes are copied onto every part. This runs after ``make_valid`` in the
    default pipeline because repair frequently produces collections, and
    exploding those afterwards is what turns them back into clean single parts.
    """

    name: ClassVar[str] = "explode_multipart"
    summary: ClassVar[str] = "Split multi-part geometries into one feature per part."
    Options: ClassVar[type[StageOptions]] = ExplodeMultipartOptions

    options: ExplodeMultipartOptions

    def apply(
        self, gdf: gpd.GeoDataFrame, ctx: StageContext
    ) -> tuple[gpd.GeoDataFrame, StageResult]:
        """Explode the chunk's multi-part geometries.

        Args:
            gdf: The chunk to explode.
            ctx: Run-wide shared state.

        Returns:
            The exploded chunk and a result recording how many parts were added.
        """
        if len(gdf) == 0:
            return gdf, self._result(gdf, gdf)

        geometries = np.asarray(gdf.geometry.values, dtype=object)
        present = ~shapely.is_missing(geometries)
        multipart = np.zeros(len(geometries), dtype=bool)
        if present.any():
            idx = np.flatnonzero(present)
            multipart[idx] = np.isin(shapely.get_type_id(geometries[idx]), _MULTI_TYPE_IDS)

        n_multipart = int(multipart.sum())
        if n_multipart == 0:
            return gdf, self._result(gdf, gdf, details={"multipart_features": 0, "parts": 0})

        parts, part_index = shapely.get_parts(geometries, return_index=True)
        out = gdf.iloc[part_index].copy()
        out.geometry = gpd.GeoSeries(parts, index=out.index, crs=gdf.crs)
        if self.options.index_column:
            out[self.options.index_column] = part_index
        out = out.reset_index(drop=True)

        added = max(len(out) - len(gdf), 0)
        return out, self._result(
            gdf,
            out,
            changed=n_multipart,
            added=added,
            details={"multipart_features": n_multipart, "parts": len(parts)},
        )


class CloseRingsOptions(StageOptions):
    """Options for the ``close_rings`` stage.

    Attributes:
        report_only: Count unclosed rings without modifying anything.
    """

    report_only: bool = Field(
        default=False, description="Count unclosed rings without repairing them."
    )


class CloseRingsStage(BaseStage):
    """Close polygon rings whose first and last vertex differ.

    GEOS closes rings implicitly when it parses most formats, so this stage is
    usually a no-op on file input. It matters for geometries built in memory, for
    formats that round-trip raw coordinate lists, and as an explicit, countable
    record that the input had the problem at all.
    """

    name: ClassVar[str] = "close_rings"
    summary: ClassVar[str] = "Close polygon rings whose first and last vertex differ."
    Options: ClassVar[type[StageOptions]] = CloseRingsOptions

    options: CloseRingsOptions

    def apply(
        self, gdf: gpd.GeoDataFrame, ctx: StageContext
    ) -> tuple[gpd.GeoDataFrame, StageResult]:
        """Close any unclosed rings in the chunk.

        Args:
            gdf: The chunk to process.
            ctx: Run-wide shared state.

        Returns:
            The chunk with rings closed and a result recording the count.
        """
        if len(gdf) == 0:
            return gdf, self._result(gdf, gdf)

        geometries = np.asarray(gdf.geometry.values, dtype=object).copy()
        present = np.flatnonzero(~shapely.is_missing(geometries))
        if len(present) == 0:
            return gdf, self._result(gdf, gdf, details={"rings_closed": 0})

        unclosed = np.zeros(len(geometries), dtype=bool)
        subset = geometries[present]
        # A polygon whose exterior ring is not closed cannot round-trip through
        # WKB, so detection works on the ring geometry directly.
        rings, ring_index = _exterior_and_interior_rings(subset)
        if len(rings):
            open_rings = ~shapely.is_closed(rings)
            if open_rings.any():
                unclosed[present[np.unique(ring_index[open_rings])]] = True

        count = int(unclosed.sum())
        details = {"rings_closed": 0 if self.options.report_only else count, "unclosed_found": count}
        if count and not self.options.report_only:
            idx = np.flatnonzero(unclosed)
            geometries[idx] = shapely.make_valid(geometries[idx], method="structure")
            out = gdf.copy()
            out.geometry = gpd.GeoSeries(geometries, index=gdf.index, crs=gdf.crs)
            return out, self._result(gdf, out, changed=count, details=details)

        return gdf, self._result(gdf, gdf, details=details)


def _exterior_and_interior_rings(geometries: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Collect every ring of every polygonal geometry, with owner indices.

    Args:
        geometries: Object array of non-missing geometries.

    Returns:
        A flat array of ring geometries and the index of the geometry each came
        from.
    """
    parts, part_index = shapely.get_parts(geometries, return_index=True)
    polygonal = np.isin(shapely.get_type_id(parts), (3,))
    if not polygonal.any():
        return np.empty(0, dtype=object), np.empty(0, dtype=np.intp)

    polygons = parts[polygonal]
    owners = part_index[polygonal]
    exterior = shapely.get_exterior_ring(polygons)

    rings = [exterior]
    indices = [owners]
    n_interior = shapely.get_num_interior_rings(polygons)
    for ring_number in range(int(n_interior.max()) if len(n_interior) else 0):
        has_ring = n_interior > ring_number
        if not has_ring.any():
            break
        rings.append(shapely.get_interior_ring(polygons[has_ring], ring_number))
        indices.append(owners[has_ring])

    return np.concatenate(rings), np.concatenate(indices)


class DropEmptyOptions(StageOptions):
    """Options for the ``drop_empty`` stage.

    Attributes:
        drop_missing: Drop features whose geometry is ``None``.
        drop_empty: Drop features whose geometry is present but empty.
    """

    drop_missing: bool = Field(default=True, description="Drop features with null geometry.")
    drop_empty: bool = Field(default=True, description="Drop features with empty geometry.")


class DropEmptyStage(BaseStage):
    """Remove features with missing or empty geometry.

    Running this first keeps null geometry out of every later stage, where it
    would otherwise have to be special-cased repeatedly.
    """

    name: ClassVar[str] = "drop_empty"
    summary: ClassVar[str] = "Remove features with null or empty geometry."
    Options: ClassVar[type[StageOptions]] = DropEmptyOptions

    options: DropEmptyOptions

    def apply(
        self, gdf: gpd.GeoDataFrame, ctx: StageContext
    ) -> tuple[gpd.GeoDataFrame, StageResult]:
        """Drop null and empty geometries from the chunk.

        Args:
            gdf: The chunk to filter.
            ctx: Run-wide shared state.

        Returns:
            The filtered chunk and a result recording what was removed.
        """
        if len(gdf) == 0:
            return gdf, self._result(gdf, gdf)

        geometries = np.asarray(gdf.geometry.values, dtype=object)
        missing = shapely.is_missing(geometries)
        empty = np.zeros(len(geometries), dtype=bool)
        idx = np.flatnonzero(~missing)
        if len(idx):
            empty[idx] = shapely.is_empty(geometries[idx])

        keep = np.ones(len(geometries), dtype=bool)
        if self.options.drop_missing:
            keep &= ~missing
        if self.options.drop_empty:
            keep &= ~empty

        dropped = int((~keep).sum())
        out = gdf.loc[keep] if dropped else gdf
        return out, self._result(
            gdf,
            out,
            dropped=dropped,
            details={"missing": int(missing.sum()), "empty": int(empty.sum())},
        )


class Force2DOptions(StageOptions):
    """Options for the ``force_2d`` stage. This stage takes no options."""


class Force2DStage(BaseStage):
    """Drop Z and M ordinates, leaving planar geometry.

    This runs before ``dedupe`` in the default pipeline for a specific reason:
    deduplication hashes WKB, and WKB encodes Z. Two features that are identical
    on the plane but differ in elevation would otherwise survive as duplicates.
    """

    name: ClassVar[str] = "force_2d"
    summary: ClassVar[str] = "Drop Z and M ordinates from all geometries."
    Options: ClassVar[type[StageOptions]] = Force2DOptions

    options: Force2DOptions

    def apply(
        self, gdf: gpd.GeoDataFrame, ctx: StageContext
    ) -> tuple[gpd.GeoDataFrame, StageResult]:
        """Flatten the chunk's geometries to two dimensions.

        Args:
            gdf: The chunk to flatten.
            ctx: Run-wide shared state.

        Returns:
            The flattened chunk and a result recording how many features had
            higher-dimensional coordinates.
        """
        if len(gdf) == 0:
            return gdf, self._result(gdf, gdf)

        geometries = np.asarray(gdf.geometry.values, dtype=object).copy()
        present = np.flatnonzero(~shapely.is_missing(geometries))
        if len(present) == 0:
            return gdf, self._result(gdf, gdf, details={"flattened": 0})

        dimensions = shapely.get_coordinate_dimension(geometries[present])
        target = present[dimensions > 2]
        count = len(target)
        if count == 0:
            return gdf, self._result(gdf, gdf, details={"flattened": 0})

        geometries[target] = shapely.force_2d(geometries[target])
        out = gdf.copy()
        out.geometry = gpd.GeoSeries(geometries, index=gdf.index, crs=gdf.crs)
        return out, self._result(gdf, out, changed=count, details={"flattened": count})
