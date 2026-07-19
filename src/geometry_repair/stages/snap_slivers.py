"""The ``snap_slivers`` stage: precision reduction and sliver removal."""

from __future__ import annotations

import logging
from typing import ClassVar

import geopandas as gpd
import numpy as np
import shapely
from pydantic import Field, model_validator

from ..geometry import polsby_popper
from .base import BaseStage, StageContext, StageOptions, StageResult

logger = logging.getLogger(__name__)

__all__ = ["SnapSliversStage", "SnapSliversOptions"]

_POLYGONAL_TYPE_IDS = (3, 6)


def _snapping_changed_geometry(
    original: np.ndarray, snapped: np.ndarray, grid_size: float
) -> np.ndarray:
    """Report which geometries precision reduction actually altered.

    ``shapely.set_precision`` rewrites every geometry it touches into a canonical
    ring order, so comparing the result to the input with ``equals_exact`` counts
    harmless rotations as changes. A geometry was genuinely altered only if one of
    its vertices was off the grid to begin with, or if the vertex count changed
    because collinear or coincident points were merged.

    Args:
        original: Object array of geometries before snapping.
        snapped: Object array of the same geometries after snapping.
        grid_size: The precision grid that was applied.

    Returns:
        Boolean array aligned with ``original``.
    """
    changed = shapely.get_num_coordinates(original) != shapely.get_num_coordinates(snapped)

    coords, index = shapely.get_coordinates(original, return_index=True)
    if len(coords) == 0:
        return changed

    # A vertex is on the grid when it is an exact multiple of grid_size, within
    # floating-point tolerance scaled to the grid.
    off_grid = ~np.isclose(
        coords, np.round(coords / grid_size) * grid_size, rtol=0.0, atol=grid_size * 1e-9
    ).all(axis=1)
    if off_grid.any():
        changed[np.unique(index[off_grid])] = True
    return changed


class SnapSliversOptions(StageOptions):
    """Options for the ``snap_slivers`` stage.

    Attributes:
        grid_size: Coordinate precision grid, in CRS units. Vertices are snapped
            to this grid, which collapses near-duplicate vertices and the
            hairline gaps and overlaps they cause. ``0`` disables snapping.
        precision_mode: Passed to ``shapely.set_precision``. ``valid_output``
            guarantees the result is valid, ``pointwise`` only moves vertices,
            and ``keep_collapsed`` retains collapsed components.
        min_area: Drop polygonal parts whose area is below this threshold, in
            squared CRS units. ``0`` disables the area filter.
        min_polsby_popper: Drop polygonal parts whose Polsby-Popper compactness
            score is below this threshold. A long thin sliver scores near zero, a
            circle scores 1.0. ``0`` disables the thinness filter.
        remove_repeated_points_tolerance: Tolerance passed to
            ``shapely.remove_repeated_points``. ``0`` disables the call.
        drop_emptied: Drop features left with no parts after filtering, rather
            than emitting an empty geometry.
    """

    grid_size: float = Field(
        default=0.0, ge=0.0, description="Coordinate precision grid size in CRS units."
    )
    precision_mode: str = Field(
        default="valid_output",
        pattern="^(valid_output|pointwise|keep_collapsed)$",
        description="shapely.set_precision mode.",
    )
    min_area: float = Field(
        default=0.0, ge=0.0, description="Minimum polygonal part area in squared CRS units."
    )
    min_polsby_popper: float = Field(
        default=0.0, ge=0.0, le=1.0, description="Minimum Polsby-Popper compactness for a part."
    )
    remove_repeated_points_tolerance: float = Field(
        default=0.0, ge=0.0, description="Tolerance for shapely.remove_repeated_points."
    )
    drop_emptied: bool = Field(
        default=True, description="Drop features that lost all their parts."
    )

    @model_validator(mode="after")
    def _warn_if_noop(self) -> SnapSliversOptions:
        """Log when the stage is configured to do nothing at all."""
        if (
            self.grid_size == 0.0
            and self.min_area == 0.0
            and self.min_polsby_popper == 0.0
            and self.remove_repeated_points_tolerance == 0.0
        ):
            logger.debug("snap_slivers is enabled but every threshold is zero; it will be a no-op")
        return self


class SnapSliversStage(BaseStage):
    """Snap coordinates to a precision grid and remove sliver parts.

    Both halves of this stage are about the same underlying problem: geometry
    that carries more coordinate precision than the data actually has. Snapping
    to a grid collapses vertices that differ only in noise, and the sliver filter
    removes the hairline polygons that overlay operations leave behind.

    Thresholds are in CRS units, which is why this stage runs after
    ``normalize_crs`` in the default pipeline.
    """

    name: ClassVar[str] = "snap_slivers"
    summary: ClassVar[str] = "Reduce coordinate precision and drop sliver parts by area/thinness."
    Options: ClassVar[type[StageOptions]] = SnapSliversOptions

    options: SnapSliversOptions

    def apply(
        self, gdf: gpd.GeoDataFrame, ctx: StageContext
    ) -> tuple[gpd.GeoDataFrame, StageResult]:
        """Snap and filter the chunk's geometries.

        Args:
            gdf: The chunk to process.
            ctx: Run-wide shared state.

        Returns:
            The processed chunk and a result describing snapping and removals.
        """
        if len(gdf) == 0:
            return gdf, self._result(gdf, gdf)

        geometries = np.asarray(gdf.geometry.values, dtype=object).copy()
        details: dict[str, object] = {}
        present = ~shapely.is_missing(geometries)
        changed = np.zeros(len(geometries), dtype=bool)

        if self.options.remove_repeated_points_tolerance > 0.0 and present.any():
            idx = np.flatnonzero(present)
            before = shapely.get_num_coordinates(geometries[idx])
            geometries[idx] = shapely.remove_repeated_points(
                geometries[idx], tolerance=self.options.remove_repeated_points_tolerance
            )
            after = shapely.get_num_coordinates(geometries[idx])
            removed = before - after
            details["repeated_points_removed"] = int(removed.sum())
            changed[idx[removed > 0]] = True

        if self.options.grid_size > 0.0 and present.any():
            idx = np.flatnonzero(present)
            original = geometries[idx]
            snapped = shapely.set_precision(
                original, self.options.grid_size, mode=self.options.precision_mode
            )
            moved = _snapping_changed_geometry(original, snapped, self.options.grid_size)
            details["snapped"] = int(moved.sum())
            details["grid_size"] = self.options.grid_size
            geometries[idx] = snapped
            changed[idx[moved]] = True

        removed_parts, emptied = self._filter_parts(geometries)
        if removed_parts:
            details["sliver_parts_removed"] = removed_parts
            changed |= emptied

        out = gdf.copy()
        out.geometry = gpd.GeoSeries(geometries, index=gdf.index, crs=gdf.crs)

        dropped = 0
        if self.options.drop_emptied:
            keep = np.ones(len(out), dtype=bool)
            idx = np.flatnonzero(~shapely.is_missing(geometries))
            if len(idx):
                keep[idx[shapely.is_empty(geometries[idx])]] = False
            keep[shapely.is_missing(geometries)] = False
            dropped = int((~keep).sum())
            if dropped:
                out = out.loc[keep]
        details["emptied_dropped"] = dropped

        return out, self._result(
            gdf, out, changed=int(changed.sum()), dropped=dropped, details=details
        )

    def _filter_parts(self, geometries: np.ndarray) -> tuple[int, np.ndarray]:
        """Remove polygonal parts that fail the area or thinness thresholds.

        Features that keep all of their parts are left untouched, so the
        expensive reassembly only runs on the features that actually changed.

        Args:
            geometries: Object array, modified in place.

        Returns:
            The number of parts removed, and a boolean mask of features that were
            rebuilt.
        """
        rebuilt = np.zeros(len(geometries), dtype=bool)
        if self.options.min_area <= 0.0 and self.options.min_polsby_popper <= 0.0:
            return 0, rebuilt

        parts, part_index = shapely.get_parts(geometries, return_index=True)
        if len(parts) == 0:
            return 0, rebuilt

        polygonal = np.isin(shapely.get_type_id(parts), _POLYGONAL_TYPE_IDS)
        drop = np.zeros(len(parts), dtype=bool)
        if polygonal.any():
            poly_idx = np.flatnonzero(polygonal)
            if self.options.min_area > 0.0:
                drop[poly_idx[shapely.area(parts[poly_idx]) < self.options.min_area]] = True
            if self.options.min_polsby_popper > 0.0:
                thin = polsby_popper(parts[poly_idx]) < self.options.min_polsby_popper
                drop[poly_idx[thin]] = True

        if not drop.any():
            return 0, rebuilt

        affected = np.unique(part_index[drop])
        rebuilt[affected] = True
        self._reassemble(geometries, parts, part_index, ~drop, affected)
        return int(drop.sum()), rebuilt

    @staticmethod
    def _reassemble(
        geometries: np.ndarray,
        parts: np.ndarray,
        part_index: np.ndarray,
        keep: np.ndarray,
        affected: np.ndarray,
    ) -> None:
        """Rebuild affected features from their surviving parts, in place.

        Surviving parts are packed into a padded 2-D object array and unioned
        along ``axis=1``. This keeps reassembly on the Shapely array API rather
        than looping over features in Python.

        Args:
            geometries: Object array to write results into.
            parts: Flat array of all parts.
            part_index: Feature index each part came from.
            keep: Boolean mask of parts that survived filtering.
            affected: Indices of features that lost at least one part.
        """
        affected_parts = keep & np.isin(part_index, affected)
        owner = part_index[affected_parts]
        surviving = parts[affected_parts]

        # Position of each surviving part within its own feature's part list.
        order = np.argsort(owner, kind="stable")
        owner = owner[order]
        surviving = surviving[order]
        starts = np.searchsorted(owner, owner)
        slot = np.arange(len(owner)) - starts

        row_of = {int(feature): row for row, feature in enumerate(affected)}
        rows = np.fromiter((row_of[int(o)] for o in owner), dtype=np.intp, count=len(owner))

        width = int(slot.max()) + 1 if len(slot) else 1
        padded = np.full((len(affected), width), None, dtype=object)
        padded[rows, slot] = surviving
        geometries[affected] = shapely.union_all(padded, axis=1)
