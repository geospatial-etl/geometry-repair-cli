"""The ``make_valid`` stage: repair invalid geometries with GEOS."""

from __future__ import annotations

import logging
from typing import ClassVar

import geopandas as gpd
import numpy as np
import shapely
from pydantic import Field

from ..geometry import _has_nonfinite_coords
from .base import BaseStage, StageContext, StageOptions, StageResult

logger = logging.getLogger(__name__)

__all__ = ["MakeValidStage", "MakeValidOptions"]


class MakeValidOptions(StageOptions):
    """Options for the ``make_valid`` stage.

    Attributes:
        method: GEOS repair algorithm. ``structure`` dissolves the input and
            rebuilds valid polygons, which is usually what you want for area
            data; ``linework`` preserves every input edge, which can turn a
            bow-tie into a collection.
        keep_collapsed: Passed to ``shapely.make_valid``. When ``False``,
            components that collapse to lower dimension are discarded rather
            than returned as lines or points. Only honoured by ``structure``.
        buffer_zero_fallback: If a geometry is still invalid after
            ``make_valid``, retry it with the classic ``buffer(0)`` trick.
        on_collapse: What to do with geometries that end up empty or missing
            after repair: ``drop`` removes the feature, ``keep`` retains it.
        drop_nan_coords: Drop features whose coordinates are not finite. GEOS
            cannot repair these, so keeping them poisons downstream stages.
    """

    method: str = Field(
        default="structure",
        pattern="^(structure|linework)$",
        description="GEOS make_valid algorithm: structure or linework.",
    )
    keep_collapsed: bool = Field(
        default=False, description="Keep lower-dimension collapse products (structure method)."
    )
    buffer_zero_fallback: bool = Field(
        default=True, description="Retry still-invalid geometries with buffer(0)."
    )
    on_collapse: str = Field(
        default="drop",
        pattern="^(drop|keep)$",
        description="Policy for geometries that collapse to empty: drop or keep.",
    )
    drop_nan_coords: bool = Field(
        default=True, description="Drop features whose coordinates are not finite."
    )


class MakeValidStage(BaseStage):
    """Repair invalid geometries using ``shapely.make_valid``.

    Only geometries that actually fail ``shapely.is_valid`` are passed through
    the repair call. This matters: ``make_valid`` is not free, and running it
    over already-valid geometry can still perturb vertex order, which would make
    downstream deduplication less effective.
    """

    name: ClassVar[str] = "make_valid"
    summary: ClassVar[str] = "Repair invalid geometries via shapely.make_valid, with buffer(0) fallback."
    Options: ClassVar[type[StageOptions]] = MakeValidOptions

    options: MakeValidOptions

    def apply(
        self, gdf: gpd.GeoDataFrame, ctx: StageContext
    ) -> tuple[gpd.GeoDataFrame, StageResult]:
        """Repair the chunk's invalid geometries.

        Args:
            gdf: The chunk to repair.
            ctx: Run-wide shared state.

        Returns:
            The repaired chunk and a result describing the repairs.
        """
        if len(gdf) == 0:
            return gdf, self._result(gdf, gdf)

        geometries = np.asarray(gdf.geometry.values, dtype=object).copy()
        details: dict[str, object] = {}

        missing = shapely.is_missing(geometries)
        nan_mask = np.zeros(len(geometries), dtype=bool)
        present_idx = np.flatnonzero(~missing)
        if len(present_idx):
            nan_mask[present_idx] = _has_nonfinite_coords(geometries[present_idx])
        details["nan_coord_features"] = int(nan_mask.sum())

        # Candidates are present, finite, and currently invalid.
        candidates = ~missing & ~nan_mask
        target = np.zeros(len(geometries), dtype=bool)
        if candidates.any():
            idx = np.flatnonzero(candidates)
            target[idx[~shapely.is_valid(geometries[idx])]] = True

        n_target = int(target.sum())
        details["attempted"] = n_target
        details["method"] = self.options.method

        repaired_by_fallback = 0
        if n_target:
            idx = np.flatnonzero(target)
            repaired = self._make_valid(geometries[idx])

            still_invalid = ~shapely.is_valid(repaired) | shapely.is_missing(repaired)
            if self.options.buffer_zero_fallback and still_invalid.any():
                fallback_idx = np.flatnonzero(still_invalid)
                fallback = shapely.buffer(repaired[fallback_idx], 0.0)
                fixed = shapely.is_valid(fallback) & ~shapely.is_missing(fallback)
                repaired[fallback_idx[fixed]] = fallback[fixed]
                repaired_by_fallback = int(fixed.sum())

            geometries[idx] = repaired
            details["repaired"] = int(
                (shapely.is_valid(repaired) & ~shapely.is_missing(repaired)).sum()
            )
            details["unrepairable"] = n_target - int(details["repaired"])
        else:
            details["repaired"] = 0
            details["unrepairable"] = 0
        details["buffer_zero_fallback_used"] = repaired_by_fallback

        out = gdf.copy()
        out.geometry = gpd.GeoSeries(geometries, index=gdf.index, crs=gdf.crs)

        keep = np.ones(len(out), dtype=bool)
        if self.options.drop_nan_coords:
            keep &= ~nan_mask
        if self.options.on_collapse == "drop":
            collapsed = shapely.is_missing(geometries)
            non_missing = np.flatnonzero(~collapsed)
            if len(non_missing):
                empty = shapely.is_empty(geometries[non_missing])
                collapsed[non_missing[empty]] = True
            # A feature that arrived empty was not collapsed by this stage; only
            # count and drop geometries this stage actually emptied.
            collapsed &= target | nan_mask
            details["collapsed_dropped"] = int((collapsed & keep).sum())
            keep &= ~collapsed

        dropped = int((~keep).sum())
        if dropped:
            out = out.loc[keep]

        return out, self._result(gdf, out, changed=n_target, dropped=dropped, details=details)

    def _make_valid(self, geometries: np.ndarray) -> np.ndarray:
        """Call ``shapely.make_valid`` with the configured algorithm.

        Args:
            geometries: Object array of invalid geometries.

        Returns:
            Object array of repair results, aligned with the input.
        """
        if self.options.method == "structure":
            return shapely.make_valid(
                geometries, method="structure", keep_collapsed=self.options.keep_collapsed
            )
        return shapely.make_valid(geometries, method="linework")
