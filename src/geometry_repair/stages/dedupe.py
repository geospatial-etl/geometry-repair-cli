"""The ``dedupe`` stage: exact and fuzzy spatial deduplication."""

from __future__ import annotations

import logging
from typing import Any, ClassVar

import geopandas as gpd
import numpy as np
import shapely
from pydantic import Field, model_validator

from ..errors import ConfigError
from ..geometry import normalized_wkb_digest
from .base import BaseStage, StageContext, StageOptions, StageResult

logger = logging.getLogger(__name__)

__all__ = ["DedupeStage", "DedupeOptions"]


class DedupeOptions(StageOptions):
    """Options for the ``dedupe`` stage.

    Attributes:
        exact: Enable exact deduplication by normalized-WKB digest. Two features
            match when their geometries are identical up to vertex order and ring
            orientation.
        fuzzy: Enable fuzzy deduplication. Candidates are found by snapping
            centroids to a grid, then confirmed by intersection-over-union.
        fuzzy_grid_size: Size of the centroid snapping grid, in CRS units. Only
            features whose centroids land in the same or an adjacent cell are
            ever compared.
        min_iou: Intersection-over-union above which two fuzzy candidates are
            considered the same feature.
        max_candidates_per_cell: Upper bound on retained representatives per grid
            cell, which bounds memory on pathological inputs.
        tie_break_column: Attribute deciding which of a duplicate set survives.
            When unset, the first feature seen wins and the stage streams.
        tie_break: How to use ``tie_break_column``: ``max``, ``min``, ``first``,
            or ``last``.
    """

    exact: bool = Field(default=True, description="Deduplicate by normalized geometry digest.")
    fuzzy: bool = Field(default=False, description="Deduplicate by centroid grid plus IoU.")
    fuzzy_grid_size: float = Field(
        default=1.0, gt=0.0, description="Centroid snapping grid size in CRS units."
    )
    min_iou: float = Field(
        default=0.98, gt=0.0, le=1.0, description="Minimum intersection-over-union for a fuzzy match."
    )
    max_candidates_per_cell: int = Field(
        default=64, ge=1, description="Maximum retained representatives per grid cell."
    )
    tie_break_column: str | None = Field(
        default=None, description="Attribute deciding which duplicate survives."
    )
    tie_break: str = Field(
        default="first",
        pattern="^(max|min|first|last)$",
        description="Rule applied to tie_break_column: max, min, first, or last.",
    )

    @model_validator(mode="after")
    def _check_tie_break(self) -> DedupeOptions:
        """Ensure a tie-break rule that needs a column has one."""
        if self.tie_break in ("max", "min") and not self.tie_break_column:
            raise ValueError(f"tie_break={self.tie_break!r} requires tie_break_column")
        if not self.exact and not self.fuzzy:
            raise ValueError("dedupe requires at least one of exact or fuzzy to be enabled")
        return self


class DedupeStage(BaseStage):
    """Remove duplicate features, exactly and optionally approximately.

    The stage has two modes, chosen by the tie-break rule:

    * **Streaming** (``tie_break`` is ``first``): only a set of seen keys is
      retained, and survivors are emitted with the chunk they arrived in. Memory
      grows with the number of *distinct* features.
    * **Buffered** (``tie_break`` is ``max``, ``min``, or ``last``): the winner
      of a duplicate set cannot be known until the input is exhausted, so
      survivors are held and emitted from :meth:`finalize`. Memory grows with the
      full output size.

    Deduplication runs last in the default pipeline because two features are only
    reliably comparable once they share a CRS, a coordinate precision, and a
    multi-part convention.
    """

    name: ClassVar[str] = "dedupe"
    summary: ClassVar[str] = "Drop duplicate features by geometry digest, optionally with fuzzy IoU."
    Options: ClassVar[type[StageOptions]] = DedupeOptions

    options: DedupeOptions

    def __init__(self, options: StageOptions | None = None) -> None:
        """Create the stage and its cross-chunk state."""
        super().__init__(options)
        self._seen: set[bytes] = set()
        self._cells: dict[tuple[int, int], list[tuple[bytes, Any]]] = {}
        self._buffer: dict[bytes, tuple[Any, dict[str, Any]]] = {}
        self._buffering = self.options.tie_break in ("max", "min", "last")
        self._crs: Any = None
        self._columns: list[str] | None = None
        self._duplicates = 0
        self._fuzzy_matches = 0

    @property
    def buffering(self) -> bool:
        """Whether the stage holds survivors back until :meth:`finalize`."""
        return self._buffering

    def apply(
        self, gdf: gpd.GeoDataFrame, ctx: StageContext
    ) -> tuple[gpd.GeoDataFrame, StageResult]:
        """Deduplicate the chunk against everything seen so far.

        Args:
            gdf: The chunk to deduplicate.
            ctx: Run-wide shared state.

        Returns:
            The surviving features (empty in buffered mode) and a result.

        Raises:
            ConfigError: If ``tie_break_column`` is not present in the data.
        """
        if len(gdf) == 0:
            return gdf, self._result(gdf, gdf)

        self._crs = gdf.crs
        if self._columns is None:
            self._columns = list(gdf.columns)

        column = self.options.tie_break_column
        if column is not None and column not in gdf.columns:
            raise ConfigError(
                f"dedupe.tie_break_column {column!r} is not a column in the input; "
                f"available columns: {', '.join(map(str, gdf.columns))}"
            )

        geometries = np.asarray(gdf.geometry.values, dtype=object)
        keys = self._keys_for(geometries)

        if self._buffering:
            return self._apply_buffered(gdf, keys)
        return self._apply_streaming(gdf, keys)

    def _keys_for(self, geometries: np.ndarray) -> np.ndarray:
        """Compute a deduplication key for every geometry in a chunk.

        Exact keys are normalized-WKB digests. Fuzzy keys replace an exact key
        with the key of an already-seen, sufficiently overlapping neighbour.

        Args:
            geometries: Object array of Shapely geometries.

        Returns:
            Object array of ``bytes`` keys.
        """
        keys = normalized_wkb_digest(geometries)
        if not self.options.exact:
            # Without exact matching every feature starts unique; fuzzy matching
            # below is then the only thing that can collapse them.
            keys = np.array(
                [k + b"|u" + str(i).encode() for i, k in enumerate(keys)], dtype=object
            )
        if self.options.fuzzy:
            keys = self._apply_fuzzy(geometries, keys)
        return keys

    def _apply_fuzzy(self, geometries: np.ndarray, keys: np.ndarray) -> np.ndarray:
        """Collapse keys of features that approximately match a known feature.

        Args:
            geometries: Object array of Shapely geometries.
            keys: Exact keys, updated and returned.

        Returns:
            The possibly-rewritten key array.
        """
        grid = self.options.fuzzy_grid_size
        present = ~shapely.is_missing(geometries)
        if not present.any():
            return keys

        centroids = np.full(len(geometries), None, dtype=object)
        idx = np.flatnonzero(present)
        centroids[idx] = shapely.centroid(geometries[idx])
        cx = np.full(len(geometries), np.nan)
        cy = np.full(len(geometries), np.nan)
        cx[idx] = shapely.get_x(centroids[idx])
        cy[idx] = shapely.get_y(centroids[idx])

        with np.errstate(invalid="ignore"):
            gx = np.floor(cx / grid)
            gy = np.floor(cy / grid)

        for position in idx:
            if not np.isfinite(gx[position]):
                continue
            geom = geometries[position]
            cell = (int(gx[position]), int(gy[position]))
            match = self._find_fuzzy_match(geom, cell)
            if match is not None:
                keys[position] = match
                self._fuzzy_matches += 1
            else:
                bucket = self._cells.setdefault(cell, [])
                if len(bucket) < self.options.max_candidates_per_cell:
                    bucket.append((keys[position], geom))
        return keys

    def _find_fuzzy_match(self, geom: Any, cell: tuple[int, int]) -> bytes | None:
        """Look for an already-seen feature that overlaps ``geom`` enough.

        Neighbouring cells are searched too, because two near-identical features
        can still have centroids that fall either side of a cell boundary.

        Args:
            geom: The geometry to match.
            cell: Its grid cell.

        Returns:
            The key of the matching representative, or ``None``.
        """
        best_key: bytes | None = None
        best_iou = self.options.min_iou
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                bucket = self._cells.get((cell[0] + dx, cell[1] + dy))
                if not bucket:
                    continue
                candidates = np.array([c[1] for c in bucket], dtype=object)
                iou = _iou(geom, candidates)
                if len(iou) == 0:
                    continue
                position = int(np.argmax(iou))
                if iou[position] >= best_iou:
                    best_iou = float(iou[position])
                    best_key = bucket[position][0]
        return best_key

    def _apply_streaming(
        self, gdf: gpd.GeoDataFrame, keys: np.ndarray
    ) -> tuple[gpd.GeoDataFrame, StageResult]:
        """Emit the first feature seen for each key and drop the rest.

        Args:
            gdf: The chunk being processed.
            keys: Deduplication keys for the chunk.

        Returns:
            The surviving features and a result.
        """
        keep = np.ones(len(gdf), dtype=bool)
        for position, key in enumerate(keys):
            if key in self._seen:
                keep[position] = False
            else:
                self._seen.add(key)

        dropped = int((~keep).sum())
        self._duplicates += dropped
        out = gdf.loc[keep] if dropped else gdf
        return out, self._result(
            gdf,
            out,
            dropped=dropped,
            details={
                "duplicates_removed": dropped,
                "fuzzy_matches": self._fuzzy_matches,
                "mode": "streaming",
                "unique_keys": len(self._seen),
            },
        )

    def _apply_buffered(
        self, gdf: gpd.GeoDataFrame, keys: np.ndarray
    ) -> tuple[gpd.GeoDataFrame, StageResult]:
        """Hold the best feature per key back until the input is exhausted.

        Args:
            gdf: The chunk being processed.
            keys: Deduplication keys for the chunk.

        Returns:
            An empty frame and a result.
        """
        records = gdf.to_dict(orient="records")
        geometry_column = gdf.geometry.name
        column = self.options.tie_break_column
        rule = self.options.tie_break
        dropped = 0

        for key, record in zip(keys, records):
            geom = record[geometry_column]
            existing = self._buffer.get(key)
            if existing is None:
                self._buffer[key] = (geom, record)
                continue
            dropped += 1
            if self._prefers(record, existing[1], column, rule):
                self._buffer[key] = (geom, record)

        self._duplicates += dropped
        empty = gdf.iloc[0:0]
        return empty, self._result(
            gdf,
            empty,
            dropped=dropped,
            details={
                "duplicates_removed": dropped,
                "fuzzy_matches": self._fuzzy_matches,
                "mode": "buffered",
                "unique_keys": len(self._buffer),
            },
        )

    @staticmethod
    def _prefers(
        candidate: dict[str, Any], incumbent: dict[str, Any], column: str | None, rule: str
    ) -> bool:
        """Decide whether ``candidate`` should replace ``incumbent``.

        Values that cannot be compared (``None``, or mismatched types) never
        displace an incumbent, so the result stays deterministic on messy data.

        Args:
            candidate: The newly seen record.
            incumbent: The record currently held for this key.
            column: The tie-break column, if any.
            rule: One of ``max``, ``min``, ``first``, ``last``.

        Returns:
            ``True`` if the candidate wins.
        """
        if rule == "first":
            return False
        if rule == "last":
            return True
        if column is None:
            return False
        new_value = candidate.get(column)
        old_value = incumbent.get(column)
        if new_value is None:
            return False
        if old_value is None:
            return True
        try:
            return new_value > old_value if rule == "max" else new_value < old_value
        except TypeError:
            logger.debug("tie-break values for %r are not comparable; keeping incumbent", column)
            return False

    def finalize(self, ctx: StageContext) -> tuple[gpd.GeoDataFrame | None, StageResult | None]:
        """Emit buffered survivors, if the stage was buffering.

        Args:
            ctx: Run-wide shared state.

        Returns:
            The survivors and a result, or ``(None, None)`` in streaming mode.
        """
        if not self._buffering or not self._buffer:
            return None, None

        records = [record for _, record in self._buffer.values()]
        out = gpd.GeoDataFrame(records, columns=self._columns, crs=self._crs)
        self._buffer.clear()
        result = StageResult(
            name=self.name,
            features_in=0,
            features_out=len(out),
            details={"flushed": len(out)},
        )
        return out, result


def _iou(geom: Any, candidates: np.ndarray) -> np.ndarray:
    """Compute intersection-over-union between one geometry and several others.

    Args:
        geom: The geometry to compare.
        candidates: Object array of geometries to compare against.

    Returns:
        Float array of IoU scores; zero where the union has no area.
    """
    if len(candidates) == 0:
        return np.zeros(0, dtype=float)
    intersection = shapely.area(shapely.intersection(geom, candidates))
    union = shapely.area(shapely.union(geom, candidates))
    with np.errstate(divide="ignore", invalid="ignore"):
        score = np.where(union > 0, intersection / union, 0.0)
    return np.nan_to_num(score, nan=0.0, posinf=0.0, neginf=0.0)
