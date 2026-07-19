"""Core abstractions shared by every repair stage.

A stage is a small, independently testable transformation over a
:class:`geopandas.GeoDataFrame`. Stages are composed into a pipeline by
:mod:`geometry_repair.pipeline`, receive chunks of rows, and report what they
changed via :class:`StageResult`.

All stages must operate on whole arrays using the Shapely 2.x vectorized API.
Per-row ``.apply()`` is deliberately avoided everywhere in this package.
"""

from __future__ import annotations

import logging
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, ClassVar, Protocol, runtime_checkable

import geopandas as gpd
from pydantic import BaseModel, ConfigDict
from pyproj import CRS

logger = logging.getLogger(__name__)

__all__ = [
    "StageContext",
    "StageOptions",
    "StageResult",
    "RepairStage",
    "BaseStage",
    "merge_details",
]


class StageOptions(BaseModel):
    """Base class for per-stage option models.

    Options are validated with pydantic so that a typo in a YAML config file is
    reported as a configuration error rather than silently ignored.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)


@dataclass
class StageContext:
    """Mutable state shared by all stages for the duration of one run.

    Attributes:
        target_crs: The CRS the pipeline is normalizing to, once known.
        source_crs_counts: Histogram of source CRS (as authority strings or
            WKT-derived names) seen across all input chunks.
        warnings: Human-readable warnings accumulated during the run. These are
            surfaced in the report rather than raised.
        chunk_index: Zero-based index of the chunk currently being processed.
    """

    target_crs: CRS | None = None
    source_crs_counts: dict[str, int] = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)
    chunk_index: int = 0

    def warn(self, message: str) -> None:
        """Record a warning once, and emit it to the logger.

        Repeated identical warnings (common when chunking) are de-duplicated so
        the report stays readable.

        Args:
            message: The warning text.
        """
        if message not in self.warnings:
            self.warnings.append(message)
            logger.warning(message)


@dataclass
class StageResult:
    """What a single stage did, accumulated across all chunks.

    Attributes:
        name: The stage's registered name.
        features_in: Number of features handed to the stage.
        features_out: Number of features the stage emitted.
        changed: Number of features whose geometry the stage modified.
        dropped: Number of features the stage removed.
        added: Number of features the stage created (for example by exploding
            multi-part geometries).
        seconds: Cumulative wall time spent inside the stage.
        details: Stage-specific counters, merged across chunks by
            :func:`merge_details`.
    """

    name: str
    features_in: int = 0
    features_out: int = 0
    changed: int = 0
    dropped: int = 0
    added: int = 0
    seconds: float = 0.0
    details: dict[str, Any] = field(default_factory=dict)

    def merge(self, other: StageResult) -> None:
        """Fold another result for the same stage into this one.

        Args:
            other: Result produced for a later chunk.

        Raises:
            ValueError: If the two results are for different stages.
        """
        if other.name != self.name:
            raise ValueError(f"cannot merge results for {self.name!r} and {other.name!r}")
        self.features_in += other.features_in
        self.features_out += other.features_out
        self.changed += other.changed
        self.dropped += other.dropped
        self.added += other.added
        self.seconds += other.seconds
        self.details = merge_details(self.details, other.details)

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serializable view of this result."""
        return {
            "stage": self.name,
            "features_in": self.features_in,
            "features_out": self.features_out,
            "changed": self.changed,
            "dropped": self.dropped,
            "added": self.added,
            "seconds": round(self.seconds, 6),
            "details": self.details,
        }


def merge_details(left: dict[str, Any], right: dict[str, Any]) -> dict[str, Any]:
    """Recursively merge two stage-detail dictionaries.

    Numbers are summed, nested dictionaries are merged recursively, lists are
    concatenated without duplicates, and any other type is overwritten by the
    right-hand value. This lets a stage report simple counters without having to
    know that it will be called once per chunk.

    Args:
        left: Accumulated details.
        right: Details from the latest chunk.

    Returns:
        A new merged dictionary.
    """
    merged: dict[str, Any] = dict(left)
    for key, value in right.items():
        if key not in merged:
            merged[key] = value
        elif isinstance(merged[key], dict) and isinstance(value, dict):
            merged[key] = merge_details(merged[key], value)
        elif isinstance(merged[key], bool) or isinstance(value, bool):
            merged[key] = value
        elif isinstance(merged[key], (int, float)) and isinstance(value, (int, float)):
            merged[key] = merged[key] + value
        elif isinstance(merged[key], list) and isinstance(value, list):
            combined = list(merged[key])
            combined.extend(item for item in value if item not in combined)
            merged[key] = combined
        else:
            merged[key] = value
    return merged


@runtime_checkable
class RepairStage(Protocol):
    """Structural type every repair stage satisfies."""

    name: ClassVar[str]
    summary: ClassVar[str]

    def apply(
        self, gdf: gpd.GeoDataFrame, ctx: StageContext
    ) -> tuple[gpd.GeoDataFrame, StageResult]:
        """Transform one chunk of features."""
        ...

    def finalize(self, ctx: StageContext) -> tuple[gpd.GeoDataFrame | None, StageResult | None]:
        """Emit any features the stage was holding back."""
        ...


class BaseStage(ABC):
    """Convenience base class implementing the :class:`RepairStage` protocol.

    Subclasses declare a ``name``, a ``summary``, an ``Options`` model, and
    implement :meth:`apply`.
    """

    name: ClassVar[str] = "base"
    summary: ClassVar[str] = ""
    Options: ClassVar[type[StageOptions]] = StageOptions

    def __init__(self, options: StageOptions | None = None) -> None:
        """Create the stage.

        Args:
            options: Validated options; defaults are used when omitted.
        """
        self.options = options if options is not None else self.Options()

    @abstractmethod
    def apply(
        self, gdf: gpd.GeoDataFrame, ctx: StageContext
    ) -> tuple[gpd.GeoDataFrame, StageResult]:
        """Transform one chunk of features.

        Args:
            gdf: The chunk to transform. Stages must not mutate it in place.
            ctx: Run-wide shared state.

        Returns:
            The transformed chunk and a result describing what changed.
        """
        raise NotImplementedError

    def finalize(self, ctx: StageContext) -> tuple[gpd.GeoDataFrame | None, StageResult | None]:
        """Emit features held back across chunks.

        Most stages are purely per-chunk and return ``(None, None)``. Stages
        that buffer (notably :class:`~geometry_repair.stages.dedupe.DedupeStage`
        when a tie-break column is configured) override this.

        Args:
            ctx: Run-wide shared state.

        Returns:
            A trailing chunk and its result, or ``(None, None)``.
        """
        return None, None

    def _result(self, gdf_in: gpd.GeoDataFrame, gdf_out: gpd.GeoDataFrame, **kwargs: Any) -> StageResult:
        """Build a :class:`StageResult` with input/output counts filled in.

        Args:
            gdf_in: The chunk as received.
            gdf_out: The chunk as emitted.
            **kwargs: Additional :class:`StageResult` fields.

        Returns:
            A populated result.
        """
        return StageResult(
            name=self.name,
            features_in=len(gdf_in),
            features_out=len(gdf_out),
            **kwargs,
        )

    def __repr__(self) -> str:
        return f"{type(self).__name__}(options={self.options!r})"
