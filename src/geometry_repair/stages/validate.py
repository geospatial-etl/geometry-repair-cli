"""The ``validate`` stage: classify invalidity without changing geometry."""

from __future__ import annotations

import logging
from typing import ClassVar

import geopandas as gpd
import numpy as np
import shapely
from pydantic import Field

from ..errors import ValidationFailed
from ..geometry import classify_invalidity
from .base import BaseStage, StageContext, StageOptions, StageResult

logger = logging.getLogger(__name__)

__all__ = ["ValidateStage", "ValidateOptions"]


class ValidateOptions(StageOptions):
    """Options for the ``validate`` stage.

    Attributes:
        on_invalid: What to do when invalid geometries are present. ``ignore``
            records counts only, ``warn`` additionally emits a warning, and
            ``fail`` aborts the run.
        max_examples: How many example geometries to record per reason, as
            truncated WKT, to help diagnose systematic problems.
        example_wkt_chars: Maximum length of each recorded WKT example.
    """

    on_invalid: str = Field(
        default="ignore",
        pattern="^(ignore|warn|fail)$",
        description="Policy when invalid geometries are found: ignore, warn, or fail.",
    )
    max_examples: int = Field(
        default=2, ge=0, le=25, description="Example geometries to record per reason."
    )
    example_wkt_chars: int = Field(
        default=120, ge=20, le=2000, description="Truncation length for recorded WKT examples."
    )


class ValidateStage(BaseStage):
    """Classify geometry validity and record a breakdown by reason.

    This stage never modifies geometry. It exists so that a run can report *why*
    inputs were broken, and so that a pipeline can be configured to fail fast on
    dirty input instead of silently repairing it.
    """

    name: ClassVar[str] = "validate"
    summary: ClassVar[str] = "Classify invalid geometries by reason; optionally fail on any."
    Options: ClassVar[type[StageOptions]] = ValidateOptions

    options: ValidateOptions

    def apply(
        self, gdf: gpd.GeoDataFrame, ctx: StageContext
    ) -> tuple[gpd.GeoDataFrame, StageResult]:
        """Classify the chunk's geometries.

        Args:
            gdf: The chunk to inspect.
            ctx: Run-wide shared state.

        Returns:
            The chunk unchanged, and a result carrying the reason breakdown.

        Raises:
            ValidationFailed: If ``on_invalid`` is ``fail`` and any geometry is
                invalid.
        """
        geometries = np.asarray(gdf.geometry.values, dtype=object)
        reasons = classify_invalidity(geometries)
        total_invalid = sum(reasons.values())

        details: dict[str, object] = {
            "reasons": reasons,
            "invalid": total_invalid,
            "valid": len(gdf) - total_invalid,
        }
        if self.options.max_examples and total_invalid:
            details["examples"] = self._collect_examples(geometries)

        if total_invalid:
            message = (
                f"{total_invalid} invalid geometr"
                f"{'y' if total_invalid == 1 else 'ies'} found: "
                + ", ".join(f"{k}={v}" for k, v in sorted(reasons.items()))
            )
            if self.options.on_invalid == "fail":
                raise ValidationFailed(message)
            if self.options.on_invalid == "warn":
                ctx.warn(message)

        return gdf, self._result(gdf, gdf, details=details)

    def _collect_examples(self, geometries: np.ndarray) -> dict[str, list[str]]:
        """Record a few truncated WKT samples per invalidity reason.

        Args:
            geometries: Object array of Shapely geometries.

        Returns:
            A mapping of reason slug to a list of WKT snippets.
        """
        from ..geometry import _canonical_reason, _has_nonfinite_coords

        examples: dict[str, list[str]] = {}
        if len(geometries) == 0:
            return examples

        missing = shapely.is_missing(geometries)
        present = geometries[~missing]
        if len(present) == 0:
            return examples
        finite = present[~_has_nonfinite_coords(present)]
        if len(finite) == 0:
            return examples

        invalid = finite[~shapely.is_valid(finite)]
        if len(invalid) == 0:
            return examples

        raw_reasons = shapely.is_valid_reason(invalid)
        wkt = shapely.to_wkt(invalid, rounding_precision=6)
        limit = self.options.example_wkt_chars
        for reason, geom_wkt in zip(raw_reasons, wkt):
            slug = _canonical_reason(str(reason))
            bucket = examples.setdefault(slug, [])
            if len(bucket) >= self.options.max_examples:
                continue
            text = str(geom_wkt)
            bucket.append(text if len(text) <= limit else text[: limit - 3] + "...")
        return examples
