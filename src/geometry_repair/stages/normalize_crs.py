"""The ``normalize_crs`` stage: bring every input onto one coordinate system."""

from __future__ import annotations

import logging
from typing import ClassVar

import geopandas as gpd
from pydantic import Field
from pyproj import CRS

from ..errors import InputError
from ..geometry import crs_label
from .base import BaseStage, StageContext, StageOptions, StageResult

logger = logging.getLogger(__name__)

__all__ = ["NormalizeCrsStage", "NormalizeCrsOptions"]


class NormalizeCrsOptions(StageOptions):
    """Options for the ``normalize_crs`` stage.

    Attributes:
        target: The CRS to reproject to, as any pyproj-readable string such as
            ``"EPSG:3857"``. When omitted, the CRS of the first chunk that has
            one is adopted as the target, which normalizes a mixed-CRS input set
            onto its first member.
        on_missing_crs: What to do when a chunk has no CRS at all: ``fail``
            aborts, ``assume`` applies ``assume_crs``.
        assume_crs: The CRS to attach to chunks that declare none. Required when
            ``on_missing_crs`` is ``assume``.
    """

    target: str | None = Field(
        default=None, description="Target CRS, for example EPSG:3857. Defaults to the first CRS seen."
    )
    on_missing_crs: str = Field(
        default="fail",
        pattern="^(fail|assume)$",
        description="Policy when input has no CRS: fail or assume.",
    )
    assume_crs: str | None = Field(
        default=None, description="CRS to assume when input declares none."
    )


class NormalizeCrsStage(BaseStage):
    """Reproject features onto a single target CRS and record what was seen.

    This stage is placed early in the default pipeline on purpose. Every later
    stage that takes a tolerance — the precision grid size and the sliver area
    threshold in particular — expresses that tolerance in CRS units, so the CRS
    must be settled before those numbers mean anything.
    """

    name: ClassVar[str] = "normalize_crs"
    summary: ClassVar[str] = "Reproject to a target CRS; report the source CRS histogram."
    Options: ClassVar[type[StageOptions]] = NormalizeCrsOptions

    options: NormalizeCrsOptions

    def apply(
        self, gdf: gpd.GeoDataFrame, ctx: StageContext
    ) -> tuple[gpd.GeoDataFrame, StageResult]:
        """Reproject the chunk onto the target CRS.

        Args:
            gdf: The chunk to reproject.
            ctx: Run-wide shared state; the resolved target CRS is stored here.

        Returns:
            The reprojected chunk and a result recording source and target CRS.

        Raises:
            InputError: If the chunk has no CRS and the policy is ``fail``, or
                if ``assume`` is configured without ``assume_crs``.
        """
        source = gdf.crs
        working = gdf

        if source is None:
            if self.options.on_missing_crs == "fail":
                raise InputError(
                    "input has no CRS; set normalize_crs.on_missing_crs=assume with "
                    "assume_crs, or use --assume-crs"
                )
            if self.options.assume_crs is None:
                raise InputError(
                    "normalize_crs.on_missing_crs is 'assume' but assume_crs is not set"
                )
            assumed = CRS.from_user_input(self.options.assume_crs)
            working = gdf.set_crs(assumed, allow_override=True)
            source = assumed
            ctx.warn(f"input had no CRS; assuming {crs_label(assumed)}")

        label = crs_label(source)
        ctx.source_crs_counts[label] = ctx.source_crs_counts.get(label, 0) + len(gdf)

        target = self._resolve_target(source, ctx)
        details: dict[str, object] = {
            "source_crs": ctx.source_crs_counts.copy(),
            "target_crs": crs_label(target),
        }

        if CRS.from_user_input(source).equals(target):
            details["reprojected"] = 0
            return working, self._result(gdf, working, details=details)

        out = working.to_crs(target)
        details["reprojected"] = len(out)
        return out, self._result(gdf, out, changed=len(out), details=details)

    def _resolve_target(self, source: CRS, ctx: StageContext) -> CRS:
        """Determine the target CRS, caching it on the context.

        Args:
            source: The CRS of the current chunk.
            ctx: Run-wide shared state.

        Returns:
            The CRS all output will be expressed in.
        """
        if ctx.target_crs is not None:
            return ctx.target_crs
        if self.options.target is not None:
            ctx.target_crs = CRS.from_user_input(self.options.target)
        else:
            ctx.target_crs = CRS.from_user_input(source)
            logger.debug("adopting %s as target CRS", crs_label(ctx.target_crs))
        return ctx.target_crs
