"""Repair stages and the registry that maps names onto them."""

from __future__ import annotations

from ..errors import ConfigError
from .base import (
    BaseStage,
    RepairStage,
    StageContext,
    StageOptions,
    StageResult,
    merge_details,
)
from .dedupe import DedupeOptions, DedupeStage
from .make_valid import MakeValidOptions, MakeValidStage
from .normalize_crs import NormalizeCrsOptions, NormalizeCrsStage
from .normalizers import (
    CloseRingsOptions,
    CloseRingsStage,
    DropEmptyOptions,
    DropEmptyStage,
    ExplodeMultipartOptions,
    ExplodeMultipartStage,
    Force2DOptions,
    Force2DStage,
)
from .snap_slivers import SnapSliversOptions, SnapSliversStage
from .validate import ValidateOptions, ValidateStage

__all__ = [
    "BaseStage",
    "RepairStage",
    "StageContext",
    "StageOptions",
    "StageResult",
    "merge_details",
    "STAGE_REGISTRY",
    "DEFAULT_STAGE_ORDER",
    "get_stage_class",
    "build_stage",
    "CloseRingsOptions",
    "CloseRingsStage",
    "DedupeOptions",
    "DedupeStage",
    "DropEmptyOptions",
    "DropEmptyStage",
    "ExplodeMultipartOptions",
    "ExplodeMultipartStage",
    "Force2DOptions",
    "Force2DStage",
    "MakeValidOptions",
    "MakeValidStage",
    "NormalizeCrsOptions",
    "NormalizeCrsStage",
    "SnapSliversOptions",
    "SnapSliversStage",
    "ValidateOptions",
    "ValidateStage",
]

#: Every stage this tool knows about, keyed by its configuration name.
STAGE_REGISTRY: dict[str, type[BaseStage]] = {
    stage.name: stage
    for stage in (
        DropEmptyStage,
        Force2DStage,
        CloseRingsStage,
        NormalizeCrsStage,
        ValidateStage,
        MakeValidStage,
        SnapSliversStage,
        ExplodeMultipartStage,
        DedupeStage,
    )
}

#: The order stages run in unless a config file says otherwise. The reasoning
#: behind this order is documented in the README's design notes.
DEFAULT_STAGE_ORDER: tuple[str, ...] = (
    "drop_empty",
    "force_2d",
    "close_rings",
    "normalize_crs",
    "validate",
    "make_valid",
    "snap_slivers",
    "explode_multipart",
    "dedupe",
)


def get_stage_class(name: str) -> type[BaseStage]:
    """Look up a stage class by its registered name.

    Args:
        name: The stage name, for example ``"make_valid"``.

    Returns:
        The stage class.

    Raises:
        ConfigError: If no stage is registered under that name.
    """
    try:
        return STAGE_REGISTRY[name]
    except KeyError:
        known = ", ".join(sorted(STAGE_REGISTRY))
        raise ConfigError(f"unknown stage {name!r}; available stages: {known}") from None


def build_stage(name: str, options: dict[str, object] | None = None) -> BaseStage:
    """Instantiate a stage from its name and a plain options mapping.

    Args:
        name: The stage name.
        options: Raw option values, validated against the stage's option model.

    Returns:
        A configured stage instance.

    Raises:
        ConfigError: If the stage is unknown or the options are invalid.
    """
    stage_class = get_stage_class(name)
    try:
        validated = stage_class.Options(**(options or {}))
    except Exception as exc:  # pydantic ValidationError and friends
        raise ConfigError(f"invalid options for stage {name!r}: {exc}") from exc
    return stage_class(validated)
