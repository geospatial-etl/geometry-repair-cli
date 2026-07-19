"""Batch geometry cleaning for vector datasets.

``geometry_repair`` runs an ordered, configurable pipeline of repair stages over
any GeoPandas-readable dataset and emits a cleaned dataset plus a before/after
validity report.

Typical library use:

    >>> from geometry_repair import RepairPipeline, default_config
    >>> config = default_config(verify=True)
    >>> report = RepairPipeline(config).run("dirty.gpkg", "clean.gpkg")
    >>> report.after.invalid
    0

Every stage operates on whole numpy arrays through the Shapely 2.x array API.
No part of this package uses per-row ``.apply()``.
"""

from __future__ import annotations

import logging

from .config import RepairConfig, StageSpec, default_config, load_config
from .errors import (
    EXIT_CODES,
    EXIT_CONFIG,
    EXIT_ERROR,
    EXIT_INVALID_GEOMETRY,
    EXIT_OK,
    EXIT_USAGE,
    ConfigError,
    GeometryRepairError,
    InputError,
    ValidationFailed,
)
from .geometry import GeometrySnapshot, classify_invalidity, polsby_popper
from .pipeline import (
    RepairPipeline,
    inspect_dataset,
    repair_dataset,
    verify_dataset,
)
from .report import RepairReport, render_html, render_json, render_table
from .stages import (
    DEFAULT_STAGE_ORDER,
    STAGE_REGISTRY,
    BaseStage,
    CloseRingsStage,
    DedupeStage,
    DropEmptyStage,
    ExplodeMultipartStage,
    Force2DStage,
    MakeValidStage,
    NormalizeCrsStage,
    RepairStage,
    SnapSliversStage,
    StageContext,
    StageResult,
    ValidateStage,
    build_stage,
)

__version__ = "0.1.0"

__all__ = [
    "__version__",
    "RepairPipeline",
    "RepairConfig",
    "RepairReport",
    "StageSpec",
    "GeometrySnapshot",
    "StageContext",
    "StageResult",
    "BaseStage",
    "RepairStage",
    "STAGE_REGISTRY",
    "DEFAULT_STAGE_ORDER",
    "build_stage",
    "default_config",
    "load_config",
    "repair_dataset",
    "inspect_dataset",
    "verify_dataset",
    "classify_invalidity",
    "polsby_popper",
    "render_table",
    "render_json",
    "render_html",
    "CloseRingsStage",
    "DedupeStage",
    "DropEmptyStage",
    "ExplodeMultipartStage",
    "Force2DStage",
    "MakeValidStage",
    "NormalizeCrsStage",
    "SnapSliversStage",
    "ValidateStage",
    "GeometryRepairError",
    "ConfigError",
    "InputError",
    "ValidationFailed",
    "EXIT_CODES",
    "EXIT_OK",
    "EXIT_ERROR",
    "EXIT_USAGE",
    "EXIT_INVALID_GEOMETRY",
    "EXIT_CONFIG",
]

# Library code must not configure logging for its consumers; this only prevents
# "no handler" warnings when the library is used without any logging setup.
logging.getLogger(__name__).addHandler(logging.NullHandler())
