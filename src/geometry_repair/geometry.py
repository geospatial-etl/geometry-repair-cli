"""Vectorized geometry inspection helpers.

Everything here operates on numpy object arrays of Shapely geometries using the
Shapely 2.x array API. No function in this module iterates row by row in Python
beyond the small, bounded work of grouping already-computed string labels.
"""

from __future__ import annotations

import logging
import re
from collections import Counter
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import shapely
from pyproj import CRS

logger = logging.getLogger(__name__)

__all__ = [
    "GeometrySnapshot",
    "INVALIDITY_REASONS",
    "classify_invalidity",
    "geometry_type_histogram",
    "crs_label",
    "normalized_wkb_digest",
    "polsby_popper",
]

#: Canonical invalidity categories this tool reports. GEOS phrases these with a
#: trailing coordinate, so raw reasons are normalized onto these slugs.
INVALIDITY_REASONS: tuple[str, ...] = (
    "self_intersection",
    "ring_self_intersection",
    "duplicate_rings",
    "too_few_points",
    "invalid_coordinate",
    "hole_outside_shell",
    "nested_holes",
    "disconnected_interior",
    "nested_shells",
    "ring_not_closed",
    "other",
)

# Ordered longest-phrase-first so "Ring Self-intersection" wins over
# "Self-intersection".
_REASON_PATTERNS: tuple[tuple[str, str], ...] = (
    ("ring self-intersection", "ring_self_intersection"),
    ("self-intersection", "self_intersection"),
    ("duplicate rings", "duplicate_rings"),
    ("too few points", "too_few_points"),
    ("invalid coordinate", "invalid_coordinate"),
    ("hole lies outside shell", "hole_outside_shell"),
    ("holes are nested", "nested_holes"),
    ("interior is disconnected", "disconnected_interior"),
    ("nested shells", "nested_shells"),
    ("ring not closed", "ring_not_closed"),
)

_COORD_SUFFIX = re.compile(r"\s*\[[^\]]*\]\s*$")


def _canonical_reason(raw: str) -> str:
    """Map a raw GEOS validity message onto a canonical reason slug.

    Args:
        raw: The message returned by ``shapely.is_valid_reason``.

    Returns:
        One of :data:`INVALIDITY_REASONS`.
    """
    text = _COORD_SUFFIX.sub("", raw).strip().lower()
    for needle, slug in _REASON_PATTERNS:
        if needle in text:
            return slug
    return "other"


def classify_invalidity(geometries: np.ndarray) -> dict[str, int]:
    """Count invalid geometries by canonical reason.

    Missing (``None``) geometries are counted under ``"missing"`` and geometries
    containing non-finite coordinates under ``"nan_coords"``; neither is
    something GEOS reports as an invalidity reason, but both are failure modes
    users care about.

    Args:
        geometries: Object array of Shapely geometries.

    Returns:
        A mapping of reason slug to count, containing only non-zero entries.
    """
    counts: Counter[str] = Counter()
    if len(geometries) == 0:
        return {}

    missing = shapely.is_missing(geometries)
    n_missing = int(missing.sum())
    if n_missing:
        counts["missing"] = n_missing

    present = geometries[~missing]
    if len(present) == 0:
        return dict(counts)

    # Non-finite coordinates make GEOS predicates unreliable, so they are
    # detected separately and excluded from the validity check below.
    nan_mask = _has_nonfinite_coords(present)
    n_nan = int(nan_mask.sum())
    if n_nan:
        counts["nan_coords"] = n_nan

    finite = present[~nan_mask]
    if len(finite) == 0:
        return dict(counts)

    invalid = ~shapely.is_valid(finite)
    if not invalid.any():
        return dict(counts)

    reasons = shapely.is_valid_reason(finite[invalid])
    counts.update(_canonical_reason(str(reason)) for reason in reasons)
    return dict(counts)


def _has_nonfinite_coords(geometries: np.ndarray) -> np.ndarray:
    """Return a boolean mask of geometries containing NaN or infinite ordinates.

    Args:
        geometries: Object array of non-missing Shapely geometries.

    Returns:
        Boolean array aligned with ``geometries``.
    """
    coords, index = shapely.get_coordinates(geometries, return_index=True)
    mask = np.zeros(len(geometries), dtype=bool)
    if len(coords) == 0:
        return mask
    bad = ~np.isfinite(coords).all(axis=1)
    if bad.any():
        mask[np.unique(index[bad])] = True
    return mask


def geometry_type_histogram(geometries: np.ndarray) -> dict[str, int]:
    """Count geometries by type name.

    Args:
        geometries: Object array of Shapely geometries.

    Returns:
        A mapping of type name (for example ``"Polygon"``) to count. Missing
        geometries are reported as ``"None"``.
    """
    if len(geometries) == 0:
        return {}
    names = shapely.get_type_id(geometries)
    type_names = {
        -1: "None",
        0: "Point",
        1: "LineString",
        2: "LinearRing",
        3: "Polygon",
        4: "MultiPoint",
        5: "MultiLineString",
        6: "MultiPolygon",
        7: "GeometryCollection",
    }
    values, counts = np.unique(names, return_counts=True)
    return {type_names.get(int(v), f"Unknown({int(v)})"): int(c) for v, c in zip(values, counts)}


def crs_label(crs: CRS | None) -> str:
    """Render a CRS as a short, stable label.

    Args:
        crs: The CRS to label, or ``None``.

    Returns:
        An authority code such as ``"EPSG:4326"``, falling back to the CRS name,
        or ``"<none>"`` when the CRS is undefined.
    """
    if crs is None:
        return "<none>"
    crs = CRS.from_user_input(crs)
    authority = crs.to_authority()
    if authority is not None:
        return f"{authority[0]}:{authority[1]}"
    return crs.name or "<unknown>"


def normalized_wkb_digest(geometries: np.ndarray, digest_size: int = 16) -> np.ndarray:
    """Hash geometries by their normalized WKB representation.

    ``shapely.normalize`` puts rings and components into a canonical order, so
    two geometries that differ only in vertex ordering or ring direction produce
    the same digest. Hashing rather than keeping raw WKB bounds the memory used
    by deduplication on large inputs.

    Args:
        geometries: Object array of Shapely geometries.
        digest_size: Length in bytes of each blake2b digest.

    Returns:
        Object array of ``bytes`` digests. Missing geometries hash to ``b""``.
    """
    import hashlib

    result = np.empty(len(geometries), dtype=object)
    if len(geometries) == 0:
        return result
    missing = shapely.is_missing(geometries)
    result[missing] = b""
    if missing.all():
        return result
    wkb = shapely.to_wkb(shapely.normalize(geometries[~missing]), flavor="iso")
    result[~missing] = [hashlib.blake2b(b, digest_size=digest_size).digest() for b in wkb]
    return result


def polsby_popper(geometries: np.ndarray) -> np.ndarray:
    """Compute the Polsby-Popper compactness score for each geometry.

    The score is ``4 * pi * area / perimeter**2``: 1.0 for a circle and close to
    0.0 for a sliver. Geometries with zero perimeter score 0.0.

    Args:
        geometries: Object array of Shapely geometries.

    Returns:
        Float array of scores aligned with ``geometries``.
    """
    if len(geometries) == 0:
        return np.zeros(0, dtype=float)
    area = shapely.area(geometries)
    perimeter = shapely.length(geometries)
    with np.errstate(divide="ignore", invalid="ignore"):
        score = np.where(perimeter > 0, 4.0 * np.pi * area / np.square(perimeter), 0.0)
    return np.nan_to_num(score, nan=0.0, posinf=0.0, neginf=0.0)


@dataclass
class GeometrySnapshot:
    """Aggregate statistics for a set of geometries at one point in the pipeline.

    Snapshots are taken on every input chunk and every output chunk, then summed,
    which is what lets the report show accurate before/after figures without any
    stage having to cooperate.

    Attributes:
        feature_count: Number of features seen.
        valid: Number of geometries that pass ``shapely.is_valid``.
        invalid: Number of geometries that fail validation, are missing, or
            contain non-finite coordinates.
        empty: Number of empty geometries.
        reasons: Invalidity counts by canonical reason.
        geometry_types: Histogram of geometry type names.
        total_area: Sum of geometry areas, in the units of ``crs``.
        total_length: Sum of geometry lengths, in the units of ``crs``.
        crs: Label of the CRS the geometries were in when sampled.
    """

    feature_count: int = 0
    valid: int = 0
    invalid: int = 0
    empty: int = 0
    reasons: dict[str, int] = field(default_factory=dict)
    geometry_types: dict[str, int] = field(default_factory=dict)
    total_area: float = 0.0
    total_length: float = 0.0
    crs: str = "<none>"

    @classmethod
    def from_geometries(cls, geometries: np.ndarray, crs: CRS | None = None) -> GeometrySnapshot:
        """Build a snapshot from an array of geometries.

        Args:
            geometries: Object array of Shapely geometries.
            crs: The CRS the geometries are expressed in.

        Returns:
            A populated snapshot.
        """
        geometries = np.asarray(geometries, dtype=object)
        snapshot = cls(feature_count=len(geometries), crs=crs_label(crs))
        if len(geometries) == 0:
            return snapshot

        snapshot.geometry_types = geometry_type_histogram(geometries)
        snapshot.reasons = classify_invalidity(geometries)
        snapshot.invalid = sum(snapshot.reasons.values())
        snapshot.valid = len(geometries) - snapshot.invalid

        missing = shapely.is_missing(geometries)
        present = geometries[~missing]
        if len(present):
            snapshot.empty = int(shapely.is_empty(present).sum())
            # Area and length are only meaningful on finite coordinates; NaN
            # ordinates would poison the totals.
            finite = present[~_has_nonfinite_coords(present)]
            if len(finite):
                snapshot.total_area = float(np.nansum(shapely.area(finite)))
                snapshot.total_length = float(np.nansum(shapely.length(finite)))
        return snapshot

    def merge(self, other: GeometrySnapshot) -> None:
        """Fold another snapshot of the same stream into this one.

        Args:
            other: Snapshot for a later chunk.
        """
        self.feature_count += other.feature_count
        self.valid += other.valid
        self.invalid += other.invalid
        self.empty += other.empty
        self.total_area += other.total_area
        self.total_length += other.total_length
        for key, value in other.reasons.items():
            self.reasons[key] = self.reasons.get(key, 0) + value
        for key, value in other.geometry_types.items():
            self.geometry_types[key] = self.geometry_types.get(key, 0) + value
        if self.crs == "<none>" and other.crs != "<none>":
            self.crs = other.crs
        elif other.crs not in ("<none>", self.crs):
            self.crs = "<mixed>"

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serializable view of this snapshot."""
        return {
            "feature_count": self.feature_count,
            "valid": self.valid,
            "invalid": self.invalid,
            "empty": self.empty,
            "reasons": dict(sorted(self.reasons.items())),
            "geometry_types": dict(sorted(self.geometry_types.items())),
            "total_area": self.total_area,
            "total_length": self.total_length,
            "crs": self.crs,
        }
