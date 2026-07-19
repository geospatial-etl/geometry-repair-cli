"""Reading and writing vector datasets in chunks.

Input is read in bounded row chunks so that peak memory does not scale with file
size. Output is appended chunk by chunk where the driver supports it, and
buffered where it does not; :func:`driver_supports_append` is the single place
that decides which.
"""

from __future__ import annotations

import glob
import logging
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import geopandas as gpd
import pyogrio

from .errors import InputError

logger = logging.getLogger(__name__)

__all__ = [
    "SUFFIX_TO_DRIVER",
    "detect_driver",
    "resolve_inputs",
    "driver_supports_append",
    "count_features",
    "iter_chunks",
    "ChunkWriter",
    "read_dataset",
    "shapefile_truncation_warnings",
]

#: File suffix to OGR driver name. ``.parquet`` is handled by GeoPandas rather
#: than OGR and is flagged with the pseudo-driver ``"Parquet"``.
SUFFIX_TO_DRIVER: dict[str, str] = {
    ".gpkg": "GPKG",
    ".fgb": "FlatGeobuf",
    ".geojson": "GeoJSON",
    ".json": "GeoJSON",
    ".geojsonl": "GeoJSONSeq",
    ".shp": "ESRI Shapefile",
    ".parquet": "Parquet",
    ".geoparquet": "Parquet",
    ".pq": "Parquet",
}

#: Drivers that can have features appended to an existing file. Everything else
#: is buffered in memory and written once at close.
_APPENDABLE = frozenset({"GPKG", "GeoJSONSeq"})

#: Maximum field-name length in the dBase file backing a shapefile.
_SHAPEFILE_FIELD_LIMIT = 10


def detect_driver(path: str | Path) -> str:
    """Determine the driver for a path from its suffix.

    Args:
        path: The dataset path.

    Returns:
        The OGR driver name, or ``"Parquet"`` for GeoParquet.

    Raises:
        InputError: If the suffix is not recognized.
    """
    suffix = Path(path).suffix.lower()
    try:
        return SUFFIX_TO_DRIVER[suffix]
    except KeyError:
        known = ", ".join(sorted(SUFFIX_TO_DRIVER))
        raise InputError(
            f"unsupported file extension {suffix!r} for {path}; supported extensions: {known}"
        ) from None


def driver_supports_append(driver: str) -> bool:
    """Report whether a driver can append to an existing dataset.

    Args:
        driver: The driver name.

    Returns:
        ``True`` if chunks can be appended rather than buffered.
    """
    return driver in _APPENDABLE


def resolve_inputs(path: str | Path) -> list[Path]:
    """Expand an input specification into a sorted list of dataset paths.

    A directory expands to every supported dataset directly inside it, and a
    glob pattern expands to its matches. This is what makes it possible to repair
    a folder of files that disagree about CRS in one run.

    Args:
        path: A file, directory, or glob pattern.

    Returns:
        Sorted dataset paths.

    Raises:
        InputError: If nothing matches.
    """
    text = str(path)
    candidate = Path(text)

    if candidate.is_file():
        return [candidate]

    if candidate.is_dir():
        matches = sorted(
            child
            for child in candidate.iterdir()
            if child.is_file() and child.suffix.lower() in SUFFIX_TO_DRIVER
        )
        if not matches:
            raise InputError(f"no supported datasets found in directory {candidate}")
        return matches

    if any(char in text for char in "*?["):
        matches = sorted(Path(p) for p in glob.glob(text) if Path(p).is_file())
        if not matches:
            raise InputError(f"input pattern matched no files: {text}")
        return matches

    raise InputError(f"input not found: {text}")


def count_features(path: Path, layer: str | None = None) -> int:
    """Count the features in a dataset without loading its geometry.

    Args:
        path: The dataset path.
        layer: Layer name, for multi-layer formats.

    Returns:
        The feature count.
    """
    if detect_driver(path) == "Parquet":
        import pyarrow.parquet as pq

        return pq.ParquetFile(path).metadata.num_rows
    info = pyogrio.read_info(path, layer=layer)
    return int(info["features"])


def read_dataset(path: str | Path, layer: str | None = None) -> gpd.GeoDataFrame:
    """Read a whole dataset into memory.

    Args:
        path: The dataset path.
        layer: Layer name, for multi-layer formats.

    Returns:
        The dataset as a GeoDataFrame.

    Raises:
        InputError: If the dataset cannot be read.
    """
    path = Path(path)
    try:
        if detect_driver(path) == "Parquet":
            return gpd.read_parquet(path)
        return gpd.read_file(path, layer=layer, engine="pyogrio")
    except InputError:
        raise
    except Exception as exc:
        raise InputError(f"could not read {path}: {exc}") from exc


def iter_chunks(
    path: str | Path, chunk_size: int = 100_000, layer: str | None = None
) -> Iterator[gpd.GeoDataFrame]:
    """Yield a dataset (or set of datasets) in bounded row chunks.

    OGR-backed formats are read with ``skip_features``/``max_features`` so that
    only one chunk is materialized at a time. GeoParquet is read whole and then
    sliced, because row-group boundaries do not line up with the requested chunk
    size.

    Args:
        path: A file, directory, or glob pattern.
        chunk_size: Maximum rows per chunk.
        layer: Layer name, for multi-layer formats.

    Yields:
        GeoDataFrames of at most ``chunk_size`` rows. At least one (possibly
        empty) chunk is always yielded per source dataset.

    Raises:
        InputError: If a dataset cannot be read.
    """
    if chunk_size <= 0:
        raise InputError(f"chunk_size must be positive, got {chunk_size}")

    for source in resolve_inputs(path):
        driver = detect_driver(source)
        if driver == "Parquet":
            frame = read_dataset(source)
            if len(frame) == 0:
                yield frame
                continue
            for start in range(0, len(frame), chunk_size):
                yield frame.iloc[start : start + chunk_size].reset_index(drop=True)
            continue

        try:
            total = count_features(source, layer=layer)
        except Exception as exc:
            raise InputError(f"could not read {source}: {exc}") from exc

        if total == 0:
            yield read_dataset(source, layer=layer)
            continue

        for start in range(0, total, chunk_size):
            try:
                chunk = gpd.read_file(
                    source,
                    layer=layer,
                    engine="pyogrio",
                    skip_features=start,
                    max_features=chunk_size,
                )
            except Exception as exc:
                raise InputError(f"could not read {source} at offset {start}: {exc}") from exc
            logger.debug("read %d features from %s at offset %d", len(chunk), source, start)
            yield chunk.reset_index(drop=True)


def shapefile_truncation_warnings(columns: list[str]) -> list[str]:
    """Describe field names a shapefile write would truncate or collide on.

    Args:
        columns: Attribute column names (the geometry column may be included and
            is ignored).

    Returns:
        Human-readable warning strings; empty when nothing would be lost.
    """
    warnings: list[str] = []
    long_names = [c for c in columns if len(str(c)) > _SHAPEFILE_FIELD_LIMIT]
    if not long_names:
        return warnings

    warnings.append(
        f"Shapefile field names are limited to {_SHAPEFILE_FIELD_LIMIT} characters; "
        f"{len(long_names)} field(s) will be truncated: {', '.join(map(str, long_names))}"
    )

    truncated: dict[str, list[str]] = {}
    for name in columns:
        key = str(name)[:_SHAPEFILE_FIELD_LIMIT]
        truncated.setdefault(key, []).append(str(name))
    for key, originals in truncated.items():
        if len(originals) > 1:
            warnings.append(
                f"Shapefile field names {', '.join(originals)} all truncate to {key!r}; "
                "GDAL will rename the collisions and attribute names will not round-trip"
            )
    return warnings


class ChunkWriter:
    """Write a stream of chunks to one output dataset.

    Appendable drivers receive each chunk as it arrives. Everything else is
    accumulated and written once on :meth:`close`, which is why very large
    GeoParquet or shapefile outputs still need memory proportional to their size.

    The writer is a context manager; leaving the block flushes and closes it.
    """

    def __init__(
        self,
        path: str | Path,
        layer: str | None = None,
        driver: str | None = None,
        write_kwargs: dict[str, Any] | None = None,
    ) -> None:
        """Create a writer for one output dataset.

        Args:
            path: Destination path; its suffix selects the driver.
            layer: Layer name, for multi-layer formats.
            driver: Explicit driver override.
            write_kwargs: Extra keyword arguments passed to the write call.
        """
        self.path = Path(path)
        self.layer = layer
        self.driver = driver or detect_driver(self.path)
        self.write_kwargs = dict(write_kwargs or {})
        self.appending = driver_supports_append(self.driver)
        self.features_written = 0
        self.warnings: list[str] = []
        self._buffer: list[gpd.GeoDataFrame] = []
        self._started = False
        self._checked_columns = False

    def __enter__(self) -> ChunkWriter:
        """Enter the context manager."""
        return self

    def __exit__(self, *exc_info: object) -> None:
        """Flush and close on exit."""
        self.close()

    def write(self, gdf: gpd.GeoDataFrame) -> None:
        """Write or buffer one chunk.

        Args:
            gdf: The chunk to write. Empty chunks are ignored.
        """
        if not self._checked_columns:
            self._check_columns(gdf)
        if len(gdf) == 0:
            return

        self.features_written += len(gdf)
        if not self.appending:
            self._buffer.append(gdf)
            return

        if not self._started:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            if self.path.exists():
                self.path.unlink()
            self._write_frame(gdf, append=False)
            self._started = True
        else:
            self._write_frame(gdf, append=True)

    def close(self) -> None:
        """Flush buffered chunks and finalize the output file."""
        if self.appending:
            if not self._started:
                # Nothing was ever written; still create a valid empty dataset.
                logger.debug("no features written to %s", self.path)
            return

        self.path.parent.mkdir(parents=True, exist_ok=True)
        if not self._buffer:
            logger.debug("no features to write to %s", self.path)
            return

        import pandas as pd

        combined = self._buffer[0] if len(self._buffer) == 1 else gpd.GeoDataFrame(
            pd.concat(self._buffer, ignore_index=True), crs=self._buffer[0].crs
        )
        self._buffer.clear()
        self._write_frame(combined, append=False)

    def _write_frame(self, gdf: gpd.GeoDataFrame, append: bool) -> None:
        """Write one frame with the configured driver.

        Args:
            gdf: The frame to write.
            append: Whether to append to an existing dataset.
        """
        if self.driver == "Parquet":
            gdf.to_parquet(self.path, **self.write_kwargs)
            return

        kwargs: dict[str, Any] = dict(self.write_kwargs)
        if self.layer is not None:
            kwargs["layer"] = self.layer
        if append:
            kwargs["append"] = True
        gdf.to_file(self.path, driver=self.driver, engine="pyogrio", **kwargs)

    def _check_columns(self, gdf: gpd.GeoDataFrame) -> None:
        """Record format-specific column warnings once, from the first chunk.

        Args:
            gdf: The first chunk seen.
        """
        self._checked_columns = True
        if self.driver != "ESRI Shapefile":
            return
        attributes = [c for c in gdf.columns if c != gdf.geometry.name]
        for warning in shapefile_truncation_warnings(attributes):
            self.warnings.append(warning)
            logger.warning(warning)
