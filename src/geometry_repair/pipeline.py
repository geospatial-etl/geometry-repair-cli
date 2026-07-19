"""The repair pipeline: runs stages over chunks and builds the report."""

from __future__ import annotations

import logging
import time
from collections.abc import Iterator
from pathlib import Path

import geopandas as gpd
import numpy as np

from .config import RepairConfig, default_config
from .errors import ValidationFailed
from .geometry import GeometrySnapshot, classify_invalidity
from .io import ChunkWriter, iter_chunks
from .report import RepairReport
from .stages.base import BaseStage, StageContext

logger = logging.getLogger(__name__)

__all__ = ["RepairPipeline", "repair_dataset", "inspect_dataset", "verify_dataset"]


class RepairPipeline:
    """Runs an ordered list of stages over a stream of chunks.

    The pipeline, not the stages, is responsible for the before/after figures in
    the report: it snapshots every chunk on the way in and on the way out. That
    keeps the report accurate even for a pipeline that has no ``validate`` stage
    configured, and means a stage cannot misreport what happened to the data.
    """

    def __init__(self, config: RepairConfig | None = None) -> None:
        """Create a pipeline.

        Args:
            config: The configuration to run. Defaults to the full default
                pipeline.
        """
        self.config = config or default_config()
        self.stages: list[BaseStage] = self.config.enabled_stages()
        self.context = StageContext()

    def process_chunk(
        self, gdf: gpd.GeoDataFrame, report: RepairReport
    ) -> gpd.GeoDataFrame:
        """Run every stage over one chunk, recording timings and results.

        Args:
            gdf: The chunk to process.
            report: The report to record stage results into.

        Returns:
            The processed chunk.
        """
        current = gdf
        for stage in self.stages:
            started = time.perf_counter()
            current, result = stage.apply(current, self.context)
            result.seconds = time.perf_counter() - started
            report.record_stage(result)
        return current

    def finalize(self, report: RepairReport) -> Iterator[gpd.GeoDataFrame]:
        """Drain any stage that buffered features, in pipeline order.

        A stage that flushes at the end must still pass through every stage that
        follows it, so its output is fed back into the remainder of the pipeline.

        Args:
            report: The report to record results into.

        Yields:
            Trailing chunks ready to be written.
        """
        for position, stage in enumerate(self.stages):
            started = time.perf_counter()
            flushed, result = stage.finalize(self.context)
            elapsed = time.perf_counter() - started
            if result is not None:
                result.seconds = elapsed
                report.record_stage(result)
            if flushed is None or len(flushed) == 0:
                continue

            current = flushed
            for downstream in self.stages[position + 1 :]:
                started = time.perf_counter()
                current, downstream_result = downstream.apply(current, self.context)
                downstream_result.seconds = time.perf_counter() - started
                report.record_stage(downstream_result)
            if len(current):
                yield current

    def run(
        self,
        input_path: str | Path,
        output_path: str | Path | None = None,
        layer: str | None = None,
        output_layer: str | None = None,
    ) -> RepairReport:
        """Repair a dataset end to end.

        Args:
            input_path: Dataset, directory, or glob to read.
            output_path: Where to write the repaired dataset. When ``None`` the
                run is analysis-only and nothing is written.
            layer: Input layer name, for multi-layer formats.
            output_layer: Output layer name, for multi-layer formats.

        Returns:
            The completed report.

        Raises:
            ValidationFailed: If ``verify`` is enabled and the output still
                contains invalid geometries.
        """
        report = RepairReport(
            input_path=str(input_path),
            output_path=str(output_path) if output_path else None,
        )
        started = time.perf_counter()

        writer = ChunkWriter(output_path, layer=output_layer) if output_path else None
        try:
            for index, chunk in enumerate(
                iter_chunks(input_path, chunk_size=self.config.chunk_size, layer=layer)
            ):
                self.context.chunk_index = index
                report.chunk_count += 1
                report.before.merge(
                    GeometrySnapshot.from_geometries(
                        np.asarray(chunk.geometry.values, dtype=object), chunk.crs
                    )
                )
                processed = self.process_chunk(chunk, report)
                self._record_output(processed, report, writer)

            for trailing in self.finalize(report):
                self._record_output(trailing, report, writer)
        finally:
            if writer is not None:
                writer.close()

        if writer is not None:
            for warning in writer.warnings:
                self.context.warn(warning)

        report.total_seconds = time.perf_counter() - started
        report.source_crs_counts = dict(self.context.source_crs_counts)
        report.warnings = list(self.context.warnings)

        if self.config.verify:
            self._verify(report, output_path, output_layer)

        return report

    @staticmethod
    def _record_output(
        gdf: gpd.GeoDataFrame, report: RepairReport, writer: ChunkWriter | None
    ) -> None:
        """Snapshot an outgoing chunk and hand it to the writer.

        Args:
            gdf: The chunk leaving the pipeline.
            report: The report to update.
            writer: The writer, or ``None`` for analysis-only runs.
        """
        report.after.merge(
            GeometrySnapshot.from_geometries(
                np.asarray(gdf.geometry.values, dtype=object), gdf.crs
            )
        )
        if writer is not None:
            writer.write(gdf)

    def _verify(
        self, report: RepairReport, output_path: str | Path | None, output_layer: str | None
    ) -> None:
        """Re-read the written output and confirm every geometry is valid.

        Verification deliberately re-reads from disk rather than trusting the
        in-memory ``after`` snapshot, so that anything the output format itself
        does to the geometry is caught too.

        Args:
            report: The report to annotate.
            output_path: The written dataset, or ``None``.
            output_layer: The written layer name.

        Raises:
            ValidationFailed: If any geometry in the output is invalid.
        """
        if output_path is None:
            report.verified = report.after.invalid == 0
        else:
            reasons: dict[str, int] = {}
            for chunk in iter_chunks(
                output_path, chunk_size=self.config.chunk_size, layer=output_layer
            ):
                chunk_reasons = classify_invalidity(
                    np.asarray(chunk.geometry.values, dtype=object)
                )
                for key, value in chunk_reasons.items():
                    reasons[key] = reasons.get(key, 0) + value
            total = sum(reasons.values())
            report.verified = total == 0
            if total:
                report.after.reasons = reasons
                report.after.invalid = total

        if not report.verified:
            detail = ", ".join(f"{k}={v}" for k, v in sorted(report.after.reasons.items()))
            raise ValidationFailed(
                f"verification failed: {report.after.invalid} invalid geometr"
                f"{'y' if report.after.invalid == 1 else 'ies'} remain ({detail})"
            )


def repair_dataset(
    input_path: str | Path,
    output_path: str | Path,
    config: RepairConfig | None = None,
    layer: str | None = None,
    output_layer: str | None = None,
) -> RepairReport:
    """Repair a dataset and write the result.

    Args:
        input_path: Dataset, directory, or glob to read.
        output_path: Where to write the repaired dataset.
        config: Pipeline configuration; the default pipeline is used when
            omitted.
        layer: Input layer name.
        output_layer: Output layer name.

    Returns:
        The completed report.
    """
    pipeline = RepairPipeline(config)
    return pipeline.run(input_path, output_path, layer=layer, output_layer=output_layer)


def inspect_dataset(
    input_path: str | Path, chunk_size: int = 100_000, layer: str | None = None
) -> RepairReport:
    """Summarize a dataset's validity without changing or writing anything.

    Args:
        input_path: Dataset, directory, or glob to read.
        chunk_size: Rows to read at a time.
        layer: Layer name, for multi-layer formats.

    Returns:
        A report whose ``before`` and ``after`` snapshots are both the input.
    """
    report = RepairReport(input_path=str(input_path))
    started = time.perf_counter()
    crs_counts: dict[str, int] = {}

    for chunk in iter_chunks(input_path, chunk_size=chunk_size, layer=layer):
        report.chunk_count += 1
        snapshot = GeometrySnapshot.from_geometries(
            np.asarray(chunk.geometry.values, dtype=object), chunk.crs
        )
        report.before.merge(snapshot)
        crs_counts[snapshot.crs] = crs_counts.get(snapshot.crs, 0) + snapshot.feature_count

    # An inspection has no "after"; mirroring the input keeps every renderer
    # working without a special case.
    report.after = report.before
    report.source_crs_counts = crs_counts
    report.total_seconds = time.perf_counter() - started
    return report


def verify_dataset(
    input_path: str | Path, chunk_size: int = 100_000, layer: str | None = None
) -> RepairReport:
    """Check a dataset for invalid geometry, as a CI gate would.

    Args:
        input_path: Dataset, directory, or glob to read.
        chunk_size: Rows to read at a time.
        layer: Layer name, for multi-layer formats.

    Returns:
        A report with ``verified`` set.
    """
    report = inspect_dataset(input_path, chunk_size=chunk_size, layer=layer)
    report.verified = report.before.invalid == 0
    return report
