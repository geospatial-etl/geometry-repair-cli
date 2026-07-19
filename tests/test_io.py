"""Tests for chunked reading, writing, and format handling."""

from __future__ import annotations

from pathlib import Path

import geopandas as gpd
import pytest
from shapely import box

from geometry_repair.errors import InputError
from geometry_repair.io import (
    ChunkWriter,
    count_features,
    detect_driver,
    driver_supports_append,
    iter_chunks,
    read_dataset,
    resolve_inputs,
    shapefile_truncation_warnings,
)

from conftest import make_frame

#: Formats exercised by the round-trip tests.
ROUND_TRIP_FORMATS = [".gpkg", ".fgb", ".geojson", ".parquet", ".shp"]


@pytest.fixture
def frame() -> gpd.GeoDataFrame:
    """A small valid frame with attributes."""
    return make_frame(
        [box(i, i, i + 1, i + 1) for i in range(10)],
        crs="EPSG:3857",
        name=[f"feature-{i}" for i in range(10)],
    )


class TestDetectDriver:
    """Driver selection from file suffixes."""

    @pytest.mark.parametrize(
        ("suffix", "driver"),
        [
            (".gpkg", "GPKG"),
            (".fgb", "FlatGeobuf"),
            (".geojson", "GeoJSON"),
            (".shp", "ESRI Shapefile"),
            (".parquet", "Parquet"),
        ],
    )
    def test_known_suffixes(self, suffix: str, driver: str) -> None:
        assert detect_driver(f"data{suffix}") == driver

    def test_is_case_insensitive(self) -> None:
        assert detect_driver("DATA.GPKG") == "GPKG"

    def test_unknown_suffix_raises(self) -> None:
        with pytest.raises(InputError, match="unsupported file extension"):
            detect_driver("data.xyz")

    def test_gpkg_supports_append(self) -> None:
        assert driver_supports_append("GPKG") is True

    def test_shapefile_does_not_support_append(self) -> None:
        assert driver_supports_append("ESRI Shapefile") is False


class TestResolveInputs:
    """Expanding a path, directory, or glob into datasets."""

    def test_single_file(self, tmp_path: Path, frame: gpd.GeoDataFrame) -> None:
        path = tmp_path / "a.gpkg"
        frame.to_file(path, driver="GPKG", engine="pyogrio")
        assert resolve_inputs(path) == [path]

    def test_directory_expands_to_supported_files(
        self, tmp_path: Path, frame: gpd.GeoDataFrame
    ) -> None:
        frame.to_file(tmp_path / "a.gpkg", driver="GPKG", engine="pyogrio")
        frame.to_file(tmp_path / "b.gpkg", driver="GPKG", engine="pyogrio")
        (tmp_path / "notes.txt").write_text("ignored", encoding="utf-8")
        assert [p.name for p in resolve_inputs(tmp_path)] == ["a.gpkg", "b.gpkg"]

    def test_glob_pattern(self, tmp_path: Path, frame: gpd.GeoDataFrame) -> None:
        frame.to_file(tmp_path / "keep_1.gpkg", driver="GPKG", engine="pyogrio")
        frame.to_file(tmp_path / "keep_2.gpkg", driver="GPKG", engine="pyogrio")
        frame.to_file(tmp_path / "other.gpkg", driver="GPKG", engine="pyogrio")
        matches = resolve_inputs(str(tmp_path / "keep_*.gpkg"))
        assert [p.name for p in matches] == ["keep_1.gpkg", "keep_2.gpkg"]

    def test_missing_path_raises(self, tmp_path: Path) -> None:
        with pytest.raises(InputError, match="not found"):
            resolve_inputs(tmp_path / "nope.gpkg")

    def test_glob_with_no_matches_raises(self, tmp_path: Path) -> None:
        with pytest.raises(InputError, match="matched no files"):
            resolve_inputs(str(tmp_path / "*.gpkg"))

    def test_empty_directory_raises(self, tmp_path: Path) -> None:
        empty = tmp_path / "empty"
        empty.mkdir()
        with pytest.raises(InputError, match="no supported datasets"):
            resolve_inputs(empty)


class TestRoundTrip:
    """Every supported format reads back what it wrote."""

    @pytest.mark.parametrize("suffix", ROUND_TRIP_FORMATS)
    def test_write_then_read(self, tmp_path: Path, frame: gpd.GeoDataFrame, suffix: str) -> None:
        path = tmp_path / f"data{suffix}"
        with ChunkWriter(path) as writer:
            writer.write(frame)
        restored = read_dataset(path)
        assert len(restored) == len(frame)
        assert restored.geometry.area.sum() == pytest.approx(frame.geometry.area.sum())

    @pytest.mark.parametrize("suffix", ROUND_TRIP_FORMATS)
    def test_chunked_write_preserves_all_features(
        self, tmp_path: Path, frame: gpd.GeoDataFrame, suffix: str
    ) -> None:
        path = tmp_path / f"chunked{suffix}"
        with ChunkWriter(path) as writer:
            writer.write(frame.iloc[:4])
            writer.write(frame.iloc[4:7])
            writer.write(frame.iloc[7:])
        assert len(read_dataset(path)) == 10

    @pytest.mark.parametrize("suffix", [".gpkg", ".fgb", ".parquet"])
    def test_crs_survives_round_trip(
        self, tmp_path: Path, frame: gpd.GeoDataFrame, suffix: str
    ) -> None:
        path = tmp_path / f"crs{suffix}"
        with ChunkWriter(path) as writer:
            writer.write(frame)
        assert read_dataset(path).crs.to_authority() == ("EPSG", "3857")


class TestIterChunks:
    """Bounded-memory chunked reading."""

    @pytest.mark.parametrize("suffix", [".gpkg", ".fgb", ".geojson", ".parquet"])
    def test_chunk_boundaries(self, tmp_path: Path, frame: gpd.GeoDataFrame, suffix: str) -> None:
        path = tmp_path / f"data{suffix}"
        with ChunkWriter(path) as writer:
            writer.write(frame)
        chunks = list(iter_chunks(path, chunk_size=3))
        assert [len(c) for c in chunks] == [3, 3, 3, 1]

    def test_all_features_are_yielded_exactly_once(
        self, tmp_path: Path, frame: gpd.GeoDataFrame
    ) -> None:
        path = tmp_path / "data.gpkg"
        with ChunkWriter(path) as writer:
            writer.write(frame)
        names = [name for chunk in iter_chunks(path, chunk_size=4) for name in chunk["name"]]
        assert sorted(names) == sorted(frame["name"])

    def test_chunk_larger_than_dataset(self, tmp_path: Path, frame: gpd.GeoDataFrame) -> None:
        path = tmp_path / "data.gpkg"
        with ChunkWriter(path) as writer:
            writer.write(frame)
        assert [len(c) for c in iter_chunks(path, chunk_size=1000)] == [10]

    def test_reads_multiple_files_from_a_directory(
        self, tmp_path: Path, frame: gpd.GeoDataFrame
    ) -> None:
        directory = tmp_path / "many"
        directory.mkdir()
        frame.to_file(directory / "a.gpkg", driver="GPKG", engine="pyogrio")
        frame.iloc[:3].to_file(directory / "b.gpkg", driver="GPKG", engine="pyogrio")
        assert sum(len(c) for c in iter_chunks(directory, chunk_size=100)) == 13

    def test_preserves_per_file_crs(self, tmp_path: Path) -> None:
        directory = tmp_path / "mixed"
        directory.mkdir()
        make_frame([box(0, 0, 1, 1)], crs="EPSG:3857").to_file(
            directory / "a.gpkg", driver="GPKG", engine="pyogrio"
        )
        make_frame([box(0, 0, 1, 1)], crs="EPSG:4326").to_file(
            directory / "b.gpkg", driver="GPKG", engine="pyogrio"
        )
        codes = {c.crs.to_authority()[1] for c in iter_chunks(directory, chunk_size=100)}
        assert codes == {"3857", "4326"}

    def test_zero_chunk_size_raises(self, tmp_path: Path, frame: gpd.GeoDataFrame) -> None:
        path = tmp_path / "data.gpkg"
        with ChunkWriter(path) as writer:
            writer.write(frame)
        with pytest.raises(InputError, match="chunk_size"):
            list(iter_chunks(path, chunk_size=0))

    def test_unreadable_file_raises(self, tmp_path: Path) -> None:
        path = tmp_path / "broken.gpkg"
        path.write_text("not a geopackage", encoding="utf-8")
        with pytest.raises(InputError, match="could not read"):
            list(iter_chunks(path))

    def test_count_features(self, tmp_path: Path, frame: gpd.GeoDataFrame) -> None:
        path = tmp_path / "data.gpkg"
        with ChunkWriter(path) as writer:
            writer.write(frame)
        assert count_features(path) == 10

    def test_count_features_parquet(self, tmp_path: Path, frame: gpd.GeoDataFrame) -> None:
        path = tmp_path / "data.parquet"
        frame.to_parquet(path)
        assert count_features(path) == 10


class TestShapefileWarnings:
    """Shapefile field-name truncation warnings."""

    def test_no_warning_for_short_names(self) -> None:
        assert shapefile_truncation_warnings(["id", "name"]) == []

    def test_warns_on_long_name(self) -> None:
        warnings = shapefile_truncation_warnings(["a_very_long_attribute_name"])
        assert len(warnings) == 1
        assert "truncated" in warnings[0]

    def test_warns_on_truncation_collision(self) -> None:
        warnings = shapefile_truncation_warnings(
            ["population_2020", "population_2021"]
        )
        assert any("truncate to" in w for w in warnings)

    def test_names_at_the_limit_are_fine(self) -> None:
        assert shapefile_truncation_warnings(["exactlyten"]) == []

    def test_writer_records_warning(self, tmp_path: Path) -> None:
        frame = make_frame([box(0, 0, 1, 1)], crs="EPSG:3857")
        frame["a_very_long_attribute_name"] = ["x"]
        with ChunkWriter(tmp_path / "out.shp") as writer:
            writer.write(frame)
        assert any("truncated" in w for w in writer.warnings)

    def test_writer_does_not_warn_for_gpkg(self, tmp_path: Path) -> None:
        frame = make_frame([box(0, 0, 1, 1)], crs="EPSG:3857")
        frame["a_very_long_attribute_name"] = ["x"]
        with ChunkWriter(tmp_path / "out.gpkg") as writer:
            writer.write(frame)
        assert writer.warnings == []


class TestChunkWriter:
    """Writer behaviour."""

    def test_counts_features_written(self, tmp_path: Path, frame: gpd.GeoDataFrame) -> None:
        with ChunkWriter(tmp_path / "out.gpkg") as writer:
            writer.write(frame.iloc[:4])
            writer.write(frame.iloc[4:])
        assert writer.features_written == 10

    def test_empty_chunks_are_ignored(self, tmp_path: Path, frame: gpd.GeoDataFrame) -> None:
        path = tmp_path / "out.gpkg"
        with ChunkWriter(path) as writer:
            writer.write(frame.iloc[0:0])
            writer.write(frame)
        assert len(read_dataset(path)) == 10

    def test_creates_parent_directories(self, tmp_path: Path, frame: gpd.GeoDataFrame) -> None:
        path = tmp_path / "nested" / "deeper" / "out.gpkg"
        with ChunkWriter(path) as writer:
            writer.write(frame)
        assert path.exists()

    def test_overwrites_existing_file(self, tmp_path: Path, frame: gpd.GeoDataFrame) -> None:
        path = tmp_path / "out.gpkg"
        with ChunkWriter(path) as writer:
            writer.write(frame)
        with ChunkWriter(path) as writer:
            writer.write(frame.iloc[:2])
        assert len(read_dataset(path)) == 2

    def test_unknown_output_format_raises(self, tmp_path: Path) -> None:
        with pytest.raises(InputError, match="unsupported file extension"):
            ChunkWriter(tmp_path / "out.xyz")
