"""Tests for YAML configuration loading and validation."""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml

from geometry_repair.config import RepairConfig, StageSpec, default_config, load_config
from geometry_repair.errors import ConfigError
from geometry_repair.stages import DEFAULT_STAGE_ORDER


def write_config(tmp_path: Path, payload: object) -> Path:
    """Write a config payload to a YAML file."""
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(payload), encoding="utf-8")
    return path


class TestDefaultConfig:
    """The built-in default pipeline."""

    def test_includes_every_stage_in_default_order(self) -> None:
        config = default_config()
        assert [spec.name for spec in config.stages] == list(DEFAULT_STAGE_ORDER)

    def test_all_stages_enabled(self) -> None:
        assert all(spec.enabled for spec in default_config().stages)

    def test_overrides_are_applied(self) -> None:
        config = default_config(chunk_size=17, verify=True)
        assert config.chunk_size == 17
        assert config.verify is True

    def test_builds_every_stage(self) -> None:
        assert len(default_config().enabled_stages()) == len(DEFAULT_STAGE_ORDER)

    def test_round_trips_through_yaml(self) -> None:
        config = default_config()
        restored = RepairConfig(**yaml.safe_load(config.to_yaml()))
        assert [s.name for s in restored.stages] == [s.name for s in config.stages]


class TestLoadConfig:
    """Loading configuration from disk."""

    def test_loads_full_spec(self, tmp_path: Path) -> None:
        path = write_config(
            tmp_path,
            {
                "chunk_size": 500,
                "verify": True,
                "stages": [
                    {"name": "validate", "options": {"on_invalid": "warn"}},
                    {"name": "make_valid", "options": {"method": "linework"}},
                ],
            },
        )
        config = load_config(path)
        assert config.chunk_size == 500
        assert config.verify is True
        assert config.stages[1].options["method"] == "linework"

    def test_accepts_bare_stage_names(self, tmp_path: Path) -> None:
        path = write_config(tmp_path, {"stages": ["drop_empty", "make_valid"]})
        config = load_config(path)
        assert [s.name for s in config.stages] == ["drop_empty", "make_valid"]
        assert all(s.enabled for s in config.stages)

    def test_disabled_stage_is_excluded_from_build(self, tmp_path: Path) -> None:
        path = write_config(
            tmp_path,
            {"stages": [{"name": "make_valid", "enabled": False}, {"name": "drop_empty"}]},
        )
        config = load_config(path)
        assert len(config.stages) == 2
        assert [s.name for s in config.enabled_stages()] == ["drop_empty"]

    def test_empty_file_is_valid(self, tmp_path: Path) -> None:
        path = tmp_path / "empty.yaml"
        path.write_text("", encoding="utf-8")
        assert load_config(path).stages == []

    def test_missing_file_raises(self, tmp_path: Path) -> None:
        with pytest.raises(ConfigError, match="not found"):
            load_config(tmp_path / "nope.yaml")

    def test_non_mapping_raises(self, tmp_path: Path) -> None:
        path = tmp_path / "list.yaml"
        path.write_text("- a\n- b\n", encoding="utf-8")
        with pytest.raises(ConfigError, match="mapping"):
            load_config(path)

    def test_malformed_yaml_raises(self, tmp_path: Path) -> None:
        path = tmp_path / "bad.yaml"
        path.write_text("stages: [unclosed\n", encoding="utf-8")
        with pytest.raises(ConfigError, match="could not parse"):
            load_config(path)

    def test_unknown_stage_raises(self, tmp_path: Path) -> None:
        path = write_config(tmp_path, {"stages": ["teleport"]})
        with pytest.raises(ConfigError, match="unknown stage"):
            load_config(path)

    def test_unknown_stage_option_raises(self, tmp_path: Path) -> None:
        path = write_config(
            tmp_path, {"stages": [{"name": "make_valid", "options": {"bogus": 1}}]}
        )
        with pytest.raises(ConfigError, match="invalid options"):
            load_config(path)

    def test_invalid_option_value_raises(self, tmp_path: Path) -> None:
        path = write_config(
            tmp_path, {"stages": [{"name": "make_valid", "options": {"method": "wishful"}}]}
        )
        with pytest.raises(ConfigError, match="invalid options"):
            load_config(path)

    def test_unknown_top_level_key_raises(self, tmp_path: Path) -> None:
        path = write_config(tmp_path, {"stagez": []})
        with pytest.raises(ConfigError, match="invalid configuration"):
            load_config(path)

    def test_non_positive_chunk_size_raises(self, tmp_path: Path) -> None:
        path = write_config(tmp_path, {"chunk_size": 0})
        with pytest.raises(ConfigError):
            load_config(path)

    def test_cross_field_validation_is_enforced(self, tmp_path: Path) -> None:
        # dedupe tie_break=max needs tie_break_column; the error must surface at
        # load time, not when the first chunk arrives.
        path = write_config(
            tmp_path, {"stages": [{"name": "dedupe", "options": {"tie_break": "max"}}]}
        )
        with pytest.raises(ConfigError, match="tie_break_column"):
            load_config(path)


class TestStageSpec:
    """The individual stage specification."""

    def test_rejects_unknown_name(self) -> None:
        with pytest.raises(Exception):
            StageSpec(name="not_a_stage")

    def test_builds_the_stage_it_names(self) -> None:
        spec = StageSpec(name="make_valid", options={"method": "linework"})
        stage = spec.build()
        assert stage.name == "make_valid"
        assert stage.options.method == "linework"

    def test_rejects_extra_fields(self) -> None:
        with pytest.raises(Exception):
            StageSpec(name="make_valid", surprise=True)
