"""Configuration model for repair pipelines.

A pipeline is described by an ordered list of stage specifications. The same
model backs both YAML config files and the CLI's convenience flags, so the two
paths cannot drift apart.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, ConfigDict, Field, field_validator

from .errors import ConfigError
from .stages import DEFAULT_STAGE_ORDER, BaseStage, build_stage, get_stage_class

logger = logging.getLogger(__name__)

__all__ = ["StageSpec", "RepairConfig", "load_config", "default_config"]


class StageSpec(BaseModel):
    """One entry in a pipeline's ``stages:`` list.

    Attributes:
        name: The registered stage name.
        enabled: Whether the stage runs. Disabled stages are kept in the config
            so that a pipeline can be documented in full and toggled in place.
        options: Raw stage options, validated when the stage is built.
    """

    model_config = ConfigDict(extra="forbid")

    name: str
    enabled: bool = True
    options: dict[str, Any] = Field(default_factory=dict)

    @field_validator("name")
    @classmethod
    def _known_stage(cls, value: str) -> str:
        """Reject stage names that are not in the registry."""
        get_stage_class(value)
        return value

    def build(self) -> BaseStage:
        """Instantiate the stage this spec describes.

        Returns:
            A configured stage instance.
        """
        return build_stage(self.name, self.options)


class RepairConfig(BaseModel):
    """A complete pipeline configuration.

    Attributes:
        stages: Ordered stage specifications.
        chunk_size: Number of rows read and processed at a time. Bounds peak
            memory on large inputs.
        verify: Re-validate the output after writing and fail if anything is
            still invalid.
    """

    model_config = ConfigDict(extra="forbid")

    stages: list[StageSpec] = Field(default_factory=list)
    chunk_size: int = Field(default=100_000, gt=0, description="Rows processed per chunk.")
    verify: bool = Field(default=False, description="Re-validate output and fail on invalidity.")

    @field_validator("stages", mode="before")
    @classmethod
    def _accept_bare_names(cls, value: Any) -> Any:
        """Allow ``stages: [make_valid, dedupe]`` as shorthand for full specs."""
        if isinstance(value, list):
            return [{"name": item} if isinstance(item, str) else item for item in value]
        return value

    def enabled_stages(self) -> list[BaseStage]:
        """Build every enabled stage, in configured order.

        Returns:
            The stage instances the pipeline should run.
        """
        return [spec.build() for spec in self.stages if spec.enabled]

    def to_yaml(self) -> str:
        """Render this configuration as a YAML document.

        Returns:
            YAML text equivalent to this configuration.
        """
        payload = self.model_dump(mode="json")
        return yaml.safe_dump(payload, sort_keys=False, default_flow_style=False)


def default_config(**overrides: Any) -> RepairConfig:
    """Build the default pipeline: every stage, in the documented default order.

    Args:
        **overrides: Field values to override on the resulting config.

    Returns:
        A ready-to-run configuration.
    """
    stages = [StageSpec(name=name) for name in DEFAULT_STAGE_ORDER]
    return RepairConfig(stages=stages, **overrides)


def load_config(path: str | Path) -> RepairConfig:
    """Load and validate a YAML pipeline configuration.

    Args:
        path: Path to the YAML file.

    Returns:
        The validated configuration.

    Raises:
        ConfigError: If the file is missing, is not a YAML mapping, or fails
            validation.
    """
    path = Path(path)
    if not path.is_file():
        raise ConfigError(f"config file not found: {path}")
    try:
        raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    except yaml.YAMLError as exc:
        raise ConfigError(f"could not parse {path}: {exc}") from exc

    if raw is None:
        raw = {}
    if not isinstance(raw, dict):
        raise ConfigError(f"{path} must contain a YAML mapping at the top level")

    try:
        config = RepairConfig(**raw)
    except Exception as exc:
        raise ConfigError(f"invalid configuration in {path}: {exc}") from exc

    # Building every stage now surfaces bad option values as configuration
    # errors before any data is read.
    config.enabled_stages()
    logger.debug("loaded config from %s with %d stages", path, len(config.stages))
    return config
