"""Exception types and process exit codes for the tool.

Exit codes are part of the public contract so the CLI can be used as a CI gate;
they are documented in the README and mirrored by :data:`EXIT_CODES`.
"""

from __future__ import annotations

__all__ = [
    "EXIT_OK",
    "EXIT_ERROR",
    "EXIT_USAGE",
    "EXIT_INVALID_GEOMETRY",
    "EXIT_CONFIG",
    "EXIT_CODES",
    "GeometryRepairError",
    "ConfigError",
    "InputError",
    "ValidationFailed",
]

#: Everything succeeded.
EXIT_OK = 0
#: An unexpected runtime error occurred.
EXIT_ERROR = 1
#: The command line itself was wrong (raised by Typer).
EXIT_USAGE = 2
#: Invalid geometries remain after repair, or were found by ``verify``.
EXIT_INVALID_GEOMETRY = 3
#: The configuration file or input dataset could not be used.
EXIT_CONFIG = 4

#: Mapping of exit code to a short description, used by ``--help`` text and docs.
EXIT_CODES: dict[int, str] = {
    EXIT_OK: "success",
    EXIT_ERROR: "unexpected runtime error",
    EXIT_USAGE: "command-line usage error",
    EXIT_INVALID_GEOMETRY: "invalid geometries remain after repair",
    EXIT_CONFIG: "configuration or input error",
}


class GeometryRepairError(Exception):
    """Base class for every error raised by this package."""

    exit_code: int = EXIT_ERROR


class ConfigError(GeometryRepairError):
    """Raised when a configuration file or stage option is not usable."""

    exit_code = EXIT_CONFIG


class InputError(GeometryRepairError):
    """Raised when an input dataset is missing, unreadable, or unsuitable."""

    exit_code = EXIT_CONFIG


class ValidationFailed(GeometryRepairError):
    """Raised when geometries fail validation under a ``fail`` policy."""

    exit_code = EXIT_INVALID_GEOMETRY
