"""Command-line interface.

This is the only module permitted to write to the terminal. Library code logs;
the CLI decides what a human sees.
"""

from __future__ import annotations

import logging
import sys
from pathlib import Path
from typing import Annotated, Any

import typer
from rich.console import Console
from rich.logging import RichHandler
from rich.table import Table

from . import __version__
from .config import RepairConfig, StageSpec, default_config, load_config
from .errors import EXIT_CODES, EXIT_OK, GeometryRepairError
from .pipeline import RepairPipeline, inspect_dataset, verify_dataset
from .report import RepairReport, render_html, render_json, render_table
from .stages import DEFAULT_STAGE_ORDER, STAGE_REGISTRY

logger = logging.getLogger("geometry_repair")

_EXIT_CODE_HELP = "\n".join(f"  {code}  {text}" for code, text in sorted(EXIT_CODES.items()))

app = typer.Typer(
    name="geometry-repair",
    help=(
        "Batch geometry cleaning for vector datasets: validate, repair, "
        "normalize CRS, snap slivers, and deduplicate.\n\n"
        f"Exit codes:\n{_EXIT_CODE_HELP}"
    ),
    no_args_is_help=True,
    add_completion=False,
)

console = Console()
error_console = Console(stderr=True)


def _configure_logging(verbose: bool, quiet: bool) -> None:
    """Set up logging for a CLI invocation.

    Args:
        verbose: Emit debug-level logs.
        quiet: Suppress everything below error level.
    """
    level = logging.DEBUG if verbose else logging.ERROR if quiet else logging.INFO
    logging.basicConfig(
        level=level,
        format="%(message)s",
        datefmt="[%X]",
        handlers=[RichHandler(console=error_console, rich_tracebacks=False, show_path=False)],
        force=True,
    )


def _emit_report(
    report: RepairReport, report_format: str, report_path: Path | None, quiet: bool
) -> None:
    """Render a report in the requested format.

    Args:
        report: The report to render.
        report_format: One of ``table``, ``json``, or ``html``.
        report_path: File to write the rendered report to. When omitted, ``json``
            and ``html`` go to stdout and ``table`` is printed.
        quiet: Suppress the terminal table when writing to a file.
    """
    if report_format == "table":
        if not quiet:
            render_table(report, console=console)
        if report_path is not None:
            report_path.parent.mkdir(parents=True, exist_ok=True)
            report_path.write_text(render_json(report), encoding="utf-8")
            logger.info("wrote JSON report to %s", report_path)
        return

    text = render_json(report) if report_format == "json" else render_html(report)
    if report_path is not None:
        report_path.parent.mkdir(parents=True, exist_ok=True)
        report_path.write_text(text, encoding="utf-8")
        logger.info("wrote %s report to %s", report_format, report_path)
    else:
        # Written directly rather than via rich so the output stays byte-exact
        # and pipeable.
        sys.stdout.write(text if text.endswith("\n") else text + "\n")


def _build_config(
    config_path: Path | None,
    only: str | None,
    skip: str | None,
    chunk_size: int,
    verify: bool,
    overrides: dict[str, dict[str, Any]],
) -> RepairConfig:
    """Assemble a pipeline configuration from a file and CLI flags.

    Args:
        config_path: YAML config file, or ``None`` for the default pipeline.
        only: Comma-separated stage names to run exclusively.
        skip: Comma-separated stage names to disable.
        chunk_size: Rows per chunk.
        verify: Whether to verify the output.
        overrides: Per-stage option overrides from CLI flags.

    Returns:
        The assembled configuration.

    Raises:
        GeometryRepairError: If a named stage is unknown.
    """
    config = load_config(config_path) if config_path else default_config()
    config = config.model_copy(update={"chunk_size": chunk_size, "verify": verify})

    if only:
        wanted = [name.strip() for name in only.split(",") if name.strip()]
        for name in wanted:
            if name not in STAGE_REGISTRY:
                raise GeometryRepairError(
                    f"unknown stage {name!r}; run 'geometry-repair stages' to list them"
                )
        existing = {spec.name: spec for spec in config.stages}
        config.stages = [
            existing.get(name, StageSpec(name=name)).model_copy(update={"enabled": True})
            for name in sorted(wanted, key=_default_position)
        ]

    if skip:
        unwanted = {name.strip() for name in skip.split(",") if name.strip()}
        for spec in config.stages:
            if spec.name in unwanted:
                spec.enabled = False

    for stage_name, options in overrides.items():
        cleaned = {k: v for k, v in options.items() if v is not None}
        if not cleaned:
            continue
        spec = next((s for s in config.stages if s.name == stage_name), None)
        if spec is None:
            spec = StageSpec(name=stage_name)
            config.stages.append(spec)
        spec.options = {**spec.options, **cleaned}
        spec.enabled = True

    config.enabled_stages()
    return config


def _default_position(name: str) -> int:
    """Return a stage's index in the default order, for stable sorting.

    Args:
        name: The stage name.

    Returns:
        The default position, or a large number for unknown stages.
    """
    try:
        return DEFAULT_STAGE_ORDER.index(name)
    except ValueError:
        return len(DEFAULT_STAGE_ORDER)


def _fail(exc: GeometryRepairError) -> None:
    """Print an error and exit with the exception's exit code.

    Args:
        exc: The error to report.

    Raises:
        typer.Exit: Always.
    """
    error_console.print(f"[bold red]error:[/bold red] {exc}")
    raise typer.Exit(code=exc.exit_code)


@app.command()
def run(
    input_path: Annotated[
        str, typer.Argument(metavar="INPUT", help="Input dataset, directory, or glob pattern.")
    ],
    output_path: Annotated[
        Path, typer.Argument(metavar="OUTPUT", help="Output dataset; the suffix selects the format.")
    ],
    config: Annotated[
        Path | None, typer.Option("--config", "-c", help="YAML pipeline configuration.")
    ] = None,
    only: Annotated[
        str | None, typer.Option("--only", help="Comma-separated list of stages to run exclusively.")
    ] = None,
    skip: Annotated[
        str | None, typer.Option("--skip", help="Comma-separated list of stages to disable.")
    ] = None,
    target_crs: Annotated[
        str | None, typer.Option("--target-crs", help="Reproject output to this CRS, e.g. EPSG:3857.")
    ] = None,
    assume_crs: Annotated[
        str | None,
        typer.Option("--assume-crs", help="CRS to assume when the input declares none."),
    ] = None,
    make_valid_method: Annotated[
        str | None,
        typer.Option("--make-valid-method", help="make_valid algorithm: structure or linework."),
    ] = None,
    grid_size: Annotated[
        float | None,
        typer.Option("--grid-size", help="Coordinate precision grid size, in CRS units."),
    ] = None,
    min_area: Annotated[
        float | None, typer.Option("--min-area", help="Drop polygonal parts below this area.")
    ] = None,
    min_polsby_popper: Annotated[
        float | None,
        typer.Option("--min-polsby-popper", help="Drop polygonal parts thinner than this (0-1)."),
    ] = None,
    fuzzy_dedupe: Annotated[
        bool, typer.Option("--fuzzy-dedupe", help="Enable fuzzy deduplication by centroid grid and IoU.")
    ] = False,
    dedupe_tie_break_column: Annotated[
        str | None,
        typer.Option("--dedupe-tie-break-column", help="Attribute deciding which duplicate survives."),
    ] = None,
    dedupe_tie_break: Annotated[
        str | None,
        typer.Option("--dedupe-tie-break", help="Tie-break rule: max, min, first, or last."),
    ] = None,
    chunk_size: Annotated[
        int, typer.Option("--chunk-size", help="Rows processed per chunk.")
    ] = 100_000,
    verify: Annotated[
        bool,
        typer.Option("--verify", help="Re-validate the output; exit 3 if anything is still invalid."),
    ] = False,
    layer: Annotated[str | None, typer.Option("--layer", help="Input layer name.")] = None,
    output_layer: Annotated[
        str | None, typer.Option("--output-layer", help="Output layer name.")
    ] = None,
    report_format: Annotated[
        str, typer.Option("--report", help="Report format: table, json, or html.")
    ] = "table",
    report_path: Annotated[
        Path | None, typer.Option("--report-path", help="Write the report to this file.")
    ] = None,
    verbose: Annotated[bool, typer.Option("--verbose", "-v", help="Enable debug logging.")] = False,
    quiet: Annotated[bool, typer.Option("--quiet", "-q", help="Suppress non-error output.")] = False,
) -> None:
    """Repair a dataset and write the cleaned result.

    The pipeline runs every stage in the documented default order unless a config
    file, ``--only``, or ``--skip`` says otherwise.
    """
    _configure_logging(verbose, quiet)
    if report_format not in ("table", "json", "html"):
        _fail(GeometryRepairError(f"unknown report format {report_format!r}; use table, json, or html"))

    overrides: dict[str, dict[str, Any]] = {
        "normalize_crs": {
            "target": target_crs,
            "assume_crs": assume_crs,
            "on_missing_crs": "assume" if assume_crs else None,
        },
        "make_valid": {"method": make_valid_method},
        "snap_slivers": {
            "grid_size": grid_size,
            "min_area": min_area,
            "min_polsby_popper": min_polsby_popper,
        },
        "dedupe": {
            "fuzzy": True if fuzzy_dedupe else None,
            "tie_break_column": dedupe_tie_break_column,
            "tie_break": dedupe_tie_break,
        },
    }

    try:
        pipeline_config = _build_config(config, only, skip, chunk_size, verify, overrides)
        pipeline = RepairPipeline(pipeline_config)
        report = pipeline.run(input_path, output_path, layer=layer, output_layer=output_layer)
    except GeometryRepairError as exc:
        # A verification failure still has a report worth showing, but the
        # pipeline raised before returning it, so only the message is available.
        _fail(exc)
        return

    _emit_report(report, report_format, report_path, quiet)
    raise typer.Exit(code=EXIT_OK)


@app.command()
def inspect(
    input_path: Annotated[
        str, typer.Argument(metavar="INPUT", help="Input dataset, directory, or glob pattern.")
    ],
    chunk_size: Annotated[int, typer.Option("--chunk-size", help="Rows read per chunk.")] = 100_000,
    layer: Annotated[str | None, typer.Option("--layer", help="Layer name.")] = None,
    report_format: Annotated[
        str, typer.Option("--report", help="Report format: table, json, or html.")
    ] = "table",
    report_path: Annotated[
        Path | None, typer.Option("--report-path", help="Write the report to this file.")
    ] = None,
    verbose: Annotated[bool, typer.Option("--verbose", "-v", help="Enable debug logging.")] = False,
    quiet: Annotated[bool, typer.Option("--quiet", "-q", help="Suppress non-error output.")] = False,
) -> None:
    """Report on a dataset's validity without writing anything.

    Always exits 0 if the dataset could be read, however broken it is. Use
    ``verify`` when you want a non-zero exit on invalid geometry.
    """
    _configure_logging(verbose, quiet)
    try:
        report = inspect_dataset(input_path, chunk_size=chunk_size, layer=layer)
    except GeometryRepairError as exc:
        _fail(exc)
        return

    _emit_report(report, report_format, report_path, quiet)
    raise typer.Exit(code=EXIT_OK)


@app.command()
def verify(
    input_path: Annotated[
        str, typer.Argument(metavar="INPUT", help="Input dataset, directory, or glob pattern.")
    ],
    chunk_size: Annotated[int, typer.Option("--chunk-size", help="Rows read per chunk.")] = 100_000,
    layer: Annotated[str | None, typer.Option("--layer", help="Layer name.")] = None,
    report_format: Annotated[
        str, typer.Option("--report", help="Report format: table, json, or html.")
    ] = "table",
    report_path: Annotated[
        Path | None, typer.Option("--report-path", help="Write the report to this file.")
    ] = None,
    verbose: Annotated[bool, typer.Option("--verbose", "-v", help="Enable debug logging.")] = False,
    quiet: Annotated[bool, typer.Option("--quiet", "-q", help="Suppress non-error output.")] = False,
) -> None:
    """Fail with exit code 3 if a dataset contains any invalid geometry.

    This is the CI gate: run it on a dataset you expect to be clean and let the
    exit code break the build.
    """
    _configure_logging(verbose, quiet)
    try:
        report = verify_dataset(input_path, chunk_size=chunk_size, layer=layer)
    except GeometryRepairError as exc:
        _fail(exc)
        return

    _emit_report(report, report_format, report_path, quiet)
    if not report.verified:
        error_console.print(
            f"[bold red]error:[/bold red] {report.before.invalid} invalid geometr"
            f"{'y' if report.before.invalid == 1 else 'ies'} found in {input_path}"
        )
        raise typer.Exit(code=3)
    raise typer.Exit(code=EXIT_OK)


@app.command()
def stages(
    stage_name: Annotated[
        str | None, typer.Argument(metavar="[STAGE]", help="Show options for one stage only.")
    ] = None,
    as_yaml: Annotated[
        bool, typer.Option("--yaml", help="Print the default pipeline as a config file.")
    ] = False,
) -> None:
    """List the available repair stages and their options."""
    if as_yaml:
        sys.stdout.write(default_config().to_yaml())
        raise typer.Exit(code=EXIT_OK)

    names = [stage_name] if stage_name else list(DEFAULT_STAGE_ORDER)
    for name in names:
        if name not in STAGE_REGISTRY:
            error_console.print(
                f"[bold red]error:[/bold red] unknown stage {name!r}; "
                f"available: {', '.join(sorted(STAGE_REGISTRY))}"
            )
            raise typer.Exit(code=2)

    if not stage_name:
        console.print(
            "[bold]Stages run in this order by default.[/bold] "
            "Use --only/--skip or a config file to change it.\n"
        )

    for name in names:
        stage_class = STAGE_REGISTRY[name]
        table = Table(
            title=f"{name} - {stage_class.summary}", title_justify="left", expand=False
        )
        table.add_column("Option", style="bold")
        table.add_column("Type")
        table.add_column("Default")
        table.add_column("Description")
        fields = stage_class.Options.model_fields
        if not fields:
            table.add_row("-", "-", "-", "This stage takes no options.")
        for field_name, field_info in fields.items():
            annotation = field_info.annotation
            type_name = getattr(annotation, "__name__", str(annotation).replace("typing.", ""))
            table.add_row(
                field_name,
                type_name,
                repr(field_info.default),
                field_info.description or "",
            )
        console.print(table)
    raise typer.Exit(code=EXIT_OK)


@app.command()
def version() -> None:
    """Print the installed version."""
    console.print(__version__)
    raise typer.Exit(code=EXIT_OK)


def main() -> None:
    """Console-script entry point.

    Translates library exceptions into the documented exit codes so that no
    traceback escapes to the user.
    """
    try:
        app()
    except GeometryRepairError as exc:
        error_console.print(f"[bold red]error:[/bold red] {exc}")
        sys.exit(exc.exit_code)


if __name__ == "__main__":
    main()
