"""End-to-end worked example: synthesize a broken dataset, then repair it.

Run it from a clone with no network access:

    python examples/repair_example.py

It writes everything into ``examples/output``:

* ``broken_3857.gpkg`` and ``broken_4326.gpkg`` - the deliberately broken inputs
* ``repaired.gpkg`` - the cleaned result
* ``report.html`` and ``report.json`` - the run report in both file formats

The two inputs are read together as a directory, which is what makes the run
exercise mixed-CRS normalization.
"""

from __future__ import annotations

import logging
from pathlib import Path

from rich.console import Console
from rich.rule import Rule

from geometry_repair import RepairPipeline, RepairConfig, StageSpec
from geometry_repair.pipeline import inspect_dataset
from geometry_repair.report import render_html, render_json, render_table

from synthesize import write_broken_dataset

logger = logging.getLogger(__name__)
console = Console()

OUTPUT_DIR = Path(__file__).parent / "output"
# The broken inputs live in their own directory so that reading "the input
# directory" cannot pick up the run's own output or report files.
INPUT_DIR = OUTPUT_DIR / "input"


def build_config() -> RepairConfig:
    """Build the pipeline this example runs.

    The stages are spelled out rather than taking the defaults so the example
    doubles as a readable reference for what each option does.

    Returns:
        A configuration with every stage enabled and tuned for this data.
    """
    return RepairConfig(
        chunk_size=8,
        verify=True,
        stages=[
            StageSpec(name="drop_empty"),
            StageSpec(name="force_2d"),
            StageSpec(name="close_rings"),
            StageSpec(
                name="normalize_crs",
                options={"target": "EPSG:3857", "on_missing_crs": "assume",
                         "assume_crs": "EPSG:4326"},
            ),
            StageSpec(name="validate", options={"on_invalid": "warn", "max_examples": 2}),
            StageSpec(
                name="make_valid",
                options={"method": "structure", "buffer_zero_fallback": True,
                         "on_collapse": "drop"},
            ),
            StageSpec(
                name="snap_slivers",
                options={"grid_size": 0.001, "min_area": 0.01, "min_polsby_popper": 0.02},
            ),
            StageSpec(name="explode_multipart"),
            StageSpec(
                name="dedupe",
                options={
                    "exact": True,
                    "fuzzy": True,
                    "fuzzy_grid_size": 1.0,
                    "min_iou": 0.99,
                    "tie_break_column": "priority",
                    "tie_break": "min",
                },
            ),
        ],
    )


def main() -> None:
    """Synthesize the broken data, repair it, and render the reports."""
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    console.print(Rule("1. Synthesizing a deliberately broken dataset"))
    primary, secondary = write_broken_dataset(INPUT_DIR)
    console.print(f"Wrote [bold]{primary.name}[/bold] (EPSG:3857) "
                  f"and [bold]{secondary.name}[/bold] (EPSG:4326)\n")

    console.print(Rule("2. Inspecting the broken input"))
    before = inspect_dataset(primary)
    render_table(before, console=console)

    console.print(Rule("3. Repairing both files together"))
    output = OUTPUT_DIR / "repaired.gpkg"
    if output.exists():
        output.unlink()

    # Passing the directory reads both files, so the pipeline sees two different
    # source CRS and reports the histogram.
    report = RepairPipeline(build_config()).run(INPUT_DIR, output)
    render_table(report, console=console)

    console.print(Rule("4. Writing report files"))
    html_path = OUTPUT_DIR / "report.html"
    json_path = OUTPUT_DIR / "report.json"
    html_path.write_text(render_html(report), encoding="utf-8")
    json_path.write_text(render_json(report), encoding="utf-8")

    console.print(f"Repaired dataset: [bold]{output}[/bold]")
    console.print(f"HTML report:      [bold]{html_path}[/bold]")
    console.print(f"JSON report:      [bold]{json_path}[/bold]")
    console.print(
        f"\n{report.before.feature_count} features in, {report.after.feature_count} out, "
        f"{report.before.invalid} invalid before, {report.after.invalid} invalid after."
    )


if __name__ == "__main__":
    main()
