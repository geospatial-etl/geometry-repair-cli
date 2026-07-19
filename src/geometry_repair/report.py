"""The repair report and its three renderers.

A :class:`RepairReport` is the sole record of what a run did. It is rendered as a
rich terminal table for humans, as JSON for machines, and as a self-contained
HTML file for sharing.
"""

from __future__ import annotations

import html
import json
import logging
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any

from .geometry import GeometrySnapshot
from .stages.base import StageResult

logger = logging.getLogger(__name__)

__all__ = ["RepairReport", "render_table", "render_json", "render_html"]

_SCHEMA_VERSION = "1.0"


@dataclass
class RepairReport:
    """Everything a run recorded, ready to render.

    Attributes:
        input_path: The dataset that was read.
        output_path: The dataset that was written, if any.
        before: Snapshot of the input geometries.
        after: Snapshot of the output geometries.
        stages: Per-stage results, in execution order.
        source_crs_counts: Feature counts by source CRS, which reveals mixed
            input.
        warnings: Non-fatal problems encountered during the run.
        total_seconds: Wall time for the whole run.
        chunk_count: How many chunks the input was processed in.
        verified: Whether ``--verify`` ran, and if so whether it passed.
        started_at: UTC timestamp the run began.
    """

    input_path: str = ""
    output_path: str | None = None
    before: GeometrySnapshot = field(default_factory=GeometrySnapshot)
    after: GeometrySnapshot = field(default_factory=GeometrySnapshot)
    stages: list[StageResult] = field(default_factory=list)
    source_crs_counts: dict[str, int] = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)
    total_seconds: float = 0.0
    chunk_count: int = 0
    verified: bool | None = None
    started_at: str = field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat(timespec="seconds")
    )

    @property
    def feature_delta(self) -> int:
        """Net change in feature count from input to output."""
        return self.after.feature_count - self.before.feature_count

    @property
    def area_delta(self) -> float:
        """Change in total area, in the units of the output CRS."""
        return self.after.total_area - self.before.total_area

    @property
    def length_delta(self) -> float:
        """Change in total length, in the units of the output CRS."""
        return self.after.total_length - self.before.total_length

    @property
    def area_delta_pct(self) -> float:
        """Change in total area as a percentage of the input area."""
        if not self.before.total_area:
            return 0.0
        return 100.0 * self.area_delta / self.before.total_area

    @property
    def ok(self) -> bool:
        """Whether the output is fully valid and verification did not fail."""
        return self.after.invalid == 0 and self.verified is not False

    def stage(self, name: str) -> StageResult | None:
        """Look up a stage result by name.

        Args:
            name: The stage name.

        Returns:
            The result, or ``None`` if the stage did not run.
        """
        for result in self.stages:
            if result.name == name:
                return result
        return None

    def record_stage(self, result: StageResult) -> None:
        """Merge a stage result into the report, preserving execution order.

        Args:
            result: The result to record.
        """
        existing = self.stage(result.name)
        if existing is None:
            self.stages.append(result)
        else:
            existing.merge(result)

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serializable view of the whole report."""
        return {
            "schema_version": _SCHEMA_VERSION,
            "started_at": self.started_at,
            "input": self.input_path,
            "output": self.output_path,
            "chunk_count": self.chunk_count,
            "total_seconds": round(self.total_seconds, 6),
            "verified": self.verified,
            "ok": self.ok,
            "before": self.before.to_dict(),
            "after": self.after.to_dict(),
            "deltas": {
                "features": self.feature_delta,
                "area": self.area_delta,
                "area_pct": self.area_delta_pct,
                "length": self.length_delta,
            },
            "source_crs_counts": dict(sorted(self.source_crs_counts.items())),
            "stages": [result.to_dict() for result in self.stages],
            "warnings": list(self.warnings),
        }


def render_json(report: RepairReport, indent: int = 2) -> str:
    """Render a report as a JSON document.

    Args:
        report: The report to render.
        indent: Indentation width.

    Returns:
        JSON text.
    """
    return json.dumps(report.to_dict(), indent=indent, sort_keys=False, default=str)


def _format_number(value: float) -> str:
    """Format a float compactly for display.

    Args:
        value: The number to format.

    Returns:
        A short human-readable string.
    """
    if value == 0:
        return "0"
    magnitude = abs(value)
    if magnitude >= 1e6 or magnitude < 1e-4:
        return f"{value:.4e}"
    return f"{value:,.4f}".rstrip("0").rstrip(".")


def _histogram_text(histogram: dict[str, int]) -> str:
    """Render a small histogram as ``key=value`` pairs.

    Args:
        histogram: The counts to render.

    Returns:
        A single-line summary, or ``"-"`` when empty.
    """
    if not histogram:
        return "-"
    return ", ".join(f"{key}={value}" for key, value in sorted(histogram.items()))


def render_table(report: RepairReport, console: Any | None = None) -> None:
    """Print a report to the terminal as rich tables.

    Args:
        report: The report to render.
        console: A ``rich.console.Console`` to print to. A new one targeting
            stdout is created when omitted.
    """
    from rich.console import Console
    from rich.panel import Panel
    from rich.table import Table

    console = console or Console()

    summary = Table(title="Geometry repair summary", title_justify="left", expand=False)
    summary.add_column("Metric", style="bold")
    summary.add_column("Before", justify="right")
    summary.add_column("After", justify="right")
    summary.add_column("Delta", justify="right")

    summary.add_row(
        "Features",
        f"{report.before.feature_count:,}",
        f"{report.after.feature_count:,}",
        f"{report.feature_delta:+,}",
    )
    summary.add_row(
        "Valid",
        f"{report.before.valid:,}",
        f"{report.after.valid:,}",
        f"{report.after.valid - report.before.valid:+,}",
    )
    invalid_style = "green" if report.after.invalid == 0 else "bold red"
    summary.add_row(
        "Invalid",
        f"{report.before.invalid:,}",
        f"[{invalid_style}]{report.after.invalid:,}[/{invalid_style}]",
        f"{report.after.invalid - report.before.invalid:+,}",
    )
    summary.add_row(
        "Empty", f"{report.before.empty:,}", f"{report.after.empty:,}", ""
    )
    summary.add_row("CRS", report.before.crs, report.after.crs, "")
    summary.add_row(
        "Total area",
        _format_number(report.before.total_area),
        _format_number(report.after.total_area),
        f"{_format_number(report.area_delta)} ({report.area_delta_pct:+.4f}%)",
    )
    summary.add_row(
        "Total length",
        _format_number(report.before.total_length),
        _format_number(report.after.total_length),
        _format_number(report.length_delta),
    )
    console.print(summary)

    reasons = Table(title="Invalidity by reason", title_justify="left", expand=False)
    reasons.add_column("Reason", style="bold")
    reasons.add_column("Before", justify="right")
    reasons.add_column("After", justify="right")
    all_reasons = sorted(set(report.before.reasons) | set(report.after.reasons))
    if all_reasons:
        for reason in all_reasons:
            after = report.after.reasons.get(reason, 0)
            reasons.add_row(
                reason,
                f"{report.before.reasons.get(reason, 0):,}",
                f"[green]0[/green]" if after == 0 else f"[bold red]{after:,}[/bold red]",
            )
    else:
        reasons.add_row("none", "0", "0")
    console.print(reasons)

    types = Table(title="Geometry types", title_justify="left", expand=False)
    types.add_column("Type", style="bold")
    types.add_column("Before", justify="right")
    types.add_column("After", justify="right")
    for name in sorted(set(report.before.geometry_types) | set(report.after.geometry_types)):
        types.add_row(
            name,
            f"{report.before.geometry_types.get(name, 0):,}",
            f"{report.after.geometry_types.get(name, 0):,}",
        )
    console.print(types)

    # An inspection runs no stages, so the table would be an empty frame.
    if report.stages:
        console.print(_stage_table(report))

    if len(report.source_crs_counts) > 1:
        crs_table = Table(title="Source CRS histogram", title_justify="left", expand=False)
        crs_table.add_column("CRS", style="bold")
        crs_table.add_column("Features", justify="right")
        for name, count in sorted(report.source_crs_counts.items()):
            crs_table.add_row(name, f"{count:,}")
        console.print(crs_table)

    if report.warnings:
        from rich.markup import escape

        console.print(
            Panel(
                "\n".join(f"- {escape(w)}" for w in report.warnings),
                title="Warnings",
                style="yellow",
            )
        )

    if report.verified is True:
        console.print("[green]Verification passed: no invalid geometries remain.[/green]")
    elif report.verified is False:
        console.print("[bold red]Verification failed: invalid geometries remain.[/bold red]")


def _stage_table(report: RepairReport) -> Any:
    """Build the per-stage rich table.

    Args:
        report: The report to render.

    Returns:
        A ``rich.table.Table`` of stage results.
    """
    from rich.markup import escape
    from rich.table import Table

    stages = Table(title="Stages", title_justify="left", expand=False)
    stages.add_column("Stage", style="bold")
    stages.add_column("In", justify="right")
    stages.add_column("Out", justify="right")
    stages.add_column("Changed", justify="right")
    stages.add_column("Dropped", justify="right")
    stages.add_column("Added", justify="right")
    stages.add_column("Seconds", justify="right")
    stages.add_column("Details")
    for result in report.stages:
        stages.add_row(
            result.name,
            f"{result.features_in:,}",
            f"{result.features_out:,}",
            f"{result.changed:,}",
            f"{result.dropped:,}",
            f"{result.added:,}",
            f"{result.seconds:.3f}",
            # Detail text contains square brackets, which rich would otherwise
            # parse as style markup and silently swallow.
            escape(_details_text(result.details)),
        )
    return stages


def _details_text(details: dict[str, Any]) -> str:
    """Flatten a stage's details into a compact single-line summary.

    Args:
        details: The stage detail dictionary.

    Returns:
        A short string, empty when there is nothing worth showing.
    """
    parts: list[str] = []
    for key, value in details.items():
        if key == "examples":
            continue
        if isinstance(value, dict):
            if value:
                parts.append(f"{key}[{_histogram_text(value)}]")
        elif isinstance(value, bool):
            if value:
                parts.append(key)
        elif isinstance(value, (int, float)):
            if value:
                parts.append(f"{key}={value:g}" if isinstance(value, float) else f"{key}={value}")
        elif value:
            parts.append(f"{key}={value}")
    return ", ".join(parts)


_HTML_STYLE = """
:root { color-scheme: light dark; --fg:#16181d; --bg:#ffffff; --muted:#5b6270;
  --line:#e3e6ec; --accent:#1f6feb; --good:#137a4b; --bad:#b3261e; --chip:#f4f6fa; }
@media (prefers-color-scheme: dark) {
  :root { --fg:#e6e8ee; --bg:#12141a; --muted:#9aa2b1; --line:#272b35;
    --accent:#6aa6ff; --good:#4ade80; --bad:#ff6b6b; --chip:#1b1e26; } }
* { box-sizing: border-box; }
body { margin:0; padding:2rem 1.25rem; background:var(--bg); color:var(--fg);
  font:15px/1.55 -apple-system,BlinkMacSystemFont,"Segoe UI",Roboto,Helvetica,Arial,sans-serif; }
main { max-width: 62rem; margin: 0 auto; }
h1 { font-size:1.5rem; margin:0 0 .25rem; letter-spacing:-.01em; }
h2 { font-size:1.05rem; margin:2rem 0 .6rem; letter-spacing:-.01em; }
.sub { color:var(--muted); margin:0 0 1.5rem; font-size:.9rem; }
.status { display:inline-block; padding:.2rem .6rem; border-radius:999px;
  font-size:.8rem; font-weight:600; }
.status.ok { background:rgba(19,122,75,.12); color:var(--good); }
.status.bad { background:rgba(179,38,30,.12); color:var(--bad); }
.cards { display:grid; grid-template-columns:repeat(auto-fit,minmax(9.5rem,1fr)); gap:.75rem; }
.card { background:var(--chip); border:1px solid var(--line); border-radius:.6rem; padding:.75rem .9rem; }
.card .k { color:var(--muted); font-size:.78rem; text-transform:uppercase; letter-spacing:.04em; }
.card .v { font-size:1.35rem; font-weight:650; margin-top:.15rem; }
.scroll { overflow-x:auto; -webkit-overflow-scrolling:touch; }
table { border-collapse:collapse; width:100%; font-size:.88rem; min-width:34rem; }
th,td { text-align:left; padding:.45rem .7rem; border-bottom:1px solid var(--line); }
th { color:var(--muted); font-weight:600; font-size:.78rem; text-transform:uppercase;
  letter-spacing:.04em; white-space:nowrap; }
td.n, th.n { text-align:right; font-variant-numeric:tabular-nums; }
tr:last-child td { border-bottom:none; }
.good { color:var(--good); font-weight:600; }
.bad { color:var(--bad); font-weight:600; }
code { background:var(--chip); padding:.1rem .3rem; border-radius:.25rem; font-size:.85em; }
ul.warn { margin:.4rem 0 0; padding-left:1.1rem; color:var(--muted); }
footer { margin-top:2.5rem; padding-top:1rem; border-top:1px solid var(--line);
  color:var(--muted); font-size:.8rem; }
"""


def _html_table(headers: list[str], rows: list[list[str]], numeric: set[int] | None = None) -> str:
    """Build an HTML table with pre-escaped cell content.

    Args:
        headers: Column headings.
        rows: Row values; cells may contain trusted markup produced here.
        numeric: Indices of columns to right-align.

    Returns:
        An HTML fragment wrapped in a horizontally scrollable container.
    """
    numeric = numeric or set()
    head = "".join(
        f'<th class="n">{html.escape(h)}</th>' if i in numeric else f"<th>{html.escape(h)}</th>"
        for i, h in enumerate(headers)
    )
    body = ""
    for row in rows:
        cells = "".join(
            f'<td class="n">{c}</td>' if i in numeric else f"<td>{c}</td>"
            for i, c in enumerate(row)
        )
        body += f"<tr>{cells}</tr>"
    return f'<div class="scroll"><table><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table></div>'


def render_html(report: RepairReport) -> str:
    """Render a report as a self-contained HTML document.

    The output references no external stylesheets, scripts, fonts, or images, so
    it can be attached to a CI job or emailed and still render correctly.

    Args:
        report: The report to render.

    Returns:
        A complete HTML document.
    """
    esc = html.escape
    status_class = "ok" if report.ok else "bad"
    status_text = "All geometries valid" if report.ok else "Invalid geometries remain"

    cards = [
        ("Features in", f"{report.before.feature_count:,}"),
        ("Features out", f"{report.after.feature_count:,}"),
        ("Invalid before", f"{report.before.invalid:,}"),
        ("Invalid after", f"{report.after.invalid:,}"),
        ("Area delta", f"{report.area_delta_pct:+.4f}%"),
        ("Duration", f"{report.total_seconds:.2f}s"),
    ]
    cards_html = "".join(
        f'<div class="card"><div class="k">{esc(k)}</div><div class="v">{esc(v)}</div></div>'
        for k, v in cards
    )

    summary_rows = [
        ["Features", f"{report.before.feature_count:,}", f"{report.after.feature_count:,}",
         f"{report.feature_delta:+,}"],
        ["Valid", f"{report.before.valid:,}", f"{report.after.valid:,}",
         f"{report.after.valid - report.before.valid:+,}"],
        ["Invalid", f"{report.before.invalid:,}",
         f'<span class="{"good" if report.after.invalid == 0 else "bad"}">{report.after.invalid:,}</span>',
         f"{report.after.invalid - report.before.invalid:+,}"],
        ["Empty", f"{report.before.empty:,}", f"{report.after.empty:,}", ""],
        ["CRS", esc(report.before.crs), esc(report.after.crs), ""],
        ["Total area", esc(_format_number(report.before.total_area)),
         esc(_format_number(report.after.total_area)),
         f"{esc(_format_number(report.area_delta))} ({report.area_delta_pct:+.4f}%)"],
        ["Total length", esc(_format_number(report.before.total_length)),
         esc(_format_number(report.after.total_length)),
         esc(_format_number(report.length_delta))],
    ]

    reason_rows = []
    for reason in sorted(set(report.before.reasons) | set(report.after.reasons)):
        after = report.after.reasons.get(reason, 0)
        reason_rows.append([
            f"<code>{esc(reason)}</code>",
            f"{report.before.reasons.get(reason, 0):,}",
            f'<span class="{"good" if after == 0 else "bad"}">{after:,}</span>',
        ])
    if not reason_rows:
        reason_rows = [["<code>none</code>", "0", '<span class="good">0</span>']]

    type_rows = [
        [esc(name), f"{report.before.geometry_types.get(name, 0):,}",
         f"{report.after.geometry_types.get(name, 0):,}"]
        for name in sorted(set(report.before.geometry_types) | set(report.after.geometry_types))
    ] or [["-", "0", "0"]]

    stage_rows = [
        [esc(r.name), f"{r.features_in:,}", f"{r.features_out:,}", f"{r.changed:,}",
         f"{r.dropped:,}", f"{r.added:,}", f"{r.seconds:.3f}", esc(_details_text(r.details))]
        for r in report.stages
    ] or [["-", "0", "0", "0", "0", "0", "0.000", ""]]

    sections = [
        f'<h2>Summary</h2>{_html_table(["Metric", "Before", "After", "Delta"], summary_rows, {1, 2, 3})}',
        f'<h2>Invalidity by reason</h2>{_html_table(["Reason", "Before", "After"], reason_rows, {1, 2})}',
        f'<h2>Geometry types</h2>{_html_table(["Type", "Before", "After"], type_rows, {1, 2})}',
        f'<h2>Stages</h2>{_html_table(["Stage", "In", "Out", "Changed", "Dropped", "Added", "Seconds", "Details"], stage_rows, {1, 2, 3, 4, 5, 6})}',
    ]

    if len(report.source_crs_counts) > 1:
        crs_rows = [[f"<code>{esc(k)}</code>", f"{v:,}"] for k, v in sorted(report.source_crs_counts.items())]
        sections.append(
            f'<h2>Source CRS histogram</h2>{_html_table(["CRS", "Features"], crs_rows, {1})}'
        )

    if report.warnings:
        items = "".join(f"<li>{esc(w)}</li>" for w in report.warnings)
        sections.append(f'<h2>Warnings</h2><ul class="warn">{items}</ul>')

    output_line = f" &rarr; <code>{esc(report.output_path)}</code>" if report.output_path else ""
    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Geometry repair report</title>
<style>{_HTML_STYLE}</style>
</head>
<body>
<main>
<h1>Geometry repair report</h1>
<p class="sub"><code>{esc(report.input_path)}</code>{output_line}<br>
Run at {esc(report.started_at)} in {report.chunk_count} chunk(s) &middot;
<span class="status {status_class}">{esc(status_text)}</span></p>
<div class="cards">{cards_html}</div>
{"".join(sections)}
<footer>Generated by geometry-repair-cli.</footer>
</main>
</body>
</html>
"""
