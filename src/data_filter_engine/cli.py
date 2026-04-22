"""Rich CLI for local pipeline execution."""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

import structlog
import yaml
from rich.console import Console
from rich.table import Table

from data_filter_engine.core.engine import FilterEngine
from data_filter_engine.core.filters import (
    MLFilterConfig,
    RuleFilterConfig,
    StatsFilterConfig,
)

console = Console()


def setup_logging() -> None:
    structlog.configure(
        processors=[
            structlog.processors.TimeStamper(fmt="iso"),
            structlog.processors.JSONRenderer(),
        ],
        wrapper_class=structlog.make_filtering_bound_logger(logging.INFO),
        context_class=dict,
        logger_factory=structlog.PrintLoggerFactory(),
    )


def load_config(path: Path) -> list:
    with open(path) as f:
        data = yaml.safe_load(f)
    raw = data.get("filters", [])
    configs = []
    for r in raw:
        t = r["type"]
        if t == "rule":
            configs.append(RuleFilterConfig.model_validate(r))
        elif t == "stats":
            configs.append(StatsFilterConfig.model_validate(r))
        elif t == "ml":
            configs.append(MLFilterConfig.model_validate(r))
    return configs


def main(argv: list[str] | None = None) -> int:
    setup_logging()
    parser = argparse.ArgumentParser(description="Data Filter Engine CLI")
    parser.add_argument("input", type=Path, help="Input CSV or Parquet file")
    parser.add_argument("--config", "-c", type=Path, required=True, help="YAML filter config")
    parser.add_argument("--output", "-o", type=Path, default=None, help="Output file")
    parser.add_argument("--chunk-size", type=int, default=100_000, help="Rows per chunk")
    parser.add_argument("--workers", "-w", type=int, default=None, help="Max parallel workers")
    parser.add_argument("--format", choices=["csv", "parquet"], default="parquet")
    args = parser.parse_args(argv)

    if not args.input.exists():
        console.print(f"[red]Input file not found: {args.input}[/red]")
        return 1

    configs = load_config(args.config)
    if not configs:
        console.print("[red]No filters defined in config.[/red]")
        return 1

    engine = FilterEngine(
        filter_configs=configs,
        max_workers=args.workers,
        chunk_size=args.chunk_size,
        output_format=args.format,
    )

    with console.status("[bold green]Running filter pipeline..."):
        result = engine.run(args.input, args.output)

    # Summary table
    table = Table(title=f"Job {result.job_id} Summary")
    table.add_column("Metric", style="cyan")
    table.add_column("Value", style="magenta")
    table.add_row("Status", result.status)
    table.add_row("Input", str(result.input_path))
    table.add_row("Output", str(result.output_path))
    table.add_row("Original rows", str(result.total_original))
    table.add_row("Retained rows", str(result.total_retained))
    table.add_row("Dropped rows", str(result.total_dropped))
    drop_pct = (
        f"{(result.total_dropped / result.total_original) * 100:.2f}%"
        if result.total_original
        else "0%"
    )
    table.add_row("Drop rate", drop_pct)
    console.print(table)

    # Per-chunk mini-table
    chunk_table = Table(title="Per-chunk metrics")
    chunk_table.add_column("Chunk", style="cyan")
    chunk_table.add_column("Original", style="green")
    chunk_table.add_column("Retained", style="green")
    chunk_table.add_column("Dropped", style="red")
    chunk_table.add_column("Drop rate", style="yellow")
    for i, m in enumerate(result.chunk_metrics):
        chunk_table.add_row(
            str(i + 1),
            str(m["original"]),
            str(m["retained"]),
            str(m["dropped"]),
            f"{m['drop_rate'] * 100:.2f}%",
        )
    console.print(chunk_table)

    return 0


if __name__ == "__main__":
    sys.exit(main())
