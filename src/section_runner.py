"""Shared command-line runner for the three independent lab sections."""
from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import pandas as pd

from .common import ROOT, ensure_dirs

AnalysisFunction = Callable[[], tuple[dict[str, pd.DataFrame], list[str]]]


def run_section(title: str, section_folder: str, chart_prefix: str,
                analysis_function: AnalysisFunction) -> int:
    """Run one analysis module and show a readable preview of its outputs.

    The analysis module itself writes the full CSV files and charts. This
    wrapper prints the question names, a small preview, and output locations.
    It deliberately does not overwrite the combined analysis_summary.md.
    """
    ensure_dirs()
    print("=" * 72)
    print(title)
    print("=" * 72)

    try:
        results, notes = analysis_function()
    except FileNotFoundError as exc:
        print(f"\nDATASET NOT FOUND: {exc}")
        return 1
    except (ValueError, KeyError) as exc:
        print(f"\nDATA/SCHEMA ERROR: {exc}")
        return 1

    print(f"\nCompleted {len(results)} output table(s).\n")
    for question, table in results.items():
        print("-" * 72)
        print(question)
        print("-" * 72)
        if table.empty:
            print("No rows were produced for this question.\n")
        else:
            print(table.head(10).to_string(index=False))
            print()

    if notes:
        print("METHODOLOGY / DATA NOTES")
        for note in notes:
            print(f"  - {note}")

    output_dir = ROOT / "results" / section_folder
    chart_dir = ROOT / "results" / "figures"
    charts = sorted(chart_dir.glob(f"{chart_prefix}*.png"))
    print("\n" + "=" * 72)
    print(f"Full CSV results: {output_dir}")
    print(f"Charts: {chart_dir}")
    if charts:
        print("Generated/reused chart files:")
        for chart in charts:
            print(f"  - {chart.name}")
    print("The combined reports/analysis_summary.md is not changed by this single-section run.")
    print("=" * 72)
    return 0
