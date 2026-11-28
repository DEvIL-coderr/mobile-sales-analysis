from __future__ import annotations

from pathlib import Path
import re
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
RESULTS = ROOT / "results"
FIGURES = RESULTS / "figures"


def ensure_dirs() -> None:
    for path in (RAW, RESULTS, FIGURES, RESULTS / "match", RESULTS / "mobile", RESULTS / "fastfood"):
        path.mkdir(parents=True, exist_ok=True)


def clean_headers(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out.columns = [str(c).strip() for c in out.columns]
    return out


def numeric(df: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    out = df.copy()
    for col in columns:
        if col in out.columns:
            out[col] = pd.to_numeric(out[col], errors="coerce")
    return out


def save_table(df: pd.DataFrame, section: str, filename: str) -> pd.DataFrame:
    path = RESULTS / section / filename
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False, encoding="utf-8-sig")
    return df


def minmax(series: pd.Series, higher_is_better: bool = True) -> pd.Series:
    values = pd.to_numeric(series, errors="coerce")
    low, high = values.min(), values.max()
    if pd.isna(low) or pd.isna(high) or high == low:
        scaled = pd.Series(0.5, index=series.index, dtype=float)
    else:
        scaled = (values - low) / (high - low)
    if not higher_is_better:
        scaled = 1 - scaled
    return scaled.fillna(0.5)


def percentile(series: pd.Series, higher_is_better: bool = True) -> pd.Series:
    values = pd.to_numeric(series, errors="coerce")
    ranks = values.rank(pct=True, method="average")
    if not higher_is_better:
        ranks = 1 - ranks + (1 / max(int(values.notna().sum()), 1))
    return ranks.fillna(0)


def parse_capacity(series: pd.Series) -> pd.Series:
    """Convert storage/RAM quantities to GB (e.g. 1 TB -> 1024 GB, 512 MB -> 0.5 GB)."""
    text = series.astype(str).str.strip().str.upper()
    amount = pd.to_numeric(text.str.extract(r"([0-9]+(?:\.[0-9]+)?)")[0], errors="coerce")
    factor = pd.Series(1.0, index=series.index)
    factor[text.str.contains(r"\bTB\b", regex=True, na=False)] = 1024.0
    factor[text.str.contains(r"\bMB\b", regex=True, na=False)] = 1.0 / 1024.0
    factor[text.str.contains(r"\bKB\b", regex=True, na=False)] = 1.0 / (1024.0 * 1024.0)
    return amount * factor


def plot_bar(df: pd.DataFrame, x: str, y: str, title: str, filename: str,
             horizontal: bool = True, top_n: int = 15, xlabel: str | None = None,
             ylabel: str | None = None) -> None:
    if df.empty or x not in df.columns or y not in df.columns:
        return
    data = df[[x, y]].dropna().head(top_n).copy()
    if data.empty:
        return
    plt.figure(figsize=(10, max(4, min(9, len(data) * 0.38))))
    if horizontal:
        plt.barh(data[x].astype(str), pd.to_numeric(data[y], errors="coerce"))
        plt.gca().invert_yaxis()
    else:
        plt.bar(data[x].astype(str), pd.to_numeric(data[y], errors="coerce"))
        plt.xticks(rotation=35, ha="right")
    plt.title(title)
    plt.xlabel(xlabel or y.replace("_", " ").title())
    plt.ylabel(ylabel or x.replace("_", " ").title())
    plt.tight_layout()
    plt.savefig(FIGURES / filename, dpi=160, bbox_inches="tight")
    plt.close()


def markdown_table(df: pd.DataFrame, max_rows: int = 5) -> str:
    view = df.head(max_rows).copy()
    if view.empty:
        return "_No rows available._"
    view = view.replace({np.nan: ""})
    cols = [str(c) for c in view.columns]
    lines = ["| " + " | ".join(cols) + " |", "| " + " | ".join(["---"] * len(cols)) + " |"]
    for _, row in view.iterrows():
        vals = []
        for value in row.tolist():
            if isinstance(value, (float, np.floating)):
                value = f"{value:,.2f}" if np.isfinite(value) else ""
            value = str(value).replace("|", "\\|").replace("\n", " ")
            vals.append(value)
        lines.append("| " + " | ".join(vals) + " |")
    return "\n".join(lines)


def match_key(df: pd.DataFrame) -> pd.Series:
    date = df["Date"].astype(str).str.strip()
    team_a = df["Team"].astype(str).str.strip()
    team_b = df["Vs"].astype(str).str.strip()
    pairs = [" vs ".join(sorted([a, b])) for a, b in zip(team_a, team_b)]
    return date + " | " + pd.Series(pairs, index=df.index)


def overs_to_balls(value) -> float:
    """Convert cricket overs notation (e.g. 3.4 overs) to balls (22)."""
    if pd.isna(value):
        return np.nan
    try:
        val = float(str(value).strip())
        whole = int(val)
        fractional_balls = int(round((val - whole) * 10))
        if fractional_balls > 5 or fractional_balls < 0:
            return np.nan
        return whole * 6 + fractional_balls
    except (TypeError, ValueError):
        return np.nan
