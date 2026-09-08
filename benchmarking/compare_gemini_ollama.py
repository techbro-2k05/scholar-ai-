#!/usr/bin/env python3
"""
Benchmark Gemini vs Ollama on the common high-confidence subset.

Expected layout:
benchmarking/
├── dataset_result_gemini.csv
├── dataset_result_ollama.csv
└── compare_gemini_ollama.py

What this script does:
1. Reads Gemini CSV.
2. Keeps only rows with overall_confidence >= GEMINI_CONFIDENCE_THRESHOLD.
3. Intersects those files with successful Ollama rows.
4. Normalizes file paths so:
      dataset/123.pdf
      /some/project/dataset/123.pdf
      123.pdf
   can be matched by their dataset-relative filename.
5. Compares:
      overall score
      overall bias
      quantity
      quality
      relevance
      manner
6. Writes:
      comparison_metrics.txt
      comparison_common_rows.csv
      comparison_summary.csv
      comparison_graphs/*.png

The comparison uses the actual values already present in the two CSVs.
No scores are re-generated or altered.
"""

from pathlib import Path
import json
import math
import re
import warnings

import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

warnings.filterwarnings("ignore", category=RuntimeWarning)


# ============================================================
# CONFIG
# ============================================================

GEMINI_CSV = Path("dataset_result_gemini.csv")
OLLAMA_CSV = Path("dataset_result_ollama.csv")

OUTPUT_DIR = Path("comparison_output")
GRAPH_DIR = OUTPUT_DIR / "comparison_graphs"

GEMINI_CONFIDENCE_THRESHOLD = 0.75

# If True, only Ollama rows with status == success are included.
REQUIRE_OLLAMA_SUCCESS = True

# Comparison metrics.
# Gemini -> Ollama
METRICS = {
    "overall_score": {
        "gemini": "overall_score",
        "ollama": "overall_quality_score",
        "label": "Overall Score",
        "scale": (0, 100),
    },
    # These columns exist in BOTH CSVs. After the merge below,
    # pandas adds _gemini / _ollama suffixes to the duplicate names.
    "bias_score": {
        "gemini": "bias_score_gemini",
        "ollama": "bias_score_ollama",
        "label": "Bias Score",
        # Gemini and Ollama are both plotted on a 0–100 scale.
        # Ollama's CSV remains untouched; conversion happens only in memory.
        "scale": (0, 100),
        "ollama_multiplier": 100.0,
    },
    "quantity_score": {
        "gemini": "quantity_score_gemini",
        "ollama": "quantity_score_ollama",
        "label": "Quantity",
        "scale": (0, 100),
    },
    "quality_score": {
        "gemini": "quality_score_gemini",
        "ollama": "quality_score_ollama",
        "label": "Quality",
        "scale": (0, 100),
    },
    "relevance_score": {
        "gemini": "relevance_score_gemini",
        "ollama": "relevance_score_ollama",
        "label": "Relevance",
        "scale": (0, 100),
    },
    "manner_score": {
        "gemini": "manner_score_gemini",
        "ollama": "manner_score_ollama",
        "label": "Manner",
        "scale": (0, 100),
    },
}


# ============================================================
# HELPERS
# ============================================================

def normalize_column_name(name: str) -> str:
    """Remove accidental markdown/bold markers and surrounding whitespace."""
    return str(name).strip().replace("**", "").strip()


def normalize_columns(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df.columns = [normalize_column_name(c) for c in df.columns]
    return df


def normalize_path(value) -> str:
    """
    Match paths by the part after 'dataset/' when possible.

    Examples:
        dataset/102673633.pdf
        /Users/x/project/dataset/102673633.pdf
        102673633.pdf
    all become:
        102673633.pdf
    """
    if pd.isna(value):
        return ""

    s = str(value).strip().replace("\\", "/")

    # Remove repeated leading './'
    s = re.sub(r"^(?:\./)+", "", s)

    # Prefer everything after a dataset/ directory.
    matches = list(re.finditer(r"(?:^|/)dataset/", s, flags=re.IGNORECASE))
    if matches:
        s = s[matches[-1].end():]

    # If it is still an absolute path, use the filename.
    if s.startswith("/"):
        s = Path(s).name

    # Handle a bare path.
    s = s.lstrip("./")

    return s


def numeric_series(df: pd.DataFrame, column: str, multiplier: float = 1.0) -> pd.Series:
    if column not in df.columns:
        return pd.Series(np.nan, index=df.index, dtype=float)
    return pd.to_numeric(df[column], errors="coerce") * multiplier


def safe_json_load(value):
    if pd.isna(value):
        return None
    if isinstance(value, (dict, list)):
        return value
    try:
        return json.loads(str(value))
    except Exception:
        return None


def finite_pair(x, y):
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    mask = np.isfinite(x) & np.isfinite(y)
    return x[mask], y[mask]


def pearson_r(x, y):
    x, y = finite_pair(x, y)
    if len(x) < 2 or np.std(x) == 0 or np.std(y) == 0:
        return np.nan
    return float(np.corrcoef(x, y)[0, 1])


def spearman_r(x, y):
    x, y = finite_pair(x, y)
    if len(x) < 2:
        return np.nan

    # Rank manually to avoid requiring scipy.
    xr = pd.Series(x).rank(method="average").to_numpy()
    yr = pd.Series(y).rank(method="average").to_numpy()

    if np.std(xr) == 0 or np.std(yr) == 0:
        return np.nan
    return float(np.corrcoef(xr, yr)[0, 1])


def mean_or_nan(values):
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]
    return float(np.mean(values)) if len(values) else np.nan


def median_or_nan(values):
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]
    return float(np.median(values)) if len(values) else np.nan


def rmse(x, y):
    x, y = finite_pair(x, y)
    if len(x) == 0:
        return np.nan
    return float(np.sqrt(np.mean((x - y) ** 2)))


def mae(x, y):
    x, y = finite_pair(x, y)
    if len(x) == 0:
        return np.nan
    return float(np.mean(np.abs(x - y)))


def pct_within(x, y, threshold):
    x, y = finite_pair(x, y)
    if len(x) == 0:
        return np.nan
    return float(np.mean(np.abs(x - y) <= threshold) * 100)


def safe_filename(name: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", name)


def savefig(path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    plt.tight_layout()
    plt.savefig(path, dpi=180, bbox_inches="tight")
    plt.close()


# ============================================================
# LOAD + MATCH DATA
# ============================================================

def load_and_match():
    if not GEMINI_CSV.exists():
        raise FileNotFoundError(f"Gemini CSV not found: {GEMINI_CSV.resolve()}")

    if not OLLAMA_CSV.exists():
        raise FileNotFoundError(f"Ollama CSV not found: {OLLAMA_CSV.resolve()}")

    gemini = normalize_columns(pd.read_csv(GEMINI_CSV, low_memory=False))
    ollama = normalize_columns(pd.read_csv(OLLAMA_CSV, low_memory=False))

    required_gemini = {"file_path", "overall_confidence", "overall_score", "bias_score",
                       "quantity_score", "quality_score", "relevance_score", "manner_score"}
    missing_gemini = required_gemini - set(gemini.columns)
    if missing_gemini:
        raise ValueError(f"Missing Gemini columns: {sorted(missing_gemini)}")

    required_ollama = {
        "filepath",
        "overall_quality_score",
        "bias_score",
        "quantity_score",
        "quality_score",
        "relevance_score",
        "manner_score",
    }
    missing_ollama = required_ollama - set(ollama.columns)
    if missing_ollama:
        raise ValueError(f"Missing Ollama columns: {sorted(missing_ollama)}")

    gemini["match_path"] = gemini["file_path"].map(normalize_path)
    ollama["match_path"] = ollama["filepath"].map(normalize_path)

    gemini["overall_confidence_num"] = numeric_series(gemini, "overall_confidence")

    high_conf = gemini[
        gemini["overall_confidence_num"] >= GEMINI_CONFIDENCE_THRESHOLD
    ].copy()

    if REQUIRE_OLLAMA_SUCCESS and "status" in ollama.columns:
        ollama = ollama[
            ollama["status"].astype(str).str.lower().eq("success")
        ].copy()

    # Drop empty match keys.
    high_conf = high_conf[high_conf["match_path"] != ""].copy()
    ollama = ollama[ollama["match_path"] != ""].copy()

    # If duplicates exist, keep the first successful row.
    high_conf = high_conf.drop_duplicates("match_path", keep="first")
    ollama = ollama.drop_duplicates("match_path", keep="first")

    common = high_conf.merge(
        ollama,
        on="match_path",
        how="inner",
        suffixes=("_gemini", "_ollama"),
    )

    # Fail loudly if the duplicate score columns were not created as expected.
    expected_merged_columns = {
        "bias_score_gemini", "bias_score_ollama",
        "quantity_score_gemini", "quantity_score_ollama",
        "quality_score_gemini", "quality_score_ollama",
        "relevance_score_gemini", "relevance_score_ollama",
        "manner_score_gemini", "manner_score_ollama",
    }
    missing_merged = expected_merged_columns - set(common.columns)
    if missing_merged:
        raise ValueError(
            "Expected duplicated metric columns after Gemini/Ollama merge are missing: "
            f"{sorted(missing_merged)}"
        )

    return gemini, ollama, high_conf, common


# ============================================================
# METRICS
# ============================================================

def calculate_metric_summary(common: pd.DataFrame):
    rows = []

    for key, spec in METRICS.items():
        g_col = spec["gemini"]
        o_col = spec["ollama"]

        g = numeric_series(common, g_col)
        o = numeric_series(common, o_col)

        mask = np.isfinite(g.to_numpy()) & np.isfinite(o.to_numpy())
        g = g.to_numpy()[mask]
        o = o.to_numpy()[mask]

        diff = o - g
        abs_diff = np.abs(diff)

        scale_min, scale_max = spec["scale"]
        scale_range = scale_max - scale_min

        # Useful normalized MAE, expressed as percentage of the metric scale.
        nmae_pct = (
            float(np.mean(abs_diff) / scale_range * 100)
            if len(abs_diff) and scale_range
            else np.nan
        )

        # Agreement thresholds: 1% and 5% of the metric's full scale.
        threshold_1 = scale_range * 0.01
        threshold_5 = scale_range * 0.05

        rows.append({
            "metric": key,
            "label": spec["label"],
            "n": len(g),
            "gemini_mean": mean_or_nan(g),
            "ollama_mean": mean_or_nan(o),
            "mean_signed_difference_ollama_minus_gemini": mean_or_nan(diff),
            "median_signed_difference": median_or_nan(diff),
            "mean_absolute_difference": mean_or_nan(abs_diff),
            "median_absolute_difference": median_or_nan(abs_diff),
            "rmse": rmse(g, o),
            "normalized_mae_percent_of_scale": nmae_pct,
            "pearson_correlation": pearson_r(g, o),
            "spearman_correlation": spearman_r(g, o),
            "within_1pct_scale_percent": pct_within(g, o, threshold_1),
            "within_5pct_scale_percent": pct_within(g, o, threshold_5),
            "gemini_std": float(np.std(g, ddof=1)) if len(g) > 1 else np.nan,
            "ollama_std": float(np.std(o, ddof=1)) if len(o) > 1 else np.nan,
        })

    return pd.DataFrame(rows)


# ============================================================
# GRAPHS
# ============================================================

def plot_scatter(common, key, spec):
    g = numeric_series(common, spec["gemini"])
    o = numeric_series(common, spec["ollama"], spec.get("ollama_multiplier", 1.0))
    g, o = finite_pair(g, o)

    if len(g) == 0:
        return

    lo, hi = spec["scale"]
    r = pearson_r(g, o)

    plt.figure(figsize=(8, 7))
    plt.scatter(g, o, alpha=0.55, s=20)

    plt.plot([lo, hi], [lo, hi], linestyle="--", linewidth=1.5)

    plt.xlim(lo, hi)
    plt.ylim(lo, hi)
    plt.xlabel("Gemini")
    plt.ylabel("Ollama")
    plt.title(f"{spec['label']} — Gemini vs Ollama")
    plt.text(
        0.03, 0.97,
        f"n = {len(g)}\nPearson r = {r:.3f}" if np.isfinite(r) else f"n = {len(g)}",
        transform=plt.gca().transAxes,
        va="top",
        bbox=dict(boxstyle="round", alpha=0.85),
    )
    savefig(GRAPH_DIR / f"{key}_01_scatter.png")


def plot_difference_histogram(common, key, spec):
    g = numeric_series(common, spec["gemini"])
    o = numeric_series(common, spec["ollama"], spec.get("ollama_multiplier", 1.0))
    g, o = finite_pair(g, o)

    if len(g) == 0:
        return

    diff = o - g

    plt.figure(figsize=(9, 6))
    plt.hist(diff, bins=30)
    plt.axvline(0, linestyle="--", linewidth=1.5)
    plt.axvline(np.mean(diff), linestyle="-", linewidth=1.2)

    plt.xlabel("Ollama − Gemini")
    plt.ylabel("Number of papers")
    plt.title(f"{spec['label']} — Difference Distribution")
    plt.text(
        0.03, 0.97,
        f"Mean diff = {np.mean(diff):.3f}\nMedian diff = {np.median(diff):.3f}",
        transform=plt.gca().transAxes,
        va="top",
        bbox=dict(boxstyle="round", alpha=0.85),
    )
    savefig(GRAPH_DIR / f"{key}_02_difference_histogram.png")


def plot_abs_difference_histogram(common, key, spec):
    g = numeric_series(common, spec["gemini"])
    o = numeric_series(common, spec["ollama"], spec.get("ollama_multiplier", 1.0))
    g, o = finite_pair(g, o)

    if len(g) == 0:
        return

    abs_diff = np.abs(o - g)

    plt.figure(figsize=(9, 6))
    plt.hist(abs_diff, bins=30)
    plt.axvline(np.mean(abs_diff), linestyle="--", linewidth=1.5)

    plt.xlabel("|Ollama − Gemini|")
    plt.ylabel("Number of papers")
    plt.title(f"{spec['label']} — Absolute Difference Distribution")
    plt.text(
        0.03, 0.97,
        f"MAE = {np.mean(abs_diff):.3f}\nMedian = {np.median(abs_diff):.3f}",
        transform=plt.gca().transAxes,
        va="top",
        bbox=dict(boxstyle="round", alpha=0.85),
    )
    savefig(GRAPH_DIR / f"{key}_03_absolute_difference.png")


def plot_paired_sorted(common, key, spec):
    g = numeric_series(common, spec["gemini"])
    o = numeric_series(common, spec["ollama"], spec.get("ollama_multiplier", 1.0))
    g, o = finite_pair(g, o)

    if len(g) == 0:
        return

    # Sort by Gemini score so trends are easier to inspect.
    order = np.argsort(g)
    g = g[order]
    o = o[order]

    x = np.arange(len(g))

    plt.figure(figsize=(12, 6))
    plt.plot(x, g, linewidth=1.2, label="Gemini")
    plt.plot(x, o, linewidth=1.2, label="Ollama")

    plt.xlabel("Papers sorted by Gemini score")
    plt.ylabel("Score")
    plt.title(f"{spec['label']} — Paired Scores")
    plt.legend()
    savefig(GRAPH_DIR / f"{key}_04_paired_sorted.png")


def plot_bland_altman(common, key, spec):
    g = numeric_series(common, spec["gemini"])
    o = numeric_series(common, spec["ollama"], spec.get("ollama_multiplier", 1.0))
    g, o = finite_pair(g, o)

    if len(g) == 0:
        return

    mean = (g + o) / 2
    diff = o - g
    md = np.mean(diff)
    sd = np.std(diff, ddof=1) if len(diff) > 1 else np.nan

    upper = md + 1.96 * sd if np.isfinite(sd) else np.nan
    lower = md - 1.96 * sd if np.isfinite(sd) else np.nan

    plt.figure(figsize=(9, 6))
    plt.scatter(mean, diff, alpha=0.55, s=20)
    plt.axhline(md, linestyle="--", linewidth=1.5)
    if np.isfinite(upper):
        plt.axhline(upper, linestyle=":", linewidth=1.2)
        plt.axhline(lower, linestyle=":", linewidth=1.2)

    plt.xlabel("(Gemini + Ollama) / 2")
    plt.ylabel("Ollama − Gemini")
    plt.title(f"{spec['label']} — Bland–Altman Agreement")

    if np.isfinite(upper):
        plt.text(
            0.03, 0.97,
            f"Mean diff = {md:.3f}\n"
            f"95% limits = [{lower:.3f}, {upper:.3f}]",
            transform=plt.gca().transAxes,
            va="top",
            bbox=dict(boxstyle="round", alpha=0.85),
        )

    savefig(GRAPH_DIR / f"{key}_05_bland_altman.png")


def plot_difference_vs_gemini(common, key, spec):
    g = numeric_series(common, spec["gemini"])
    o = numeric_series(common, spec["ollama"], spec.get("ollama_multiplier", 1.0))
    g, o = finite_pair(g, o)

    if len(g) == 0:
        return

    diff = o - g

    plt.figure(figsize=(9, 6))
    plt.scatter(g, diff, alpha=0.55, s=20)
    plt.axhline(0, linestyle="--", linewidth=1.5)

    plt.xlabel("Gemini score")
    plt.ylabel("Ollama − Gemini")
    plt.title(f"{spec['label']} — Difference vs Gemini")
    savefig(GRAPH_DIR / f"{key}_06_difference_vs_gemini.png")


def plot_boxplot(common, key, spec):
    g = numeric_series(common, spec["gemini"])
    o = numeric_series(common, spec["ollama"], spec.get("ollama_multiplier", 1.0))
    g, o = finite_pair(g, o)

    if len(g) == 0:
        return

    plt.figure(figsize=(7, 6))
    plt.boxplot([g, o], tick_labels=["Gemini", "Ollama"])

    plt.ylabel("Score")
    plt.title(f"{spec['label']} — Score Distribution")
    savefig(GRAPH_DIR / f"{key}_07_boxplot.png")


def plot_cumulative_absolute_error(common, key, spec):
    g = numeric_series(common, spec["gemini"])
    o = numeric_series(common, spec["ollama"], spec.get("ollama_multiplier", 1.0))
    g, o = finite_pair(g, o)

    if len(g) == 0:
        return

    abs_diff = np.sort(np.abs(o - g))
    y = np.arange(1, len(abs_diff) + 1) / len(abs_diff) * 100

    plt.figure(figsize=(9, 6))
    plt.plot(abs_diff, y, linewidth=1.5)

    plt.xlabel("|Ollama − Gemini|")
    plt.ylabel("Papers ≤ error (%)")
    plt.title(f"{spec['label']} — Cumulative Absolute Error")
    plt.ylim(0, 100)
    savefig(GRAPH_DIR / f"{key}_08_cumulative_absolute_error.png")


def plot_metric_comparison_summary(summary):
    labels = summary["label"].tolist()
    mae_values = summary["mean_absolute_difference"].to_numpy(float)

    plt.figure(figsize=(10, 6))
    x = np.arange(len(labels))
    plt.bar(x, mae_values)
    plt.xticks(x, labels, rotation=25, ha="right")
    plt.ylabel("Mean Absolute Difference")
    plt.title("Gemini vs Ollama — Mean Absolute Difference")
    savefig(GRAPH_DIR / "09_all_metrics_mae.png")


def plot_correlation_summary(summary):
    labels = summary["label"].tolist()
    values = summary["pearson_correlation"].to_numpy(float)

    plt.figure(figsize=(10, 6))
    x = np.arange(len(labels))
    plt.bar(x, values)
    plt.axhline(0, linestyle="--", linewidth=1)
    plt.xticks(x, labels, rotation=25, ha="right")
    plt.ylabel("Pearson correlation")
    plt.ylim(-1, 1)
    plt.title("Gemini vs Ollama — Pearson Correlation")
    savefig(GRAPH_DIR / "10_all_metrics_correlation.png")


def plot_mean_score_comparison(summary):
    labels = summary["label"].tolist()
    gemini = summary["gemini_mean"].to_numpy(float)
    ollama = summary["ollama_mean"].to_numpy(float)

    x = np.arange(len(labels))
    width = 0.38

    plt.figure(figsize=(11, 6))
    plt.bar(x - width / 2, gemini, width, label="Gemini")
    plt.bar(x + width / 2, ollama, width, label="Ollama")
    plt.xticks(x, labels, rotation=25, ha="right")
    plt.ylabel("Mean score")
    plt.title("Gemini vs Ollama — Mean Scores")
    plt.legend()
    savefig(GRAPH_DIR / "11_all_metrics_mean_scores.png")


# ============================================================
# TEXT REPORT
# ============================================================

def write_text_report(
    gemini,
    ollama,
    high_conf,
    common,
    summary,
):
    report_path = OUTPUT_DIR / "comparison_metrics.txt"

    with report_path.open("w", encoding="utf-8") as f:
        f.write("=" * 90 + "\n")
        f.write("GEMINI vs OLLAMA DATASET COMPARISON\n")
        f.write("=" * 90 + "\n\n")

        f.write("CONFIGURATION\n")
        f.write("-" * 90 + "\n")
        f.write(f"Gemini CSV: {GEMINI_CSV}\n")
        f.write(f"Ollama CSV: {OLLAMA_CSV}\n")
        f.write(f"Gemini overall confidence threshold: >= {GEMINI_CONFIDENCE_THRESHOLD:.2f}\n")
        f.write(f"Require Ollama success: {REQUIRE_OLLAMA_SUCCESS}\n\n")

        f.write("DATASET COUNTS\n")
        f.write("-" * 90 + "\n")
        f.write(f"Gemini total rows: {len(gemini)}\n")
        f.write(f"Gemini rows with confidence >= threshold: {len(high_conf)}\n")
        f.write(f"Ollama rows considered: {len(ollama)}\n")
        f.write(f"Common files: {len(common)}\n")

        if len(high_conf):
            coverage = len(common) / len(high_conf) * 100
            f.write(f"Ollama coverage of high-confidence Gemini set: {coverage:.2f}%\n")
        f.write("\n")

        f.write("INTERPRETATION OF DIFFERENCE\n")
        f.write("-" * 90 + "\n")
        f.write("Difference is defined as: Ollama - Gemini.\n")
        f.write("Positive difference = Ollama scores higher.\n")
        f.write("Negative difference = Ollama scores lower.\n")
        f.write("MAE = mean absolute difference.\n")
        f.write("RMSE = root mean squared difference; it penalizes large disagreements more heavily.\n")
        f.write("Pearson/Spearman measure association, not exact agreement.\n")
        f.write("Bland-Altman plots show systematic bias and agreement limits.\n\n")

        f.write("SUMMARY TABLE\n")
        f.write("-" * 90 + "\n")
        f.write(summary.to_string(index=False, float_format=lambda x: f"{x:.4f}"))
        f.write("\n\n")

        f.write("PER-METRIC INTERPRETATION\n")
        f.write("-" * 90 + "\n")

        for _, row in summary.iterrows():
            f.write(f"\n{row['label']}\n")
            f.write(f"  n = {int(row['n'])}\n")
            f.write(f"  Gemini mean = {row['gemini_mean']:.4f}\n")
            f.write(f"  Ollama mean = {row['ollama_mean']:.4f}\n")
            f.write(
                "  Mean signed difference (Ollama-Gemini) = "
                f"{row['mean_signed_difference_ollama_minus_gemini']:.4f}\n"
            )
            f.write(f"  Mean absolute difference = {row['mean_absolute_difference']:.4f}\n")
            f.write(f"  Median absolute difference = {row['median_absolute_difference']:.4f}\n")
            f.write(f"  RMSE = {row['rmse']:.4f}\n")
            f.write(
                "  Normalized MAE (% of full scale) = "
                f"{row['normalized_mae_percent_of_scale']:.4f}%\n"
            )
            f.write(f"  Pearson r = {row['pearson_correlation']:.4f}\n")
            f.write(f"  Spearman rho = {row['spearman_correlation']:.4f}\n")
            f.write(
                "  Within 1% of metric scale = "
                f"{row['within_1pct_scale_percent']:.2f}%\n"
            )
            f.write(
                "  Within 5% of metric scale = "
                f"{row['within_5pct_scale_percent']:.2f}%\n"
            )

        # A useful overall directional summary.
        overall = summary[summary["metric"] == "overall_score"]
        bias = summary[summary["metric"] == "bias_score"]

        f.write("\n")
        f.write("OVERALL TAKEAWAYS\n")
        f.write("-" * 90 + "\n")

        if len(overall):
            r = overall.iloc[0]
            f.write(
                f"Overall score: Ollama is on average "
                f"{r['mean_signed_difference_ollama_minus_gemini']:.3f} points "
                f"{'higher' if r['mean_signed_difference_ollama_minus_gemini'] >= 0 else 'lower'} "
                f"than Gemini.\n"
            )
            f.write(
                f"Overall score MAE = {r['mean_absolute_difference']:.3f}; "
                f"RMSE = {r['rmse']:.3f}; Pearson r = {r['pearson_correlation']:.3f}.\n"
            )

        if len(bias):
            r = bias.iloc[0]
            f.write(
                f"Bias score: Ollama is on average "
                f"{r['mean_signed_difference_ollama_minus_gemini']:.4f} "
                f"{'higher' if r['mean_signed_difference_ollama_minus_gemini'] >= 0 else 'lower'} "
                f"than Gemini.\n"
            )
            f.write(
                f"Bias score MAE = {r['mean_absolute_difference']:.4f}; "
                f"RMSE = {r['rmse']:.4f}; Pearson r = {r['pearson_correlation']:.3f}.\n"
            )

        f.write("\n")
        f.write("GRAPHS GENERATED\n")
        f.write("-" * 90 + "\n")
        f.write("For each metric:\n")
        f.write("  01_scatter.png              Gemini vs Ollama with identity line\n")
        f.write("  02_difference_histogram.png Distribution of signed differences\n")
        f.write("  03_absolute_difference.png  Distribution of absolute errors\n")
        f.write("  04_paired_sorted.png        Paired score curves sorted by Gemini\n")
        f.write("  05_bland_altman.png         Agreement / systematic difference\n")
        f.write("  06_difference_vs_gemini.png Error as a function of Gemini score\n")
        f.write("  07_boxplot.png              Score distribution comparison\n")
        f.write("  08_cumulative_absolute_error.png Cumulative error curve\n")
        f.write("\nAdditional cross-metric graphs:\n")
        f.write("  09_all_metrics_mae.png\n")
        f.write("  10_all_metrics_correlation.png\n")
        f.write("  11_all_metrics_mean_scores.png\n")

    return report_path


# ============================================================
# MAIN
# ============================================================

def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    GRAPH_DIR.mkdir(parents=True, exist_ok=True)

    print("=" * 80)
    print("Gemini vs Ollama benchmark comparison")
    print("=" * 80)

    gemini, ollama, high_conf, common = load_and_match()

    print(f"Gemini total rows:                 {len(gemini)}")
    print(f"Gemini confidence >= 0.75:         {len(high_conf)}")
    print(f"Ollama rows considered:             {len(ollama)}")
    print(f"Common files:                        {len(common)}")

    # Show valid numeric pairs before generating plots.
    print()
    print("Valid numeric pairs:")
    for key, spec in METRICS.items():
        g = numeric_series(common, spec["gemini"])
        o = numeric_series(common, spec["ollama"], spec.get("ollama_multiplier", 1.0))
        valid = np.isfinite(g.to_numpy()) & np.isfinite(o.to_numpy())
        print(f"  {spec['label']:<20} {int(valid.sum())}/{len(common)}")
    print()

    if len(common) == 0:
        raise RuntimeError(
            "No common files were found after confidence filtering and path normalization."
        )

    # Save exact matched rows for auditability.
    common.to_csv(
        OUTPUT_DIR / "comparison_common_rows.csv",
        index=False,
    )

    summary = calculate_metric_summary(common)
    summary.to_csv(
        OUTPUT_DIR / "comparison_summary.csv",
        index=False,
    )

    for key, spec in METRICS.items():
        print(f"Generating graphs: {spec['label']}")
        plot_scatter(common, key, spec)
        plot_difference_histogram(common, key, spec)
        plot_abs_difference_histogram(common, key, spec)
        plot_paired_sorted(common, key, spec)
        plot_bland_altman(common, key, spec)
        plot_difference_vs_gemini(common, key, spec)
        plot_boxplot(common, key, spec)
        plot_cumulative_absolute_error(common, key, spec)

    plot_metric_comparison_summary(summary)
    plot_correlation_summary(summary)
    plot_mean_score_comparison(summary)

    report = write_text_report(
        gemini=gemini,
        ollama=ollama,
        high_conf=high_conf,
        common=common,
        summary=summary,
    )

    # Also save the actual common file list.
    pd.DataFrame({
        "match_path": common["match_path"],
        "gemini_file_path": common["file_path"],
        "ollama_filepath": common["filepath"],
        "gemini_overall_confidence": common["overall_confidence_num"],
    }).to_csv(
        OUTPUT_DIR / "common_high_confidence_files.csv",
        index=False,
    )

    print()
    print("=" * 80)
    print("DONE")
    print("=" * 80)
    print(f"Common files: {len(common)}")
    print(f"Text report:  {report}")
    print(f"Graphs:       {GRAPH_DIR}")
    print(f"CSV summary:  {OUTPUT_DIR / 'comparison_summary.csv'}")
    print(f"Common list:  {OUTPUT_DIR / 'common_high_confidence_files.csv'}")


if __name__ == "__main__":
    main()
