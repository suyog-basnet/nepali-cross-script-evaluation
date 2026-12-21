# -*- coding: utf-8 -*-
"""
Generate publication-ready (300 DPI) paper figures in results/figures/comparison/
reflecting all baseline and cross-script intervention evaluation results.

Usage (from repo root):
    python scripts/generate_paper_figures.py
    python scripts/generate_paper_figures.py --dpi 300 --out-dir results/figures/comparison
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib.patches import Patch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

# Methodological groupings for visual highlighting
TIER_MAP: dict[str, str] = {
    "logreg": "Baseline",
    "svm": "Baseline",
    "bilstm": "Baseline",
    "xlmr": "Baseline",
    "muril": "Baseline",
    "xlmr_translit": "Cross-Script Training",
    "xlmr_consistency_l1": "Cross-Script Training",
    "muril_translit": "Cross-Script Training",
    "muril_consistency_l1": "Cross-Script Training",
    "muril_translit_tuned": "Cross-Script Training",
    "bilstm_bpe": "Subword & Ensembling",
    "ensemble_neural": "Subword & Ensembling",
    "ensemble_tier2_all": "Subword & Ensembling",
}

TIER_COLORS: dict[str, str] = {
    "Baseline": "#5C768D",
    "Cross-Script Training": "#1B9E77",
    "Subword & Ensembling": "#D95F02",
}

# Logical progression order (Baselines -> Cross-Script Training -> Subword & Ensembling)
MODEL_DISPLAY_ORDER: list[str] = [
    "logreg",
    "svm",
    "bilstm",
    "bilstm_bpe",
    "xlmr",
    "xlmr_translit",
    "xlmr_consistency_l1",
    "muril",
    "muril_translit",
    "muril_consistency_l1",
    "muril_translit_tuned",
    "ensemble_neural",
    "ensemble_tier2_all",
]

KEY_MODELS_FIG2: list[str] = [
    "logreg",
    "bilstm",
    "bilstm_bpe",
    "xlmr",
    "xlmr_translit",
    "xlmr_consistency_l1",
    "muril",
    "muril_translit",
    "muril_consistency_l1",
    "ensemble_neural",
    "ensemble_tier2_all",
]

CONFUSION_MATRIX_MODELS: list[tuple[str, str]] = [
    ("muril", "MuRIL Base"),
    ("muril_translit", "MuRIL + Translit"),
    ("xlmr_translit", "XLM-R + Translit"),
    ("ensemble_tier2_all", "Ensemble (All)"),
]


def _configure_style() -> None:
    sns.set_theme(style="whitegrid", context="paper")
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
            "axes.titlesize": 11.5,
            "axes.titleweight": "bold",
            "axes.labelsize": 10,
            "xtick.labelsize": 8.8,
            "ytick.labelsize": 9.0,
            "legend.fontsize": 8.8,
            "figure.titlesize": 13,
            "figure.titleweight": "bold",
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )


def _sort_by_run_key(df: pd.DataFrame, order: list[str] | None = None) -> pd.DataFrame:
    order_list = order or MODEL_DISPLAY_ORDER
    rank = {k: i for i, k in enumerate(order_list)}
    out = df.copy()
    out["_rank"] = out["Run Key"].map(lambda k: rank.get(str(k), 999))
    out = out.sort_values("_rank", kind="stable").drop(columns=["_rank"]).reset_index(drop=True)
    return out


def _tier_of(run_key: str) -> str:
    return TIER_MAP.get(str(run_key), "Baseline")


def _format_model_label(model_name: str, run_key: str) -> str:
    if str(run_key) == "ensemble_tier2_all" or str(model_name) == "Ensemble (Tier 2 All)":
        return "Ensemble (All)"
    return str(model_name)


def _find_confusion_matrix_path(res_dir: Path, run_key: str) -> Path:
    candidates = [
        res_dir / "dl" / run_key / "confusion_matrix_test.csv",
        res_dir / "baselines" / run_key / "confusion_matrix_test.csv",
    ]
    for path in candidates:
        if path.exists():
            return path
    raise FileNotFoundError(
        f"Could not find confusion_matrix_test.csv for '{run_key}' in {candidates}"
    )


def _load_confusion_matrix(path: Path) -> tuple[np.ndarray, list[str]]:
    df = pd.read_csv(path, index_col=0)
    clean_rows = [str(idx).replace("true_", "") for idx in df.index]
    clean_cols = [str(col).replace("pred_", "") for col in df.columns]
    df.index = clean_rows
    df.columns = clean_cols
    labels = ["negative", "neutral", "positive"]
    if all(lbl in df.index and lbl in df.columns for lbl in labels):
        df = df.loc[labels, labels]
    else:
        labels = list(df.index)
    return df.to_numpy(dtype=np.float64), labels


def plot_fig1_overall_f1_vs_consistency(
    overall_df: pd.DataFrame, out_path: Path, dpi: int = 300
) -> Path:
    if overall_df.empty:
        raise ValueError("model_comparison_overall.csv is empty")
    df = _sort_by_run_key(overall_df)
    # Reverse for top-to-bottom reading in horizontal barh
    df_plot = df.iloc[::-1].reset_index(drop=True)
    n = len(df_plot)
    y = np.arange(n)

    fig, (ax_left, ax_right) = plt.subplots(
        1, 2, figsize=(14.5, max(6.2, 0.52 * n + 1.5)), sharey=True,
        gridspec_kw={"width_ratios": [1.45, 1.0], "wspace": 0.08},
    )

    h = 0.25
    bars_test = ax_left.barh(
        y + h, df_plot["Test Macro-F1"], height=h, color="#3B5B92", label="Test Macro-F1"
    )
    bars_trip = ax_left.barh(
        y, df_plot["Triplet Macro-F1"], height=h, color="#1B9E77", label="Triplet Macro-F1"
    )
    bars_all3 = ax_left.barh(
        y - h, df_plot["All-3-Correct"], height=h, color="#66C2A5", label="All-3-Correct"
    )

    for bars in (bars_test, bars_trip, bars_all3):
        for bar in bars:
            w = bar.get_width()
            ax_left.text(
                w + 0.012,
                bar.get_y() + bar.get_height() / 2,
                f"{w:.3f}",
                va="center",
                ha="left",
                fontsize=7.3,
                color="#222222",
            )

    max_score = float(
        df_plot[["Test Macro-F1", "Triplet Macro-F1", "All-3-Correct"]].to_numpy(dtype=np.float64).max()
    )
    ax_left.set_xlim(0.0, max(1.06, max_score + 0.10))
    ax_left.set_xlabel("Score (Higher is Better)")
    ax_left.set_title("Overall F1 & All-3-Correct Consistency")
    ax_left.grid(axis="x", linestyle="--", alpha=0.35)
    ax_left.grid(axis="y", visible=False)
    ax_left.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, 1.12),
        ncol=3,
        frameon=True,
        facecolor="white",
        edgecolor="#DDDDDD",
    )

    flip_colors = [TIER_COLORS[_tier_of(k)] for k in df_plot["Run Key"]]
    bars_flip = ax_right.barh(
        y, df_plot["3-Way Flip Rate"], height=0.58, color=flip_colors, alpha=0.9
    )
    for bar in bars_flip:
        w = bar.get_width()
        ax_right.text(
            w + 0.012,
            bar.get_y() + bar.get_height() / 2,
            f"{w * 100:.2f}%",
            va="center",
            ha="left",
            fontsize=8.0,
            fontweight="normal",
            color="#222222",
        )

    max_flip = float(df_plot["3-Way Flip Rate"].max()) if n > 0 else 0.7
    ax_right.set_xlim(0.0, max(0.80, max_flip + 0.14))
    ax_right.set_xlabel("3-Way Flip Rate (Lower is Better)")
    ax_right.set_title("Cross-Script 3-Way Flip Rate by Group")
    ax_right.grid(axis="x", linestyle="--", alpha=0.35)
    ax_right.grid(axis="y", visible=False)

    tier_handles = [
        Patch(facecolor=TIER_COLORS["Baseline"], label="Baseline"),
        Patch(facecolor=TIER_COLORS["Cross-Script Training"], label="Cross-Script Training"),
        Patch(facecolor=TIER_COLORS["Subword & Ensembling"], label="Subword & Ensembling"),
    ]
    ax_right.legend(
        handles=tier_handles,
        loc="upper center",
        bbox_to_anchor=(0.5, 1.12),
        ncol=2,
        frameon=True,
        facecolor="white",
        edgecolor="#DDDDDD",
        fontsize=8.0,
    )

    labels = [_format_model_label(m, k) for m, k in zip(df_plot["Model"], df_plot["Run Key"])]
    ax_left.set_yticks(y)
    ax_left.set_yticklabels(labels)

    # Subtle tier-colored y-tick labels
    for tick, key in zip(ax_left.get_yticklabels(), df_plot["Run Key"]):
        tier = _tier_of(key)
        if tier != "Baseline":
            tick.set_fontweight("bold")
        tick.set_color("#1A1A1A" if tier == "Baseline" else TIER_COLORS[tier])

    fig.suptitle(
        f"All {n} Models: Sentiment Performance vs. Cross-Script Consistency",
        y=1.02,
    )
    fig.savefig(out_path, dpi=dpi, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return out_path


def plot_fig2_triplet_f1_by_script(
    per_script_df: pd.DataFrame, out_path: Path, dpi: int = 300
) -> Path:
    subset = per_script_df[per_script_df["Run Key"].isin(KEY_MODELS_FIG2)].copy()
    if subset.empty:
        subset = per_script_df.copy()
    df = _sort_by_run_key(subset, order=KEY_MODELS_FIG2)

    n = len(df)
    x = np.arange(n)
    w = 0.25

    fig, ax = plt.subplots(figsize=(max(12.5, 1.15 * n), 5.8))

    b_dev = ax.bar(
        x - w, df["Triplet Devanagari F1"], width=w, color="#2B8CBE", label="Devanagari"
    )
    b_cm = ax.bar(
        x, df["Triplet Code-Mixed F1"], width=w, color="#E66101", label="Code-Mixed"
    )
    b_rom = ax.bar(
        x + w, df["Triplet Romanized F1"], width=w, color="#5E3C99", label="Romanized"
    )

    for bars in (b_dev, b_cm, b_rom):
        for bar in bars:
            h = bar.get_height()
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                h + 0.012,
                f"{h:.2f}",
                ha="center",
                va="bottom",
                fontsize=7.3,
                rotation=90,
            )

    labels = [_format_model_label(m, k) for m, k in zip(df["Model"], df["Run Key"])]
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=24, ha="right")
    ax.set_ylim(0.0, 1.08)
    ax.set_ylabel("Triplet Macro-F1")
    ax.set_title("Controlled Triplets: Macro-F1 by Script Across Baselines & Interventions")
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.grid(axis="x", visible=False)
    ax.legend(
        title="Script",
        loc="upper left",
        ncol=3,
        frameon=True,
        facecolor="white",
        edgecolor="#DDDDDD",
    )

    fig.savefig(out_path, dpi=dpi, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return out_path


def plot_fig3_pairwise_flip_rates(
    overall_df: pd.DataFrame, per_script_df: pd.DataFrame, out_path: Path, dpi: int = 300
) -> Path:
    if overall_df.empty or per_script_df.empty:
        raise ValueError("Input DataFrames for fig3 must not be empty")
    merged = per_script_df.merge(
        overall_df[["Run Key", "3-Way Flip Rate"]], on="Run Key", how="left"
    )
    df = _sort_by_run_key(merged)

    cols = ["Flip Dev vs Rom", "Flip Dev vs CM", "Flip Rom vs CM", "3-Way Flip Rate"]
    col_labels = [
        "Dev vs. Rom",
        "Dev vs. Code-Mixed",
        "Rom vs. Code-Mixed",
        "Overall 3-Way Flip",
    ]
    mat = df[cols].to_numpy(dtype=np.float64) * 100.0
    annot = np.vectorize(lambda v: f"{v:.2f}%")(mat)
    y_labels = [_format_model_label(m, k) for m, k in zip(df["Model"], df["Run Key"])]

    fig, ax = plt.subplots(figsize=(9.5, max(6.0, 0.48 * len(df) + 1.4)))
    sns.heatmap(
        mat,
        annot=annot,
        fmt="",
        cmap="YlOrRd",
        vmin=0.0,
        vmax=max(65.0, float(np.nanmax(mat))),
        linewidths=0.6,
        linecolor="white",
        xticklabels=col_labels,
        yticklabels=y_labels,
        cbar_kws={"label": "Flip Rate (%) — Lower is Better"},
        ax=ax,
    )

    # Vertical separator before Overall 3-Way Flip column
    ax.axvline(3.0, color="#222222", linewidth=1.8)
    ax.set_title(f"Cross-Script Pairwise & 3-Way Flip Rates Across All {len(df)} Models")
    ax.set_xlabel("Comparison Pair / Overall")
    ax.set_ylabel("")

    for tick, key in zip(ax.get_yticklabels(), df["Run Key"]):
        tier = _tier_of(key)
        if tier != "Baseline":
            tick.set_fontweight("bold")
        tick.set_color("#1A1A1A" if tier == "Baseline" else TIER_COLORS[tier])

    fig.savefig(out_path, dpi=dpi, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return out_path


def plot_fig4_test_confusion_matrices(
    res_dir: Path, out_path: Path, dpi: int = 300
) -> Path:
    n_models = len(CONFUSION_MATRIX_MODELS)
    fig, axes = plt.subplots(1, n_models, figsize=(4.1 * n_models + 0.8, 4.2))
    if n_models == 1:
        axes = [axes]

    short_labels = ["Neg", "Neu", "Pos"]
    cbar_ax = fig.add_axes([0.92, 0.18, 0.015, 0.66])
    n_samples: int | None = None

    for i, (run_key, title) in enumerate(CONFUSION_MATRIX_MODELS):
        cm_path = _find_confusion_matrix_path(res_dir, run_key)
        cm, _ = _load_confusion_matrix(cm_path)
        if n_samples is None:
            n_samples = int(cm.sum())
        row_sums = cm.sum(axis=1, keepdims=True)
        cm_norm = np.divide(cm, row_sums, out=np.zeros_like(cm), where=row_sums > 0)

        annot = np.empty_like(cm, dtype=object)
        for r in range(cm.shape[0]):
            for c in range(cm.shape[1]):
                annot[r, c] = f"{cm_norm[r, c]:.1%}\n({int(cm[r, c])})"

        sns.heatmap(
            cm_norm,
            annot=annot,
            fmt="",
            cmap="Blues",
            vmin=0.0,
            vmax=0.90,
            square=True,
            cbar=(i == n_models - 1),
            cbar_ax=cbar_ax if i == n_models - 1 else None,
            cbar_kws={"label": "Row-Normalized Recall"} if i == n_models - 1 else None,
            xticklabels=short_labels,
            yticklabels=short_labels if i == 0 else False,
            linewidths=0.5,
            linecolor="white",
            ax=axes[i],
        )
        axes[i].set_title(title, pad=8)
        axes[i].set_xlabel("Predicted")
        if i == 0:
            axes[i].set_ylabel("True Label")
        else:
            axes[i].set_ylabel("")

    n_str = f" (n = {n_samples:,})" if n_samples is not None else ""
    fig.suptitle(f"Normalized Test Set Confusion Matrices{n_str}", y=1.03)
    fig.subplots_adjust(wspace=0.10, right=0.90)
    fig.savefig(out_path, dpi=dpi, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return out_path


def plot_fig5_disaggregated_by_source(
    disagg_df: pd.DataFrame, out_path: Path, dpi: int = 300
) -> Path:
    if disagg_df.empty:
        raise ValueError("test_disaggregated_by_source.csv is empty")
    df = _sort_by_run_key(disagg_df)
    n = len(df)

    f1_cols = [
        "nepsee_ Macro-F1",
        "code_mixed_ Macro-F1",
        "romanized_ Macro-F1",
        "romanized_dev_ Macro-F1",
    ]
    col_labels = [
        f"Nepali Dev\n(nepsee, n={int(df['nepsee_ N'].iloc[0])})",
        f"Code-Mixed\n(n={int(df['code_mixed_ N'].iloc[0])})",
        f"Romanized\n(n={int(df['romanized_ N'].iloc[0])})",
        f"Romanized->Dev\n(n={int(df['romanized_dev_ N'].iloc[0])})",
    ]
    mat = df[f1_cols].to_numpy(dtype=np.float64)
    y_labels = [_format_model_label(m, k) for m, k in zip(df["Model"], df["Run Key"])]

    fig, (ax_heat, ax_bar) = plt.subplots(
        1, 2, figsize=(14.0, max(6.0, 0.48 * n + 1.5)),
        gridspec_kw={"width_ratios": [1.35, 1.0], "wspace": 0.14},
    )

    sns.heatmap(
        mat,
        annot=True,
        fmt=".3f",
        cmap="YlGnBu",
        vmin=0.45,
        vmax=0.90,
        linewidths=0.5,
        linecolor="white",
        xticklabels=col_labels,
        yticklabels=y_labels,
        cbar_kws={"label": "Macro-F1"},
        ax=ax_heat,
    )
    ax_heat.set_title("Disaggregated Test Macro-F1 by Source")
    for tick, key in zip(ax_heat.get_yticklabels(), df["Run Key"]):
        tier = _tier_of(key)
        if tier != "Baseline":
            tick.set_fontweight("bold")
        tick.set_color("#1A1A1A" if tier == "Baseline" else TIER_COLORS[tier])

    # Align barh top-to-bottom with heatmap rows
    y_pos = np.arange(n)[::-1]
    colors = [TIER_COLORS[_tier_of(k)] for k in df["Run Key"]]
    bars = ax_bar.barh(
        y_pos, df["RomPair Flip Rate"] * 100.0, height=0.62, color=colors, alpha=0.9
    )
    for bar in bars:
        w = bar.get_width()
        ax_bar.text(
            w + 0.8,
            bar.get_y() + bar.get_height() / 2,
            f"{w:.2f}%",
            va="center",
            ha="left",
            fontsize=8.2,
        )

    ax_bar.set_yticks(y_pos)
    ax_bar.set_yticklabels([])
    ax_bar.set_ylim(-0.5, n - 0.5)
    max_pair_flip = float((df["RomPair Flip Rate"] * 100.0).max()) if n > 0 else 50.0
    ax_bar.set_xlim(0.0, max(58.0, max_pair_flip + 10.0))
    ax_bar.set_xlabel("Flip Rate (%) — Lower is Better")
    pair_n = int(df["RomPair N"].iloc[0]) if n > 0 else 148
    ax_bar.set_title(f"merged_romanized_pair Flip Rate (n={pair_n} pairs)")
    ax_bar.grid(axis="x", linestyle="--", alpha=0.35)
    ax_bar.grid(axis="y", visible=False)

    fig.suptitle("Test Set Disaggregation by Data Source & Parallel Romanized-Devanagari Pairs", y=1.01)
    fig.savefig(out_path, dpi=dpi, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return out_path


def plot_fig6_significance_bootstrap_ci(
    sig_df: pd.DataFrame, out_path: Path, dpi: int = 300
) -> Path:
    muril_df = sig_df[sig_df["Baseline Key"] == "muril"].copy()
    if muril_df.empty:
        raise ValueError("No rows with Baseline Key == 'muril' found in significance_tests.csv")

    acc_df = _sort_by_run_key(muril_df[muril_df["Metric"] == "test_accuracy"]).iloc[::-1].reset_index(drop=True)
    f1_raw = muril_df[muril_df["Metric"] == "test_macro_f1"].set_index("Run Key")
    f1_df = f1_raw.reindex(acc_df["Run Key"]).reset_index()
    if acc_df.empty or f1_df["Diff (Model - Base)"].isna().any():
        raise ValueError("Missing matching test_accuracy / test_macro_f1 rows for Baseline Key == 'muril'")

    n = len(acc_df)
    y = np.arange(n)

    fig, (ax_acc, ax_f1) = plt.subplots(
        1, 2, figsize=(13.5, max(5.2, 0.58 * n + 1.4)), sharey=True,
        gridspec_kw={"wspace": 0.10},
    )

    for ax, sub_df, title in [
        (ax_acc, acc_df, "Test Accuracy Difference vs. Base MuRIL"),
        (ax_f1, f1_df, "Test Macro-F1 Difference vs. Base MuRIL"),
    ]:
        ax.axvline(0.0, color="#444444", linestyle="--", linewidth=1.2, zorder=1)
        diffs = sub_df["Diff (Model - Base)"].to_numpy(dtype=np.float64)
        lows = sub_df["Bootstrap 95% CI Low"].to_numpy(dtype=np.float64)
        highs = sub_df["Bootstrap 95% CI High"].to_numpy(dtype=np.float64)
        sigs = sub_df["Bootstrap Sig (95%)"].astype(str).str.lower() == "true"

        for idx in range(n):
            diff = diffs[idx]
            err_low = max(0.0, diff - lows[idx])
            err_high = max(0.0, highs[idx] - diff)
            is_sig = bool(sigs.iloc[idx])
            if is_sig and diff > 0:
                color = "#1B9E77"
            elif is_sig and diff < 0:
                color = "#D95F02"
            else:
                color = "#5C768D"

            ax.errorbar(
                diff,
                y[idx],
                xerr=[[err_low], [err_high]],
                fmt="o" if is_sig else "s",
                color=color,
                ecolor=color,
                elinewidth=2.0,
                capsize=4,
                markersize=7,
                markerfacecolor=color if is_sig else "white",
                markeredgewidth=1.8,
                zorder=3,
            )
            star = " *" if is_sig else ""
            ax.text(
                diff,
                y[idx] + 0.24,
                f"{diff:+.3f} [{lows[idx]:+.3f}, {highs[idx]:+.3f}]{star}",
                ha="center",
                va="bottom",
                fontsize=7.6,
                color="#222222",
                bbox={"facecolor": "white", "edgecolor": "none", "pad": 1.0, "alpha": 0.85},
                zorder=4,
            )

        pad = 0.025
        min_x = float(np.min(lows)) - pad
        max_x = float(np.max(highs)) + pad
        ax.set_xlim(min_x, max_x)
        ax.set_ylim(-0.6, n - 0.2)
        ax.set_xlabel("Score Difference (Model − Base MuRIL) with 95% Bootstrap CI")
        ax.set_title(title)
        ax.grid(axis="x", linestyle="--", alpha=0.35)
        ax.grid(axis="y", linestyle=":", alpha=0.25)

    labels = [_format_model_label(m, k) for m, k in zip(acc_df["Model"], acc_df["Run Key"])]
    ax_acc.set_yticks(y)
    ax_acc.set_yticklabels(labels)

    legend_handles = [
        plt.Line2D([0], [0], marker="o", color="#1B9E77", lw=2, markersize=7, label="Significant Gain (95% CI > 0)"),
        plt.Line2D([0], [0], marker="o", color="#D95F02", lw=2, markersize=7, label="Significant Drop (95% CI < 0)"),
        plt.Line2D([0], [0], marker="s", color="#5C768D", markerfacecolor="white", markeredgewidth=1.8, lw=2, markersize=7, label="Not Statistically Significant"),
    ]
    fig.legend(
        handles=legend_handles,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.99),
        ncol=3,
        frameon=True,
        facecolor="white",
        edgecolor="#DDDDDD",
    )
    fig.suptitle(
        "Paired Bootstrap Significance vs. Base MuRIL (95% CI, n = 1,637)",
        y=1.06,
    )
    fig.savefig(out_path, dpi=dpi, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return out_path


def generate_all_figures(
    *,
    root: Path = ROOT,
    results_dir: Path | None = None,
    out_dir: Path | None = None,
    dpi: int = 300,
) -> dict[str, Path]:
    _configure_style()
    res_dir = results_dir or (root / "results")
    cmp_dir = res_dir / "comparison"
    fig_dir = out_dir or (res_dir / "figures" / "comparison")
    fig_dir.mkdir(parents=True, exist_ok=True)

    overall_df = pd.read_csv(cmp_dir / "model_comparison_overall.csv")
    per_script_df = pd.read_csv(cmp_dir / "model_comparison_per_script.csv")
    disagg_df = pd.read_csv(cmp_dir / "test_disaggregated_by_source.csv")
    sig_df = pd.read_csv(cmp_dir / "significance_tests.csv")

    paths = {
        "fig1": plot_fig1_overall_f1_vs_consistency(
            overall_df, fig_dir / "fig1_overall_f1_vs_consistency.png", dpi=dpi
        ),
        "fig2": plot_fig2_triplet_f1_by_script(
            per_script_df, fig_dir / "fig2_triplet_f1_by_script.png", dpi=dpi
        ),
        "fig3": plot_fig3_pairwise_flip_rates(
            overall_df, per_script_df, fig_dir / "fig3_pairwise_flip_rates.png", dpi=dpi
        ),
        "fig4": plot_fig4_test_confusion_matrices(
            res_dir, fig_dir / "fig4_test_confusion_matrices.png", dpi=dpi
        ),
        "fig5": plot_fig5_disaggregated_by_source(
            disagg_df, fig_dir / "fig5_disaggregated_by_source.png", dpi=dpi
        ),
        "fig6": plot_fig6_significance_bootstrap_ci(
            sig_df, fig_dir / "fig6_significance_bootstrap_ci.png", dpi=dpi
        ),
    }
    return paths


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate 300 DPI publication-ready paper figures in results/figures/comparison/."
    )
    parser.add_argument(
        "--results-dir",
        type=Path,
        default=ROOT / "results",
        help="Root results directory (default: results/).",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=ROOT / "results/figures/comparison",
        help="Output directory for figures (default: results/figures/comparison/).",
    )
    parser.add_argument(
        "--dpi",
        type=int,
        default=300,
        help="Output image DPI (default: 300).",
    )
    args = parser.parse_args(argv)
    if args.dpi < 72:
        parser.error("--dpi must be >= 72")
    return args


def main() -> None:
    args = parse_args()
    paths = generate_all_figures(
        root=ROOT,
        results_dir=args.results_dir,
        out_dir=args.out_dir,
        dpi=args.dpi,
    )
    print("Generated paper figures:")
    for key, path in paths.items():
        print(f"  - {key}: {path}")


if __name__ == "__main__":
    main()
