"""Generate the Week 1 exploratory data analysis figures and summary."""

from __future__ import annotations

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

from src.config import (
    EDA_SUMMARY_PATH,
    FAILURE_MODES,
    FIGURES_DIR,
    RAW_SENSOR_FEATURES,
    TARGET,
)

sns.set_theme(style="whitegrid", context="notebook")


def _save(fig: plt.Figure, name: str) -> str:
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    path = FIGURES_DIR / name
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)
    return f"reports/figures/{name}"


def run_eda(df: pd.DataFrame) -> dict:
    """Create EDA figures and return a JSON-serialisable summary."""
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    figures: list[str] = []

    # 1. Class balance
    counts = df[TARGET].value_counts().sort_index()
    fig, ax = plt.subplots(figsize=(5, 4))
    bars = ax.bar(["Healthy (0)", "Failure (1)"], counts.values, color=["#22c55e", "#ef4444"])
    ax.set_ylabel("Readings")
    ax.set_title("Class balance — AI4I 2020")
    for bar, value in zip(bars, counts.values, strict=True):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            value + 80,
            f"{value:,}\n({value / len(df):.2%})",
            ha="center",
            va="bottom",
            fontsize=9,
        )
    ax.set_ylim(0, counts.max() * 1.18)
    figures.append(_save(fig, "01_class_balance.png"))

    # 2. Sensor distributions by failure status
    fig, axes = plt.subplots(2, 3, figsize=(14, 7))
    axes = axes.ravel()
    for ax, column in zip(axes, RAW_SENSOR_FEATURES, strict=False):
        sns.histplot(
            data=df,
            x=column,
            hue=TARGET,
            bins=40,
            stat="density",
            common_norm=False,
            palette={0: "#22c55e", 1: "#ef4444"},
            alpha=0.55,
            ax=ax,
            legend=False,
        )
        ax.set_title(column, fontsize=10)
        ax.set_xlabel("")
    axes[-1].axis("off")
    fig.suptitle("Sensor distributions by failure status", fontsize=13)
    figures.append(_save(fig, "02_sensor_distributions.png"))

    # 3. Correlation heatmap
    corr_columns = [*RAW_SENSOR_FEATURES, TARGET, *FAILURE_MODES]
    corr = df[corr_columns].corr(numeric_only=True)
    fig, ax = plt.subplots(figsize=(9, 7))
    sns.heatmap(
        corr,
        annot=True,
        fmt=".2f",
        cmap="vlag",
        center=0,
        square=True,
        cbar_kws={"shrink": 0.75},
        ax=ax,
    )
    ax.set_title("Correlation matrix — sensors, target and failure modes")
    figures.append(_save(fig, "03_correlation_heatmap.png"))

    # 4. Failure mode counts
    mode_counts = df[FAILURE_MODES].sum().sort_values(ascending=True)
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.barh(mode_counts.index, mode_counts.values, color="#f59e0b")
    ax.set_xlabel("Readings")
    ax.set_title("Failure mode counts (modes can co-occur)")
    for i, value in enumerate(mode_counts.values):
        ax.text(value + 1, i, str(int(value)), va="center", fontsize=9)
    figures.append(_save(fig, "04_failure_modes.png"))

    # 5. Machine type distribution
    type_counts = df["Type"].value_counts().reindex(["L", "M", "H"])
    fig, ax = plt.subplots(figsize=(5, 4))
    ax.bar(type_counts.index, type_counts.values, color="#6366f1")
    ax.set_xlabel("Machine type")
    ax.set_ylabel("Readings")
    ax.set_title("Machine type distribution")
    for i, value in enumerate(type_counts.values):
        ax.text(i, value + 60, f"{value:,}", ha="center", fontsize=9)
    figures.append(_save(fig, "05_machine_types.png"))

    # 6. Bivariate: sensor readings split by failure status
    fig, axes = plt.subplots(2, 3, figsize=(14, 7))
    axes = axes.ravel()
    for ax, column in zip(axes, RAW_SENSOR_FEATURES, strict=False):
        sns.boxplot(
            data=df,
            x=TARGET,
            y=column,
            hue=TARGET,
            palette={0: "#22c55e", 1: "#ef4444"},
            legend=False,
            showfliers=False,
            ax=ax,
        )
        ax.set_xticks([0, 1], ["Healthy", "Failure"])
        ax.set_xlabel("")
        ax.set_title(column, fontsize=10)
    axes[-1].axis("off")
    fig.suptitle("Sensor readings by failure status (bivariate)", fontsize=13)
    figures.append(_save(fig, "17_sensor_by_failure.png"))

    # 7. Bivariate: failure rate by machine type
    rate = df.groupby("Type", observed=True)[TARGET].agg(["mean", "count"]).reindex(
        ["L", "M", "H"]
    )
    fig, ax = plt.subplots(figsize=(6, 4))
    bars = ax.bar(rate.index, rate["mean"] * 100, color="#6366f1")
    ax.set_xlabel("Machine type")
    ax.set_ylabel("Failure rate (%)")
    ax.set_title("Failure rate by machine type")
    for bar, (_, row) in zip(bars, rate.iterrows(), strict=True):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 0.12,
            f"{row['mean']:.2%}\n(n={int(row['count']):,})",
            ha="center",
            fontsize=9,
        )
    ax.set_ylim(0, rate["mean"].max() * 100 * 1.25)
    figures.append(_save(fig, "18_failure_rate_by_type.png"))

    # 8. Multivariate: standardised sensor profile per failure mode
    z = (df[RAW_SENSOR_FEATURES] - df[RAW_SENSOR_FEATURES].mean()) / df[
        RAW_SENSOR_FEATURES
    ].std()
    profile = pd.DataFrame(
        {
            mode: z[df[mode].astype(bool)].mean()
            for mode in FAILURE_MODES
            if df[mode].astype(bool).any()
        }
    )
    fig, ax = plt.subplots(figsize=(8, 5))
    sns.heatmap(
        profile,
        annot=True,
        fmt=".2f",
        cmap="vlag",
        center=0,
        cbar_kws={"label": "mean z-score versus fleet", "shrink": 0.8},
        ax=ax,
    )
    ax.set_title("Standardised sensor profile by failure mode (multivariate)")
    ax.set_xlabel("Failure mode")
    ax.set_ylabel("")
    figures.append(_save(fig, "19_sensor_profile_by_mode.png"))

    summary = {
        "rows": int(len(df)),
        "failure_count": int(df[TARGET].sum()),
        "failure_rate": round(float(df[TARGET].mean()), 4),
        "class_ratio": f"1:{int((df[TARGET] == 0).sum() / max(1, df[TARGET].sum()))}",
        "machine_type_counts": {k: int(v) for k, v in type_counts.items()},
        "failure_mode_counts": {m: int(df[m].sum()) for m in FAILURE_MODES},
        "correlation_with_target": {
            column: round(float(df[column].corr(df[TARGET])), 4)
            for column in RAW_SENSOR_FEATURES
        },
        "sensor_summary": {
            column: {
                "min": float(df[column].min()),
                "max": float(df[column].max()),
                "mean": round(float(df[column].mean()), 2),
                "std": round(float(df[column].std()), 2),
            }
            for column in RAW_SENSOR_FEATURES
        },
        "figures": figures,
        "notes": [
            "Failure prevalence is 3.39%, so accuracy is misleading; use PR-AUC and recall.",
            "AI4I has no timestamp; distributions are across independent readings.",
            "Failure modes can co-occur, so per-mode counts do not sum to the failure count.",
        ],
    }
    EDA_SUMMARY_PATH.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary
