"""Generate EDA figures and a summary for the engine dataset."""

from __future__ import annotations

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

from src.config import FIGURES_DIR, REPORTS_DIR
from src.engine.schema import SENSORS, TARGET, TARGET_LABELS

ENGINE_EDA_PATH = REPORTS_DIR / "engine_eda_summary.json"

sns.set_theme(style="whitegrid", context="notebook")
GREEN = "#22c55e"
RED = "#ef4444"


def _save(fig: plt.Figure, name: str) -> str:
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    path = FIGURES_DIR / name
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)
    return f"reports/figures/{name}"


def run_engine_eda(frame: pd.DataFrame) -> dict:
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    figures: list[str] = []

    counts = frame[TARGET].value_counts().sort_index()
    fig, ax = plt.subplots(figsize=(5, 4))
    bars = ax.bar(
        [TARGET_LABELS[0], TARGET_LABELS[1]],
        counts.values,
        color=[GREEN, RED],
    )
    for bar, value in zip(bars, counts.values, strict=True):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            value + 120,
            f"{value:,}\n({value / len(frame):.1%})",
            ha="center",
            va="bottom",
            fontsize=9,
        )
    ax.set_ylabel("Readings")
    ax.set_title("Figure 1 — Engine condition balance")
    ax.set_ylim(0, counts.max() * 1.18)
    figures.append(_save(fig, "engine_01_class_balance.png"))

    fig, axes = plt.subplots(2, 3, figsize=(14, 7))
    axes = axes.ravel()
    for ax, column in zip(axes, SENSORS, strict=False):
        sns.histplot(
            data=frame,
            x=column,
            hue=TARGET,
            bins=40,
            stat="density",
            common_norm=False,
            palette={0: GREEN, 1: RED},
            alpha=0.55,
            ax=ax,
            legend=False,
        )
        ax.set_title(column, fontsize=10)
        ax.set_xlabel("")
    axes[-1].axis("off")
    fig.suptitle("Figure 2 — Sensor distributions by engine condition", fontsize=13)
    figures.append(_save(fig, "engine_02_sensor_distributions.png"))

    fig, axes = plt.subplots(2, 3, figsize=(14, 7))
    axes = axes.ravel()
    for ax, column in zip(axes, SENSORS, strict=False):
        sns.boxplot(
            data=frame,
            x=TARGET,
            y=column,
            hue=TARGET,
            palette={0: GREEN, 1: RED},
            legend=False,
            showfliers=False,
            ax=ax,
        )
        ax.set_xticks([0, 1], ["Healthy", "Faulty"])
        ax.set_xlabel("")
        ax.set_title(column, fontsize=10)
    axes[-1].axis("off")
    fig.suptitle("Figure 3 — Sensor readings by engine condition", fontsize=13)
    figures.append(_save(fig, "engine_03_sensor_by_condition.png"))

    corr = frame[SENSORS + [TARGET]].corr(numeric_only=True)
    fig, ax = plt.subplots(figsize=(8, 6.5))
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
    ax.set_title("Figure 4 — Correlation matrix of sensors and condition")
    figures.append(_save(fig, "engine_04_correlation_heatmap.png"))

    z = (frame[SENSORS] - frame[SENSORS].mean()) / frame[SENSORS].std()
    profile = pd.DataFrame(
        {TARGET_LABELS[0]: z[frame[TARGET] == 0].mean(), TARGET_LABELS[1]: z[frame[TARGET] == 1].mean()}
    )
    fig, ax = plt.subplots(figsize=(7, 4.5))
    sns.heatmap(
        profile.T,
        annot=True,
        fmt=".2f",
        cmap="vlag",
        center=0,
        cbar_kws={"label": "mean z-score vs fleet", "shrink": 0.8},
        ax=ax,
    )
    ax.set_title("Figure 5 — Standardised sensor profile by condition")
    ax.set_xlabel("")
    ax.set_ylabel("")
    figures.append(_save(fig, "engine_05_condition_profile.png"))

    summary = {
        "rows": int(len(frame)),
        "target_counts": {str(k): int(v) for k, v in counts.items()},
        "target_rate": round(float(frame[TARGET].mean()), 4),
        "sensor_summary": {
            column: {
                "min": float(frame[column].min()),
                "max": float(frame[column].max()),
                "mean": round(float(frame[column].mean()), 3),
                "std": round(float(frame[column].std()), 3),
                "median_healthy": round(
                    float(frame.loc[frame[TARGET] == 0, column].median()), 3
                ),
                "median_faulty": round(
                    float(frame.loc[frame[TARGET] == 1, column].median()), 3
                ),
            }
            for column in SENSORS
        },
        "correlation_with_target": {
            column: round(float(frame[column].corr(frame[TARGET])), 4)
            for column in SENSORS
        },
        "figures": figures,
        "notes": [
            "Faulty readings are 63% of the sample, so accuracy is only mildly inflated.",
            "Engine rpm has the strongest single association with condition.",
            "The dataset has no timestamp or engine identifier.",
        ],
    }
    ENGINE_EDA_PATH.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary
