"""
generate_comparison.py — Generate comparison CSV table and bar-chart plot
from saved evaluation results.

Reads results/all_results.json and produces:
  - results/comparison.csv    (Accuracy, Precision, Recall, F1, FNR, FPR per model)
  - results/comparison.png    (Grouped bar chart: Precision, Recall, F1, Accuracy)

Usage:
    python generate_comparison.py
    python generate_comparison.py --augmented_only   # filter to augmented test results
"""

import os
import sys
import json
import argparse
import csv

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from config.config import RESULTS_DIR


import matplotlib
matplotlib.use("Agg")  
import matplotlib.pyplot as plt

CSV_METRICS = [
    ("Accuracy",           "accuracy"),
    ("Precision (Overall)", "overall_precision"),
    ("Recall (Overall)",    "overall_recall"),
    ("F1 (Overall)",        "overall_f1"),
    ("FNR (Overall)",       "overall_fnr"),
    ("FPR (Overall)",       "fpr"),
    ("Precision (Name)",    "name_precision"),
    ("Recall (Name)",       "name_recall"),
    ("F1 (Name)",           "name_f1"),
    ("FNR (Name)",          "name_fnr"),
    ("FPR (Name)",          "name_fpr"),
    ("Precision (Email)",   "email_precision"),
    ("Recall (Email)",      "email_recall"),
    ("F1 (Email)",          "email_f1"),
    ("FNR (Email)",         "email_fnr"),
    ("FPR (Email)",         "email_fpr"),
]

PLOT_METRICS = [
    ("Precision", "overall_precision"),
    ("Recall",    "overall_recall"),
    ("F1",        "overall_f1"),
    ("Accuracy",  "accuracy"),
]


def load_results():
    """Load the combined results JSON."""
    results_path = os.path.join(RESULTS_DIR, "all_results.json")
    if not os.path.exists(results_path):
        print(f"Results file not found: {results_path}")
        print("Run evaluation first (python main.py --eval_only)")
        sys.exit(1)
    with open(results_path) as f:
        return json.load(f)


def generate_csv(all_results, output_path):
    """Write comparison CSV with models as columns, metrics as rows."""
    models = list(all_results.keys())

    with open(output_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)

        writer.writerow(["Metric"] + models)

        for display_name, key in CSV_METRICS:
            row = [display_name]
            for model in models:
                val = all_results[model].get(key, 0.0)
                row.append(f"{val:.4f}")
            writer.writerow(row)

    print(f"  CSV saved → {output_path}")


def generate_plot(all_results, output_path):
    """Generate 4-panel subplot: one panel per metric, 3 model bars each."""

    models = list(all_results.keys())
    metric_labels = [m[0] for m in PLOT_METRICS]
    metric_keys   = [m[1] for m in PLOT_METRICS]

    short_names = []
    for m in models:
        name = m.replace("Qwen2.5-1.5B-ZeroShot-", "Qwen-ZS-")
        name = name.replace("Qwen2.5-1.5B-Instruct_ZeroShot-", "Qwen-ZS-")
        short_names.append(name)

    bar_colors = ["#E67E22", "#2980B9", "#95A5A6"]
    # Extend if more than 3 models
    while len(bar_colors) < len(models):
        bar_colors.append("#BDC3C7")

    fig, axes = plt.subplots(1, 4, figsize=(16, 5), sharey=True)
    fig.suptitle("PII Masking — Model Comparison", fontsize=14, fontweight="bold", y=1.02)

    for ax, (label, key) in zip(axes, zip(metric_labels, metric_keys)):
        values = [all_results[m].get(key, 0.0) for m in models]
        x_pos  = list(range(len(models)))

        bars = ax.bar(x_pos, values, color=bar_colors[:len(models)],
                       edgecolor="white", linewidth=0.8, width=0.6)

        for bar, val in zip(bars, values):
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.01,
                    f"{val:.4f}", ha="center", va="bottom", fontsize=8, fontweight="bold")

        ax.set_title(label, fontsize=12, fontweight="bold", pad=8)
        ax.set_xticks(x_pos)
        ax.set_xticklabels(short_names, rotation=30, ha="right", fontsize=8)
        ax.set_ylim(0, 1.12)
        ax.grid(axis="y", alpha=0.2, linestyle="--")
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    axes[0].set_ylabel("Score", fontsize=11, fontweight="bold")

    plt.tight_layout()
    fig.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"  Plot saved → {output_path}")


def main():
    parser = argparse.ArgumentParser(description="Generate comparison CSV and plot")
    parser.add_argument("--augmented_only", action="store_true",
                        help="Only include augmented test results")
    parser.add_argument("--official_only", action="store_true",
                        help="Only include official test results")
    args = parser.parse_args()

    print("\nLoading results...")
    all_results = load_results()

    if args.augmented_only:
        all_results = {k: v for k, v in all_results.items() if "Augmented" in k}
    elif args.official_only:
        all_results = {k: v for k, v in all_results.items() if "Official" in k}

    if not all_results:
        print("No matching results found.")
        return

    print(f"  Models: {list(all_results.keys())}")

    os.makedirs(RESULTS_DIR, exist_ok=True)

    csv_path = os.path.join(RESULTS_DIR, "comparison.csv")
    generate_csv(all_results, csv_path)

    DISPLAY_MAP = {
        "DeBERTa-Augmented": "DeBERTa",
        "BERT-Augmented": "BERT",
        "Qwen2.5-1.5B-ZeroShot-Augmented": "Qwen",
    }
    plot_results = {}
    for orig_key, short_name in DISPLAY_MAP.items():
        if orig_key in all_results:
            plot_results[short_name] = all_results[orig_key]

    if not plot_results:
        print("  No augmented model results for plot — skipping plot.")
    else:
        plot_path = os.path.join(RESULTS_DIR, "comparison.png")
        generate_plot(plot_results, plot_path)

    print("\nDone.")


if __name__ == "__main__":
    main()
