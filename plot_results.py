"""Generate charts from autoresearch experiment results."""

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np
from pathlib import Path


def load_results():
    lines = Path("results.tsv").read_text().strip().split("\n")
    header = lines[0].split("\t")
    rows = []
    for line in lines[1:]:
        fields = line.split("\t")
        if len(fields) >= len(header):
            rows.append(dict(zip(header, fields)))
    return rows


def plot_auc_progression(results):
    """Chart 1: AUC across all experiments, colored by status."""
    fig, ax = plt.subplots(figsize=(10, 5))

    exp_nums = []
    aucs = []
    colors = []
    for r in results:
        auc = float(r["val_auc"])
        if auc == 0.0:
            auc = None
        exp_nums.append(int(r["experiment_num"]))
        aucs.append(auc)
        status = r["status"]
        if status == "KEPT":
            colors.append("#2ecc71")
        elif status == "CRASH":
            colors.append("#e74c3c")
        else:
            colors.append("#95a5a6")

    for i, (x, y, c) in enumerate(zip(exp_nums, aucs, colors)):
        if y is not None:
            ax.bar(x, y, color=c, width=0.6, edgecolor="white")
            ax.text(x, y + 0.001, f"{y:.4f}", ha="center", va="bottom", fontsize=8)
        else:
            ax.bar(x, 0.85, color=c, width=0.6, edgecolor="white", alpha=0.3)
            ax.text(x, 0.855, "CRASH", ha="center", va="bottom", fontsize=7, color="#e74c3c")

    # Best line
    best_aucs = [float(r["val_auc"]) for r in results if r["status"] == "KEPT"]
    running_best = []
    current_best = 0
    for r in results:
        if r["status"] == "KEPT":
            current_best = max(current_best, float(r["val_auc"]))
        running_best.append(current_best)
    ax.plot(exp_nums, running_best, color="#e67e22", linewidth=2, linestyle="--", label="Best so far")

    kept_patch = mpatches.Patch(color="#2ecc71", label="KEPT")
    disc_patch = mpatches.Patch(color="#95a5a6", label="DISCARDED")
    crash_patch = mpatches.Patch(color="#e74c3c", label="CRASH")
    ax.legend(handles=[kept_patch, disc_patch, crash_patch], loc="lower right")

    ax.set_xlabel("Experiment #")
    ax.set_ylabel("val_auc")
    ax.set_title("Autoresearch: AUC Progression Across 10 Experiments")
    ax.set_xticks(exp_nums)
    ax.set_ylim(0.87, 0.96)
    ax.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    fig.savefig("charts/01_auc_progression.png", dpi=150)
    plt.close()
    print("Saved charts/01_auc_progression.png")


def plot_best_auc_over_time(results):
    """Chart 2: Best AUC over time (cumulative best)."""
    fig, ax = plt.subplots(figsize=(10, 5))

    kept = [r for r in results if r["status"] == "KEPT"]
    exp_nums = [int(r["experiment_num"]) for r in kept]
    aucs = [float(r["val_auc"]) for r in kept]
    descriptions = [r["description"][:40] for r in kept]

    ax.plot(exp_nums, aucs, marker="o", color="#2ecc71", linewidth=2, markersize=8)
    for x, y, desc in zip(exp_nums, aucs, descriptions):
        ax.annotate(desc, (x, y), textcoords="offset points", xytext=(10, 5),
                    fontsize=7, ha="left", alpha=0.8)

    # Baseline reference
    ax.axhline(y=0.888954, color="#e74c3c", linestyle=":", alpha=0.5, label="Baseline (0.8890)")
    ax.axhline(y=aucs[-1], color="#2ecc71", linestyle=":", alpha=0.5, label=f"Final best ({aucs[-1]:.4f})")

    ax.set_xlabel("Experiment #")
    ax.set_ylabel("val_auc")
    ax.set_title("Autoresearch: Cumulative Improvement (Kept Experiments Only)")
    ax.legend()
    ax.grid(alpha=0.3)
    ax.set_ylim(0.88, 0.96)
    plt.tight_layout()
    fig.savefig("charts/02_cumulative_improvement.png", dpi=150)
    plt.close()
    print("Saved charts/02_cumulative_improvement.png")


def plot_experiment_summary(results):
    """Chart 3: Summary statistics."""
    fig, axes = plt.subplots(1, 3, figsize=(14, 4))

    # Pie: kept vs discarded vs crash
    statuses = [r["status"] for r in results]
    counts = {"KEPT": statuses.count("KEPT"), "DISCARDED": statuses.count("DISCARDED"), "CRASH": statuses.count("CRASH")}
    colors_pie = ["#2ecc71", "#95a5a6", "#e74c3c"]
    labels = [f"{k}\n({v})" for k, v in counts.items()]
    axes[0].pie(counts.values(), labels=labels, colors=colors_pie, autopct="%1.0f%%", startangle=90)
    axes[0].set_title("Experiment Outcomes")

    # Bar: model types tried
    model_types = {}
    for r in results:
        mt = r["model_type"]
        if mt not in model_types:
            model_types[mt] = {"tried": 0, "kept": 0}
        model_types[mt]["tried"] += 1
        if r["status"] == "KEPT":
            model_types[mt]["kept"] += 1

    x_pos = range(len(model_types))
    axes[1].bar(x_pos, [v["tried"] for v in model_types.values()], color="#3498db", alpha=0.6, label="Tried")
    axes[1].bar(x_pos, [v["kept"] for v in model_types.values()], color="#2ecc71", label="Kept")
    axes[1].set_xticks(x_pos)
    axes[1].set_xticklabels([k[:15] for k in model_types.keys()], rotation=30, ha="right", fontsize=8)
    axes[1].set_title("Models Tried vs Kept")
    axes[1].legend(fontsize=8)

    # Text: summary stats
    kept_results = [r for r in results if r["status"] == "KEPT"]
    baseline = 0.888954
    best = max(float(r["val_auc"]) for r in kept_results)
    improvement = best - baseline

    summary_text = (
        f"Total Experiments: {len(results)}\n"
        f"Kept: {len(kept_results)} ({len(kept_results)/len(results)*100:.0f}%)\n"
        f"Discarded: {counts['DISCARDED']}\n"
        f"Crashed: {counts['CRASH']}\n\n"
        f"Baseline AUC: {baseline:.6f}\n"
        f"Final Best AUC: {best:.6f}\n"
        f"Improvement: +{improvement:.6f}\n"
        f"Relative Gain: +{improvement/baseline*100:.1f}%"
    )
    axes[2].text(0.1, 0.5, summary_text, transform=axes[2].transAxes,
                 fontsize=11, verticalalignment="center", fontfamily="monospace",
                 bbox=dict(boxstyle="round", facecolor="#ecf0f1", alpha=0.8))
    axes[2].axis("off")
    axes[2].set_title("Summary")

    plt.suptitle("Autoresearch: 10 Experiments on Titanic Dataset", fontsize=13, fontweight="bold")
    plt.tight_layout()
    fig.savefig("charts/03_experiment_summary.png", dpi=150)
    plt.close()
    print("Saved charts/03_experiment_summary.png")


if __name__ == "__main__":
    Path("charts").mkdir(exist_ok=True)
    results = load_results()
    print(f"Loaded {len(results)} experiments from results.tsv\n")
    plot_auc_progression(results)
    plot_best_auc_over_time(results)
    plot_experiment_summary(results)
    print("\nAll charts generated in charts/")
