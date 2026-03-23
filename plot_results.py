"""Generate charts from autoresearch experiment results."""

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np
from pathlib import Path

plt.rcParams.update({
    "font.size": 12,
    "axes.titlesize": 14,
    "axes.labelsize": 12,
    "xtick.labelsize": 10,
    "ytick.labelsize": 10,
    "legend.fontsize": 10,
    "figure.facecolor": "white",
    "axes.facecolor": "#fafafa",
    "axes.grid": True,
    "grid.alpha": 0.3,
})

COLORS = {
    "kept": "#27ae60",
    "discarded": "#bdc3c7",
    "crash": "#e74c3c",
    "best_line": "#e67e22",
    "baseline": "#e74c3c",
    "tried": "#3498db",
}


def load_results():
    lines = Path("results.tsv").read_text().strip().split("\n")
    header = lines[0].split("\t")
    rows = []
    for line in lines[1:]:
        fields = line.split("\t")
        if len(fields) >= len(header):
            rows.append(dict(zip(header, fields)))
    return rows


def short_description(desc):
    """Shorten experiment descriptions for chart labels."""
    replacements = {
        "Add title extraction from Name (Mr, Mrs, Miss, Master, Rare)": "Title extraction",
        "Add family_size and is_alone features": "Family size features",
        "Switch to RandomForest (300 trees, depth 6)": "RandomForest",
        "Group-based age imputation (Pclass+Sex median)": "Group age imputation",
        "Switch to XGBoost - libomp not installed": "XGBoost (crash)",
        "Switch to GradientBoosting (200 trees, depth 3, lr 0.1)": "GradientBoosting",
        "Add log-transformed fare feature": "Log fare",
        "Add sex*pclass interaction feature": "Sex x Pclass interaction",
        "Tune hyperparams: 500 trees, lr=0.05 (worse)": "Tune hyperparams",
        "Voting ensemble (GB+RF+LR) - marginal, more complex": "Voting ensemble",
    }
    return replacements.get(desc, desc[:30])


def plot_auc_progression(results):
    """Chart 1: AUC bar chart across all experiments, colored by status."""
    fig, ax = plt.subplots(figsize=(12, 6))

    exp_nums = []
    aucs = []
    colors = []
    labels = []
    for r in results:
        auc = float(r["val_auc"])
        if auc == 0.0:
            auc = None
        exp_nums.append(int(r["experiment_num"]))
        aucs.append(auc)
        labels.append(short_description(r["description"]))
        status = r["status"]
        if status == "KEPT":
            colors.append(COLORS["kept"])
        elif status == "CRASH":
            colors.append(COLORS["crash"])
        else:
            colors.append(COLORS["discarded"])

    # Draw bars
    for x, y, c, label in zip(exp_nums, aucs, colors, labels):
        if y is not None:
            bar = ax.bar(x, y, color=c, width=0.6, edgecolor="white", linewidth=0.5)
            ax.text(x, y + 0.0015, f"{y:.4f}", ha="center", va="bottom", fontsize=9, fontweight="bold")
        else:
            ax.bar(x, 0.88, color=c, width=0.6, edgecolor="white", alpha=0.4)
            ax.text(x, 0.882, "CRASH", ha="center", va="bottom", fontsize=9, color=COLORS["crash"], fontweight="bold")

    # Running best line
    current_best = 0
    running_best = []
    for r in results:
        if r["status"] == "KEPT":
            current_best = max(current_best, float(r["val_auc"]))
        running_best.append(current_best)
    ax.plot(exp_nums, running_best, color=COLORS["best_line"], linewidth=2.5, linestyle="--",
            marker="", label="Best AUC so far", zorder=5)

    # X-axis labels with experiment descriptions
    ax.set_xticks(exp_nums)
    ax.set_xticklabels([f"#{x}\n{l}" for x, l in zip(exp_nums, labels)],
                       fontsize=8, ha="center", linespacing=1.4)

    # Legend
    kept_patch = mpatches.Patch(color=COLORS["kept"], label="Kept (improved)")
    disc_patch = mpatches.Patch(color=COLORS["discarded"], label="Discarded (no gain)")
    crash_patch = mpatches.Patch(color=COLORS["crash"], label="Crashed")
    best_line = plt.Line2D([0], [0], color=COLORS["best_line"], linewidth=2, linestyle="--", label="Best AUC so far")
    ax.legend(handles=[kept_patch, disc_patch, crash_patch, best_line], loc="lower right",
              framealpha=0.9, edgecolor="#ddd")

    ax.set_xlabel("Experiment", labelpad=10)
    ax.set_ylabel("Validation AUC-ROC", labelpad=10)
    ax.set_title("Autoresearch: AUC Across All 10 Experiments", fontsize=15, fontweight="bold", pad=15)
    ax.set_ylim(0.87, 0.965)
    plt.tight_layout()
    fig.savefig("charts/01_auc_progression.png", dpi=150, bbox_inches="tight")
    plt.close()
    print("Saved charts/01_auc_progression.png")


def plot_best_auc_over_time(results):
    """Chart 2: Cumulative improvement showing only kept experiments."""
    fig, ax = plt.subplots(figsize=(12, 6))

    kept = [r for r in results if r["status"] == "KEPT"]
    exp_nums = [int(r["experiment_num"]) for r in kept]
    aucs = [float(r["val_auc"]) for r in kept]
    descriptions = [short_description(r["description"]) for r in kept]

    # Plot line with markers
    ax.plot(exp_nums, aucs, marker="o", color=COLORS["kept"], linewidth=2.5, markersize=10,
            markerfacecolor="white", markeredgewidth=2.5, markeredgecolor=COLORS["kept"], zorder=5)

    # Annotate each point
    offsets = [(15, 15), (15, -20), (15, 15), (15, -20), (-15, 15)]
    for i, (x, y, desc) in enumerate(zip(exp_nums, aucs, descriptions)):
        offset = offsets[i % len(offsets)]
        ax.annotate(
            f"{desc}\n({y:.4f})",
            (x, y),
            textcoords="offset points",
            xytext=offset,
            fontsize=9,
            ha="left" if offset[0] > 0 else "right",
            arrowprops=dict(arrowstyle="->", color="#888", lw=0.8),
            bbox=dict(boxstyle="round,pad=0.3", facecolor="#fff", edgecolor="#ddd", alpha=0.9),
        )

    # Reference lines
    baseline = 0.888954
    ax.axhline(y=baseline, color=COLORS["baseline"], linestyle=":", alpha=0.6, linewidth=1.5)
    ax.text(0.5, baseline + 0.001, f"Baseline: {baseline:.4f}", fontsize=9, color=COLORS["baseline"], alpha=0.8)

    # Fill the improvement area
    ax.fill_between(exp_nums, baseline, aucs, alpha=0.1, color=COLORS["kept"])

    ax.set_xlabel("Experiment #", labelpad=10)
    ax.set_ylabel("Validation AUC-ROC", labelpad=10)
    ax.set_title("Autoresearch: Cumulative Improvement (Kept Experiments Only)", fontsize=15, fontweight="bold", pad=15)
    ax.set_ylim(0.88, 0.96)
    ax.set_xlim(0, max(exp_nums) + 1)
    plt.tight_layout()
    fig.savefig("charts/02_cumulative_improvement.png", dpi=150, bbox_inches="tight")
    plt.close()
    print("Saved charts/02_cumulative_improvement.png")


def plot_experiment_summary(results):
    """Chart 3: Summary dashboard."""
    fig, axes = plt.subplots(1, 3, figsize=(16, 5.5))

    # --- Panel 1: Pie chart ---
    statuses = [r["status"] for r in results]
    counts = {"Kept": statuses.count("KEPT"), "Discarded": statuses.count("DISCARDED"), "Crashed": statuses.count("CRASH")}
    colors_pie = [COLORS["kept"], COLORS["discarded"], COLORS["crash"]]
    wedges, texts, autotexts = axes[0].pie(
        counts.values(),
        labels=[f"{k} ({v})" for k, v in counts.items()],
        colors=colors_pie,
        autopct="%1.0f%%",
        startangle=90,
        textprops={"fontsize": 11},
        pctdistance=0.75,
        wedgeprops={"edgecolor": "white", "linewidth": 2},
    )
    for autotext in autotexts:
        autotext.set_fontsize(10)
        autotext.set_fontweight("bold")
    axes[0].set_title("Experiment Outcomes", fontsize=13, fontweight="bold", pad=10)

    # --- Panel 2: Model types bar ---
    model_types = {}
    for r in results:
        mt = r["model_type"]
        short_name = mt.replace("Classifier", "")
        if short_name not in model_types:
            model_types[short_name] = {"tried": 0, "kept": 0}
        model_types[short_name]["tried"] += 1
        if r["status"] == "KEPT":
            model_types[short_name]["kept"] += 1

    x_pos = np.arange(len(model_types))
    bar_width = 0.35
    bars1 = axes[1].bar(x_pos - bar_width/2, [v["tried"] for v in model_types.values()],
                        bar_width, color=COLORS["tried"], alpha=0.6, label="Tried", edgecolor="white")
    bars2 = axes[1].bar(x_pos + bar_width/2, [v["kept"] for v in model_types.values()],
                        bar_width, color=COLORS["kept"], label="Kept", edgecolor="white")

    # Value labels on bars
    for bar in bars1:
        if bar.get_height() > 0:
            axes[1].text(bar.get_x() + bar.get_width()/2., bar.get_height() + 0.1,
                        f"{int(bar.get_height())}", ha="center", va="bottom", fontsize=9)
    for bar in bars2:
        if bar.get_height() > 0:
            axes[1].text(bar.get_x() + bar.get_width()/2., bar.get_height() + 0.1,
                        f"{int(bar.get_height())}", ha="center", va="bottom", fontsize=9)

    axes[1].set_xticks(x_pos)
    axes[1].set_xticklabels(model_types.keys(), rotation=25, ha="right", fontsize=9)
    axes[1].set_title("Models Tried vs Kept", fontsize=13, fontweight="bold", pad=10)
    axes[1].legend(fontsize=10, loc="upper right")
    axes[1].set_ylabel("Count")

    # --- Panel 3: Summary stats ---
    kept_results = [r for r in results if r["status"] == "KEPT"]
    baseline = 0.888954
    best = max(float(r["val_auc"]) for r in kept_results)
    improvement = best - baseline

    summary_lines = [
        ("Total Experiments", f"{len(results)}"),
        ("Kept", f"{len(kept_results)} ({len(kept_results)/len(results)*100:.0f}%)"),
        ("Discarded", f"{counts['Discarded']}"),
        ("Crashed", f"{counts['Crashed']}"),
        ("", ""),
        ("Baseline AUC", f"{baseline:.6f}"),
        ("Final Best AUC", f"{best:.6f}"),
        ("Improvement", f"+{improvement:.6f}"),
        ("Relative Gain", f"+{improvement/baseline*100:.1f}%"),
    ]

    y_start = 0.92
    for i, (label, value) in enumerate(summary_lines):
        y_pos = y_start - i * 0.09
        if label == "":
            continue
        if label in ("Final Best AUC", "Relative Gain"):
            axes[2].text(0.05, y_pos, f"{label}:", transform=axes[2].transAxes,
                        fontsize=11, fontweight="bold", color="#2c3e50")
            axes[2].text(0.65, y_pos, value, transform=axes[2].transAxes,
                        fontsize=11, fontweight="bold", color=COLORS["kept"])
        else:
            axes[2].text(0.05, y_pos, f"{label}:", transform=axes[2].transAxes,
                        fontsize=11, color="#2c3e50")
            axes[2].text(0.65, y_pos, value, transform=axes[2].transAxes,
                        fontsize=11, color="#2c3e50")

    axes[2].axis("off")
    axes[2].set_title("Results Summary", fontsize=13, fontweight="bold", pad=10)

    plt.suptitle("Autoresearch: Titanic Dataset - 10 Autonomous Experiments",
                 fontsize=15, fontweight="bold", y=1.02)
    plt.tight_layout()
    fig.savefig("charts/03_experiment_summary.png", dpi=150, bbox_inches="tight")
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
