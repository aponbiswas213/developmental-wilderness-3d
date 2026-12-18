"""Publication-style figures from results/*.csv."""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "results")
FIG = os.path.join(HERE, "figures")
os.makedirs(FIG, exist_ok=True)
COLORS = {"full": "#2563eb", "no_curiosity": "#f59e0b",
          "no_lineage": "#10b981", "single_drive": "#ef4444",
          "random": "#64748b"}
LABELS = {"full": "Full (weighted drives + curiosity + lineage)",
          "no_curiosity": "No curiosity", "no_lineage": "No lineage memory",
          "single_drive": "Single-drive reward", "random": "Random policy"}


def learning_curves():
    hist = pd.read_csv(os.path.join(RES, "training_history.csv"))
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    for cond, group in hist.groupby("condition"):
        pivot = group.pivot_table(index="train_step", columns="seed",
                                  values="mean_age_days_recent")
        mean, std = pivot.mean(axis=1), pivot.std(axis=1)
        axes[0].plot(mean.index / 1000, mean.values, color=COLORS[cond],
                     label=LABELS[cond], linewidth=2)
        axes[0].fill_between(mean.index / 1000, mean - std, mean + std,
                             color=COLORS[cond], alpha=0.15)
        pivot_r = group.pivot_table(index="train_step", columns="seed",
                                    values="mean_return_recent")
        mean_r, std_r = pivot_r.mean(axis=1), pivot_r.std(axis=1)
        axes[1].plot(mean_r.index / 1000, mean_r.values, color=COLORS[cond],
                     linewidth=2)
        axes[1].fill_between(mean_r.index / 1000, mean_r - std_r,
                             mean_r + std_r, color=COLORS[cond], alpha=0.15)
    axes[0].set_xlabel("Training steps (thousands)")
    axes[0].set_ylabel("Mean life length (simulated days)")
    axes[0].set_title("Survival during training (mean ± SD, 5 seeds)")
    axes[1].set_xlabel("Training steps (thousands)")
    axes[1].set_ylabel("Mean episodic return")
    axes[1].set_title("Return during training (mean ± SD, 5 seeds)")
    for ax in axes:
        ax.grid(alpha=0.3)
    axes[0].legend(fontsize=8, loc="lower right")
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "fig1_learning_curves.png"), dpi=200)
    plt.close(fig)


def ablation_bars():
    summary = pd.read_csv(os.path.join(RES, "summary.csv"))
    order = ["random", "single_drive", "no_curiosity", "no_lineage", "full"]
    summary = summary.set_index("condition").loc[order].reset_index()
    fig, ax = plt.subplots(figsize=(8.5, 4.6))
    bars = ax.bar([LABELS[c] for c in summary["condition"]],
                  summary["age_days_mean"],
                  yerr=summary["age_days_std_across_seeds"],
                  color=[COLORS[c] for c in summary["condition"]],
                  capsize=5, alpha=0.9)
    for bar, val in zip(bars, summary["age_days_mean"]):
        ax.text(bar.get_x() + bar.get_width() / 2, val + 0.4,
                f"{val:.1f} d", ha="center", fontsize=10)
    ax.set_ylabel("Mean life length on held-out worlds (days)")
    ax.set_title("Ablation study: what makes the agent survive?\n"
                 "(20 held-out worlds per seed, 5 seeds, error bars = SD across seeds)")
    ax.grid(axis="y", alpha=0.3)
    plt.setp(ax.get_xticklabels(), rotation=18, ha="right", fontsize=9)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "fig2_ablation_survival.png"), dpi=200)
    plt.close(fig)


def death_causes():
    ev = pd.read_csv(os.path.join(RES, "evaluation.csv"))
    order = ["random", "single_drive", "no_curiosity", "no_lineage", "full"]
    causes = ["survived", "dehydration", "starvation", "exhaustion",
              "cold", "predator", "injury"]
    cause_colors = {"survived": "#22c55e", "dehydration": "#0ea5e9",
                    "starvation": "#f59e0b", "exhaustion": "#a855f7",
                    "cold": "#38bdf8", "predator": "#ef4444",
                    "injury": "#78716c"}
    fig, ax = plt.subplots(figsize=(8.5, 4.4))
    bottom = np.zeros(len(order))
    for cause in causes:
        frac = []
        for cond in order:
            rows = ev[ev["condition"] == cond]
            frac.append((rows["death_cause"] == cause).mean() * 100
                        if len(rows) else 0)
        if max(frac) == 0:
            continue
        ax.bar([LABELS[c] for c in order], frac, bottom=bottom,
               label=cause, color=cause_colors[cause])
        bottom += np.array(frac)
    ax.set_ylabel("Evaluation episodes (%)")
    ax.set_title("How lives end, by condition (held-out worlds)")
    ax.legend(fontsize=9)
    plt.setp(ax.get_xticklabels(), rotation=18, ha="right", fontsize=9)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "fig3_death_causes.png"), dpi=200)
    plt.close(fig)


def trajectory_map():
    traj_path = os.path.join(RES, "trajectory_full_seed0.json")
    spec_path = os.path.join(RES, "world_spec_seed500.json")
    if not (os.path.exists(traj_path) and os.path.exists(spec_path)):
        print("trajectory/spec missing, skipping fig4")
        return
    spec = json.load(open(spec_path))
    traj = json.load(open(traj_path))
    height = np.array(spec["height"])
    fig, ax = plt.subplots(figsize=(7.5, 7))
    ax.imshow(height, origin="lower", extent=[0, 200, 0, 200],
              cmap="terrain", alpha=0.9)
    water = np.ma.masked_where(height >= spec["water_level"], height)
    ax.imshow(water, origin="lower", extent=[0, 200, 0, 200],
              cmap=matplotlib.colors.ListedColormap(["#0ea5e9"]))
    for kind, color, marker, size in [
            ("berry", "#ec4899", "o", 14), ("shelter", "#1e293b", "s", 42),
            ("predator", "#ef4444", "x", 60), ("tree", "#14532d", ".", 5)]:
        pts = [(e["x"], e["y"]) for e in spec["entities"] if e["kind"] == kind]
        if pts:
            ax.scatter([p[0] for p in pts], [p[1] for p in pts],
                       c=color, marker=marker, s=size, label=kind, alpha=0.8)
    xs = [p["x"] for p in traj]
    ys = [p["y"] for p in traj]
    ax.plot(xs, ys, color="#2563eb", linewidth=1.4, label="agent path")
    ax.scatter([xs[0]], [ys[0]], c="#22c55e", s=90, marker="o",
               edgecolors="white", label="birth", zorder=5)
    ax.scatter([xs[-1]], [ys[-1]], c="#ef4444", s=110, marker="X",
               edgecolors="white", label="death / end", zorder=5)
    ax.set_xlabel("x (metres)")
    ax.set_ylabel("y (metres)")
    ax.set_title("One evaluated life in a held-out 3D world (seed 500)\n"
                 "terrain elevation, river, resources, shelters, predators")
    ax.legend(fontsize=8, loc="upper left")
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "fig4_trajectory_map.png"), dpi=200)
    plt.close(fig)


if __name__ == "__main__":
    learning_curves()
    ablation_bars()
    death_causes()
    trajectory_map()
    print("figures done:", os.listdir(FIG))
