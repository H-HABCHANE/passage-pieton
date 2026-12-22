"""Figure reproductible pour le README, à partir des mesures sauvegardées."""

import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from observe import SPLITS
from scenes import frame, sample


def figure():
    names = ["instant_texte", "historique", "historique_texte", "graphe_gru"]
    colors = ["#82939a", "#335b89", "#027668", "#b75422"]
    labels = ["Dernière image + texte", "Historique", "Historique + texte", "Graphe + GRU"]
    fig = plt.figure(figsize=(12, 7.8), layout="constrained")
    grid = fig.add_gridspec(2, 8, height_ratios=[1, 2.4])
    s = sample(0, SPLITS["test"][0])
    fig.suptitle(
        "Prédire la traversée sous occlusion  /  simulation",
        fontsize=18,
        weight="bold",
        color="#17364c",
    )
    for j in range(8):
        ax = fig.add_subplot(grid[0, j])
        ax.imshow(frame(s, j - 7, 4), interpolation="nearest")
        ax.set_title(("%.1f s" % ((j - 7) / 5)).replace(".", ","), color="#17364c", fontsize=10)
        ax.axis("off")
    for a, (file, title) in enumerate(
        [
            ("metrics", "Comportement simulé initial"),
            ("stress", "Futur indépendant du feu et de l’orientation"),
        ]
    ):
        ax = fig.add_subplot(grid[1, a * 4 : a * 4 + 4])
        rows = list(csv.DictReader(Path("results", file + ".csv").read_text().splitlines()))
        ax.set_title(title, fontsize=12, weight="bold", color="#17364c", pad=10)
        x = np.arange(3)
        for i, name in enumerate(names):
            dots = [float(r["auc"]) for r in rows if r["model"] == name]
            bars = ax.bar(
                x + (i - 1.5) * 0.216, dots, width=0.2, label=labels[i], color=colors[i], zorder=3
            )
            ax.bar_label(
                bars, labels=[f"{p:.2f}".replace(".", ",") for p in dots], padding=3, fontsize=8
            )
        ax.set_xticks(x, ["Visible", "0,4 s", "0,8 s"])
        ax.set_xlabel("Durée de l’occlusion finale")
        ax.set_ylim(0, 1.08)
        ax.set_ylabel("AUC-ROC")
        ax.grid(axis="y", color="#e4eaec")
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.legend(ncols=2, loc="lower center", fontsize=9, framealpha=0.97)
    fig.savefig("results/ablation.png", dpi=145, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    figure()
