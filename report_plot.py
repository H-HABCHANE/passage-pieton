"""Generate the README figure from aggregate test counts, without reading any video."""

import json
from pathlib import Path


def plot(rows, output):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch

    data = [r for r in rows if r["dataset"] == "eth_shift"]
    n = data[0]["n"]
    ink, muted, teal, orange = "#132f40", "#486171", "#00776e", "#bc5121"
    with plt.rc_context({"font.family": "DejaVu Sans", "text.color": ink, "font.size": 11}):
        fig = plt.figure(figsize=(10.2, 4.6), facecolor="#f7faf9")
        fig.text(
            0.05, 0.89, "ETH   /   PEDESTRIAN TRAJECTORIES", fontsize=10, color=teal, weight="bold"
        )
        fig.text(
            0.05, 0.775, "What changes when the line moves one metre?", fontsize=20, weight="bold"
        )
        fig.text(
            0.05,
            0.69,
            f"Classification errors on the same {n} walks at the 7 m line  ·  1 second horizon",
            color=muted,
        )
        ax = fig.add_axes([0.21, 0.17, 0.69, 0.38], facecolor="none")
        ax.set_xlim(0, max(max(r["fp"] + r["fn"], r["baseline_errors"]) for r in data) + 1.4)
        ax.set_ylim(-0.45, 2.45)
        for i, row in enumerate(data):
            y = 2 - i
            ax.text(
                -0.4,
                y,
                ["No mask", "0.4 s hidden", "0.8 s hidden"][i],
                ha="right",
                va="center",
                weight="bold",
            )
            for offset, errors, color in [
                (0.15, row["fp"] + row["fn"], teal),
                (-0.15, row["baseline_errors"], orange),
            ]:
                ax.barh(y + offset, errors, height=0.22, color=color)
                ax.text(
                    errors + 0.17, y + offset, str(errors), va="center", weight="bold", color=color
                )
        ax.axis("off")
        fig.legend(
            handles=[
                Patch(color=teal, label="Frozen position model"),
                Patch(color=orange, label="Constant velocity"),
            ],
            loc="upper left",
            bbox_to_anchor=(0.038, 0.67),
            frameon=False,
            ncol=2,
            handlelength=1,
        )
        fig.text(
            0.05,
            0.065,
            "Virtual line  ·  Annotated positions  ·  Masks applied after observation  ·  Same walks for all rows",
            color=muted,
            fontsize=10,
        )
        fig.savefig(output, dpi=160)
        plt.close(fig)


if __name__ == "__main__":
    path = Path(__file__).resolve().parent / "results"
    plot(json.loads((path / "transfer.json").read_text())["rows"], path / "transfer.png")
