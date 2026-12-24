"""Construit un explorateur hors ligne des prédictions de test, sans serveur."""

import base64
import csv
import io
import json
from pathlib import Path

import numpy as np

from observe import SPLITS, THRESHOLD
from scenes import HORIZON, OCC, N, frame, sample


def uri(im):
    stream = io.BytesIO()
    im.save(stream, format="PNG")
    return "data:image/png;base64," + base64.b64encode(stream.getvalue()).decode()


def export():
    results = Path("results")
    obs = np.load(results / "observations.npz")["test"]
    rows = list(csv.DictReader((results / "predictions.csv").read_text().splitlines()))
    metrics = list(csv.DictReader((results / "metrics.csv").read_text().splitlines()))
    data = {"scenes": [], "threshold": THRESHOLD, "metrics": metrics, "n": len(obs)}
    data["transfer"] = json.loads((results / "transfer.json").read_text())["rows"]
    for i in range(24):
        s = sample(i, SPLITS["test"][0])
        proba = {
            k: next(row for row in rows if int(row["id"]) == i and int(row["masked_frames"]) == k)
            for k in OCC
        }
        images = [uri(frame(s, t)) for t in range(1 - N, 1)]
        images.extend([uri(frame(s, 0, N)), uri(frame(s, HORIZON))])
        data["scenes"].append(
            dict(images=images, obs=obs[i].round(4).tolist(), prob=proba, label=s.crosses)
        )
    page = Path("template.html").read_text().replace("/*DATA*/", json.dumps(data))
    Path("demo.html").write_text(page)


if __name__ == "__main__":
    export()
