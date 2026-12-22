"""Contrôle négatif. Même passé, mêmes scores, autre loi de mouvement futur."""

import csv

import numpy as np

from evaluate import NAMES, OUT, interval, metrics, write_rows
from observe import SPLITS
from scenes import OCC, sample


def run():
    stream, n = SPLITS["test"]
    y = np.array([sample(i, stream, context=0.0).crosses for i in range(n)])
    rows = list(csv.DictReader((OUT / "predictions.csv").read_text().splitlines()))
    result = []
    for k in OCC:
        current = [r for r in rows if int(r["masked_frames"]) == k]
        assert [int(r["id"]) for r in current] == list(range(n))
        scores = {m: np.array([float(r[m]) for r in current]) for m in NAMES}
        for m, p in scores.items():
            result.append(dict(masked_frames=k, model=m, **metrics(y, p)))
        print(
            k,
            "AUC historique + texte moins historique seul",
            interval(y, scores["historique_texte"], scores["historique"]),
        )
    write_rows(OUT / "stress.csv", result)


if __name__ == "__main__":
    run()
