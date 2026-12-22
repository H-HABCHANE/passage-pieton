"""Comparaisons appariées. Chaque scène de test est évaluée sous chaque masque."""

import copy
import csv
import json
from pathlib import Path

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    f1_score,
    log_loss,
    recall_score,
    roc_auc_score,
)
from sklearn.preprocessing import StandardScaler
from torch.nn import functional as F

from graph import TemporalGraph, pool, relations
from observe import SPLITS, THRESHOLD, window
from scenes import OCC, N, box, sample

OUT = Path("results")
LINEAR = {
    "instant": (False, False),
    "instant_texte": (False, True),
    "historique": (True, False),
    "historique_texte": (True, True),
}
NAMES = list(LINEAR) + ["graphe_gru"]


def targets(name):
    stream, n = SPLITS[name]
    return np.array([sample(i, stream).crosses for i in range(n)])


def design(obs, name):
    x = relations(np.concatenate([window(obs, k) for k in OCC]))
    y = np.tile(targets(name), len(OCC))
    return x, y


def linear_model(data, mode):
    x = [pool(g, *LINEAR[mode]) for g, _ in data]
    y, yv, _ = [a[1] for a in data]
    scaler = StandardScaler().fit(x[0])
    x, xv, xt = map(scaler.transform, x)
    models = [LogisticRegression(C=c, max_iter=500).fit(x, y) for c in (0.03, 0.3, 3)]
    clf = min(models, key=lambda m: log_loss(yv, m.predict_proba(xv)[:, 1]))
    params = dict(
        mean=scaler.mean_.tolist(),
        scale=scaler.scale_.tolist(),
        weights=clf.coef_[0].tolist(),
        bias=float(clf.intercept_[0]),
        C=clf.C,
    )
    return clf.predict_proba(xt)[:, 1], params


def neural(data, seed):
    torch.manual_seed(seed)
    model = TemporalGraph()
    opt = torch.optim.AdamW(model.parameters(), lr=0.005)
    (x, y), (xv, yv), (xt, _) = [
        (torch.tensor(g), torch.tensor(y, dtype=torch.float32)) for g, y in data
    ]
    best = float("inf")
    for epoch in range(32):
        model.train()
        for idx in torch.randperm(len(x)).split(128):
            opt.zero_grad()
            loss = F.binary_cross_entropy_with_logits(model(x[idx]), y[idx])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2)
            opt.step()
        model.eval()
        with torch.no_grad():
            validation = F.binary_cross_entropy_with_logits(model(xv), yv).item()
        if validation < best:
            best = validation
            state = copy.deepcopy(model.state_dict())
            at = epoch + 1
    model.load_state_dict(state)
    torch.save(state, f"models/graph_{seed}.pt")
    with torch.no_grad():
        return model(xt).sigmoid().numpy(), at


def metrics(y, p):
    return {
        "auc": roc_auc_score(y, p),
        "ap": average_precision_score(y, p),
        "f1": f1_score(y, p >= 0.5, zero_division=0),
        "recall": recall_score(y, p >= 0.5),
        "brier": brier_score_loss(y, p),
    }


def interval(y, a, b):
    # Écart d'AUC, mêmes indices et mêmes durées pour les deux méthodes.
    from scipy.stats import rankdata

    rng = np.random.default_rng(108)
    ids = rng.integers(len(y), size=(2000, len(y)))
    yy = y[ids]
    k = yy.sum(1)
    ranks = rankdata(a[ids], axis=1) - rankdata(b[ids], axis=1)
    ok = (k > 0) & (k < len(y))
    diffs = (ranks * yy).sum(1)[ok] / (k * (len(y) - k))[ok]
    return [
        float(roc_auc_score(y, a) - roc_auc_score(y, b)),
        *np.quantile(diffs, [0.025, 0.975]).tolist(),
    ]


def perception(obs):
    stream, n = SPLITS["test"]
    scenes = [sample(i, stream) for i in range(n)]
    gt = np.array([[box(s, t) for t in range(1 - N, 1)] for s in scenes])
    pred = obs[:, :N, :4]

    def area(b):
        return np.maximum(b[..., 2:] - b[..., :2], 0).prod(-1)

    inter = np.maximum(
        np.minimum(gt[:, :, 2:], pred[:, :, 2:]) - np.maximum(gt[:, :, :2], pred[:, :, :2]), 0
    ).prod(-1)
    iou = inter / (area(gt) + area(pred) - inter)
    visible = obs[:, :N, 4] >= THRESHOLD
    hit = visible & (iou >= 0.5)
    labels = np.array([[s.right, s.green] for s in scenes])[:, None]
    right = (obs[:, :N, 5:] >= 0.5) == labels
    return dict(
        frames=int(visible.size),
        hits=int(hit.sum()),
        recall=float(hit.mean()),
        precision=float(hit.sum() / max(1, visible.sum())),
        caption_given_hit=float((hit & right.all(-1)).sum() / max(1, hit.sum())),
        false_detection_behind_bus=float((obs[:, N, 4] >= THRESHOLD).mean()),
    )


def write_rows(path, rows):
    with open(path, "w", encoding="utf8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


def run():
    torch.set_num_threads(2)
    OUT.mkdir(exist_ok=True)
    Path("models").mkdir(exist_ok=True)
    raw = np.load(OUT / "observations.npz")
    data = [design(raw[name], name) for name in SPLITS]
    scores, params = {}, {}
    for name in LINEAR:
        scores[name], params[name] = linear_model(data, name)
    Path("models/linear.json").write_text(json.dumps(params, indent=2) + "\n")
    seeds = [11, 29, 47]
    runs = [neural(data, k) for k in seeds]
    scores["graphe_gru"] = np.mean([p for p, _ in runs], axis=0)
    y = targets("test")
    metadata = dict(
        test_n=len(y),
        positive=int(y.sum()),
        perception=perception(raw["test"]),
        gru_epochs={s: e for s, (_, e) in zip(seeds, runs)},
        comparisons={},
    )
    table = []
    predictions = []
    for j, k in enumerate(OCC):
        subset = {m: v.reshape(len(OCC), -1)[j] for m, v in scores.items()}
        for name, p in subset.items():
            row = dict(masked_frames=k, model=name, **metrics(y, p))
            table.append(row)
            print(
                k,
                name,
                "AUC %.3f AP %.3f F1 %.3f Brier %.3f"
                % (row["auc"], row["ap"], row["f1"], row["brier"]),
            )
        metadata["comparisons"][k] = {}
        for a, b in [
            ("historique_texte", "instant_texte"),
            ("historique_texte", "historique"),
            ("graphe_gru", "historique_texte"),
        ]:
            metadata["comparisons"][k][a + " / " + b] = interval(y, subset[a], subset[b])
        for i, label in enumerate(y):
            predictions.append(
                dict(id=i, masked_frames=k, crosses=label, **{m: p[i] for m, p in subset.items()})
            )
    write_rows(OUT / "metrics.csv", table)
    write_rows(OUT / "predictions.csv", predictions)
    (OUT / "summary.json").write_text(json.dumps(metadata, indent=2) + "\n")
    print(metadata["perception"])


if __name__ == "__main__":
    run()
