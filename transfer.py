"""Frozen position-only model on synthetic and recorded pedestrian trajectories."""

import argparse
import hashlib
import io
import json
from pathlib import Path
from urllib.request import urlopen

import numpy as np
from sklearn.metrics import brier_score_loss, roc_auc_score

from scenes import CURB, HORIZON, OCC, N, sample

ROOT = Path(__file__).resolve().parent
ETH = "https://raw.githubusercontent.com/crowdbotp/OpenTraj/master/datasets/ETH/seq_eth/obsmat.txt"
PREFIX_ROWS = 2000
SHA256 = "57af954595714845f8606751e6250fed3fd30807497f2b3cc04cef5243df0e21"
LINE = 6.0
PX_PER_M = 47 / 1.70


def load_eth(source):
    """Check the numeric sample, independently of spacing and line endings."""
    data = np.loadtxt(source, usecols=(0, 1, 2), max_rows=PREFIX_ROWS, dtype="<f8")
    if hashlib.sha256(data.tobytes()).hexdigest() != SHA256:
        raise ValueError("Échantillon ETH inattendu. Vérifie la source et sa version.")
    return data


def eth_windows(data):
    """At most one window per person. Neither selection nor inputs use future positions."""
    histories, futures = [], []
    for identity in np.unique(data[:, 1]):
        track = data[data[:, 1] == identity]
        for j in range(4, len(track) - 3):
            block = track[j - 4 : j + 4]
            if not np.all(np.diff(block[:, 0]) == 6):
                continue
            if not 5 <= (LINE - block[4, 2]) * PX_PER_M <= 18:
                continue
            # 2.5 Hz to 5 Hz. The decision always coincides with a measured sample.
            histories.append(np.interp(np.arange(-7, 1), np.arange(-8, 1, 2), block[:5, 2]))
            futures.append(np.interp(np.arange(1, 6), np.arange(0, 7, 2), block[4:, 2]))
            break
    if not histories:
        raise ValueError("Aucune fenêtre complète.")
    return np.array(histories), np.array(futures)


def synthetic_windows():
    from observe import SPLITS

    stream, count = SPLITS["test"]
    scenes = [sample(i, stream) for i in range(count)]
    return np.array([[CURB - s.position(t) for t in range(1 - N, 1)] for s in scenes]), np.array(
        [s.crosses for s in scenes]
    )


def infer(gaps, hidden=0):
    """Signed distances in simulator pixels. Only the eight past samples are accepted."""
    from graph import pool, relations
    from predict import linear_score

    gaps = np.asarray(gaps, dtype=float)
    if gaps.ndim != 2 or gaps.shape[1] != N or hidden not in OCC or not np.isfinite(gaps).all():
        raise ValueError("Il faut huit distances finies et un masque de 0, 2 ou 4 images.")
    obs = np.zeros((*gaps.shape, 7))
    obs[:, :, 0] = obs[:, :, 2] = CURB - gaps
    obs[:, : N - hidden, 4] = 1
    g = relations(obs)
    cfg = json.loads((ROOT / "models/linear.json").read_text())["historique"]
    scores = linear_score(g, "historique", cfg)
    _, distance, speed, _, _ = pool(g, True, False).T
    # Compare against an interpretable rule with exactly the same visible samples.
    margin = np.maximum(speed, speed * HORIZON) - (distance + 11.5)
    return scores, margin


def metrics(labels, scores):
    y, p = np.asarray(labels), np.asarray(scores, dtype=float)
    if (
        y.ndim != 1
        or not len(y)
        or y.shape != p.shape
        or not np.isin(y, [0, 1]).all()
        or not np.isfinite(p).all()
        or np.any((p < 0) | (p > 1))
    ):
        raise ValueError("Étiquettes binaires et scores compris entre 0 et 1 attendus.")
    pred = p >= 0.5
    return dict(
        n=len(y),
        positives=int(y.sum()),
        auc=float(roc_auc_score(y, p)) if np.unique(y).size == 2 else None,
        brier=float(brier_score_loss(y, p)),
        fp=int((pred & (y == 0)).sum()),
        fn=int((~pred & (y == 1)).sum()),
    )


def benchmark(data):
    x, future = eth_windows(data)
    cases = {"simulation": synthetic_windows()}
    for key, line in [("eth", LINE), ("eth_shift", LINE + 1)]:
        cases[key] = ((line - x) * PX_PER_M, (future >= line).any(1).astype(int))
    rows = []
    for name, (gaps, labels) in cases.items():
        for hidden in OCC:
            p, margin = infer(gaps, hidden)
            rows.append(
                dict(
                    dataset=name,
                    hidden=hidden,
                    **metrics(labels, p),
                    baseline_errors=int(((margin >= 0) != labels).sum()),
                    direction_errors=int(((gaps[:, N - 1 - hidden] < gaps[:, 0]) != labels).sum()),
                )
            )
    return dict(
        prefix_rows=len(data),
        people=int(len(np.unique(data[:, 1]))),
        source=ETH,
        sha256=SHA256,
        weights=hashlib.sha256((ROOT / "models/linear.json").read_bytes()).hexdigest(),
        rows=rows,
    )


def markdown(result):
    lines = [
        "# Validation de la prédiction de franchissement",
        "",
        "Modèle de position figé, seuil de 0,5. Une observation par personne et par condition. "
        "Le score de Brier mesure l’erreur quadratique des probabilités. Plus il est bas, mieux c’est.",
        "",
        "| Série | Masque (s) | Positifs / total | AUC | Brier | FP | FN | Erreurs à vitesse constante | Erreurs par direction |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in result["rows"]:
        auc = "n.d." if r["auc"] is None else f"{r['auc']:.3f}"
        lines.append(
            f"| {r['dataset']} | {r['hidden'] / 5:.1f} | {r['positives']} / {r['n']} | "
            f"{auc} | {r['brier']:.3f} | {r['fp']} | {r['fn']} | "
            f"{r['baseline_errors']} | {r['direction_errors']} |"
        )
    lines += [
        "",
        f"Les {result['prefix_rows']} premières lignes [ETH]({ETH}) couvrent "
        f"{result['people']} identifiants. Le filtre retient {result['rows'][3]['n']} trajectoires.",
        "Dans la série eth, la direction seule suffit à séparer les classes. "
        "La série eth_shift déplace la ligne de 6 à 7 m sur les mêmes fenêtres. "
        "Ce contrôle exploratoire sort de la plage de distances d’entraînement.",
        "",
        "Les annotations remplacent la détection. Les masques sont artificiels. "
        "La ligne virtuelle ne représente pas un passage protégé réel. "
        "[Protocole et limites](../README.en.md).",
        "",
    ]
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--source", type=Path)
    source.add_argument("--download", action="store_true")
    args = parser.parse_args()
    if args.download:
        with urlopen(ETH, timeout=30) as response:
            data = load_eth(io.BytesIO(response.read(2_000_000)))
        cache = ROOT / ".cache/eth.txt"
        cache.parent.mkdir(exist_ok=True)
        np.savetxt(cache, data)
    else:
        data = load_eth(args.source)
    result = benchmark(data)
    (ROOT / "results/transfer.json").write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n"
    )
    (ROOT / "results/transfer.md").write_text(markdown(result))
    print(markdown(result))


if __name__ == "__main__":
    main()
