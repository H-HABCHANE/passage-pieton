"""Prédire à partir d'une séquence inédite simulée ou d'un dossier de huit PNG."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from detector import ROOT
from evaluate import LINEAR
from graph import TemporalGraph, pool, relations
from observe import THRESHOLD, Perception
from scenes import OCC, SIZE, N, frame, sample


def linear_score(g, mode, cfg):
    """Use exactly the same scaler and weights for video and simulation."""
    from scipy.special import expit

    features = (pool(g, *LINEAR[mode]) - cfg["mean"]) / cfg["scale"]
    return expit(features @ cfg["weights"] + cfg["bias"])


@torch.inference_mode()
def score(obs):
    g = relations(obs)
    params = json.loads((ROOT / "models/linear.json").read_text())
    output = {mode: linear_score(g, mode, cfg) for mode, cfg in params.items()}
    predictions = []
    for seed in [11, 29, 47]:
        model = TemporalGraph().eval()
        model.load_state_dict(
            torch.load(ROOT / f"models/graph_{seed}.pt", weights_only=True, map_location="cpu")
        )
        predictions.append(model(torch.tensor(g)).sigmoid().numpy())
    output["graphe_gru"] = np.mean(predictions, axis=0)
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scene", type=int, default=5, help="Identifiant simulé, flux 4")
    parser.add_argument("--masque", type=int, choices=OCC, default=4)
    parser.add_argument(
        "--dossier", type=Path, help="Huit PNG de la même caméra simulée, en ordre lexical"
    )
    args = parser.parse_args()
    if args.dossier:
        files = sorted(args.dossier.glob("*.png"))
        if len(files) != N:
            parser.error("Huit fichiers PNG sont nécessaires.")
        images = [Image.open(path).convert("RGB") for path in files]
        if any(im.size != (SIZE, SIZE) for im in images):
            parser.error("La résolution attendue est de 128 × 128 pixels.")
    else:
        s = sample(args.scene, 4)
        images = [frame(s, t, args.masque) for t in range(1 - N, 1)]
    obs = Perception()(images)
    print("Détections visibles", sum(obs[:, 4] >= THRESHOLD), "sur", N)
    for model, p in score(obs[None]).items():
        print(f"{model:20s} {p[0]:.1%}")
    if not args.dossier:
        print("Événement simulé à une seconde", bool(s.crosses))


if __name__ == "__main__":
    main()
