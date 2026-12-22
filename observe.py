"""Extraction exclusivement visuelle. Seul le calcul des métriques accède aux annotations."""

import time
from pathlib import Path

import numpy as np
import torch

from detector import ROOT
from language import Aligner, patches, tensor
from scenes import N, frame, sample

SPLITS = {"train": (1, 768), "val": (2, 192), "test": (3, 384)}
THRESHOLD = 0.25


# Chaque ligne contient (gauche, haut, droite, bas, confiance, P(droite), P(vert)).
class Perception:
    def __init__(self):
        from ultralytics import YOLO

        self.det = YOLO(ROOT / "models/people.pt").model.float().eval()
        self.det.fuse(verbose=False)
        self.lang = Aligner().eval()
        self.lang.load_state_dict(
            torch.load(ROOT / "models/align.pt", weights_only=True, map_location="cpu")
        )
        torch.set_num_threads(4)

    @torch.inference_mode()
    def __call__(self, images):
        x = torch.from_numpy(np.stack(images)).permute(0, 3, 1, 2).float() / 255
        raw = self.det(x)[0]
        if raw.ndim != 3 or raw.shape[1] != 5:
            raise ValueError(f"YOLOv8 à une classe attendu, obtenu {raw.shape}")
        # Une personne au plus. La boîte au score maximal est inchangée par la NMS.
        top = raw[torch.arange(len(images)), :, raw[:, 4].argmax(1)]
        corners = torch.cat([top[:, :2] - 0.5 * top[:, 2:4], top[:, :2] + 0.5 * top[:, 2:4]], 1)
        regions = [patches(im, b) for im, b in zip(images, corners.numpy())]
        probs = self.lang(tensor(regions)).softmax(1)
        return torch.cat(
            [
                corners,
                top[:, 4:],
                probs[:, 2:].sum(1, keepdim=True),
                probs[:, 1::2].sum(1, keepdim=True),
            ],
            1,
        ).numpy()


def window(obs, hidden):
    """Le véhicule opaque est identique sur chaque image masquée d'une même scène."""
    if not 0 <= hidden <= N:
        raise ValueError("Durée hors fenêtre")
    result = obs[..., :N, :].copy()
    if hidden:
        result[..., -hidden:, :] = obs[..., N : N + 1, :]
    return result


def extract():
    start = time.monotonic()
    pipeline = Perception()
    Path("results").mkdir(exist_ok=True)
    records = {}
    for name, (stream, count) in SPLITS.items():
        batches = []
        for i in range(0, count, 8):
            imgs = []
            for j in range(i, min(i + 8, count)):
                s = sample(j, stream)
                imgs.extend(frame(s, t) for t in range(1 - N, 1))
                imgs.append(frame(s, 0, N))
            batches.append(pipeline(imgs).reshape(-1, N + 1, 7))
            if i % 128 == 0:
                print(name, i, round(time.monotonic() - start, 1), "s", flush=True)
        records[name] = np.concatenate(batches)
        print(
            name,
            records[name].shape,
            "visible / masqué",
            (records[name][:, :N, 4] >= THRESHOLD).mean(),
            (records[name][:, N, 4] >= THRESHOLD).mean(),
            flush=True,
        )
    np.savez_compressed("results/observations.npz", **records)


if __name__ == "__main__":
    extract()
