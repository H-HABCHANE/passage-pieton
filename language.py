"""Alignement supervisé image-texte à vocabulaire fermé, entraîné de zéro."""

import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch import nn
from torch.nn import functional as F

from scenes import box, frame, sample

CAPTIONS = [
    f"piéton vers {side} feu {light}"
    for side in ("gauche", "droite")
    for light in ("rouge", "vert")
]
VOCAB = sorted(set(" ".join(CAPTIONS).split()))


def patches(im, rect):
    """Deux régions RGB : tête/torse de la détection et feu de la caméra fixe."""
    x1, y1, x2, _ = rect
    x, y = round((x1 + x2) / 2), round(y1)
    head = im.crop((x - 12, y - 3, x + 12, y + 21))
    light = im.crop((100, 9, 124, 45)).resize((24, 24), Image.Resampling.BILINEAR)
    return np.concatenate([np.asarray(head), np.asarray(light)], axis=2)


def tensor(data):
    return torch.as_tensor(np.asarray(data)).permute(0, 3, 1, 2).float() / 127.5 - 1


class Aligner(nn.Module):
    def __init__(self):
        super().__init__()
        self.image = nn.Sequential(
            nn.Conv2d(6, 16, 3, padding=1),
            nn.BatchNorm2d(16),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(16, 24, 3, padding=1),
            nn.BatchNorm2d(24),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(24, 32, 3, padding=1),
            nn.ReLU(),
            nn.Flatten(),
            nn.Linear(32 * 6 * 6, 32),
        )
        self.words = nn.Embedding(len(VOCAB), 32)
        self.register_buffer(
            "tokens", torch.tensor([[VOCAB.index(w) for w in c.split()] for c in CAPTIONS])
        )

    def forward(self, images):
        text = self.words(self.tokens).mean(1)
        return 12 * F.normalize(self.image(images)) @ F.normalize(text).T


def examples(stream, n):
    rng = np.random.default_rng(stream)
    inputs, targets = [], []
    for i in range(n):
        s = sample(i, stream)
        t = int(rng.integers(-7, 1))
        jitter = rng.integers(-2, 3, size=2)
        inputs.append(patches(frame(s, t), box(s, t) + np.tile(jitter, 2)))
        targets.append(2 * int(s.right) + int(s.green))
    return tensor(inputs), torch.tensor(targets)


def train():
    torch.set_num_threads(2)
    torch.manual_seed(125)
    model = Aligner()
    x, y = examples(71, 1536)
    xv, yv = examples(72, 384)
    opt = torch.optim.AdamW(model.parameters(), lr=0.003)
    best = -1
    Path("models").mkdir(exist_ok=True)
    Path("results").mkdir(exist_ok=True)
    history = []
    for epoch in range(14):
        model.train()
        for idx in torch.randperm(len(x)).split(64):
            opt.zero_grad()
            loss = F.cross_entropy(model(x[idx]), y[idx])
            loss.backward()
            opt.step()
        model.eval()
        with torch.no_grad():
            acc = (model(xv).argmax(1) == yv).float().mean().item()
        history.append(acc)
        if acc > best:
            torch.save(model.state_dict(), "models/align.pt")
            best = acc
        print(epoch + 1, acc, flush=True)
    Path("results/alignment.json").write_text(
        json.dumps(
            {"captions": CAPTIONS, "validation_accuracy": history}, indent=2, ensure_ascii=False
        )
        + "\n"
    )


if __name__ == "__main__":
    train()
