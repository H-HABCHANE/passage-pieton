"""Graphe spatio-temporel à trois nœuds par instant et lecture causale."""

import numpy as np
import torch
from torch import nn

from observe import THRESHOLD
from scenes import CURB


def relations(detections):
    """Lot B × T × 7 -> attributs des arêtes entrantes du nœud piéton.

    Colonnes : présent, distance bord, orientation, couleur, vitesse entre deux
    détections, durée depuis l'observation précédente, âge de la dernière mesure.
    Aucun accès à l'identifiant, à la durée programmée du masque ou au futur.
    """
    obs = np.asarray(detections)
    B, T, _ = obs.shape
    out = np.zeros((B, T, 7), dtype=np.float32)
    previous = np.full(B, -1)
    last_x = np.zeros(B)
    for t in range(T):
        x1, _, x2, _, score, right, green = obs[:, t].T
        x = (x1 + x2) / 2
        ok = score >= THRESHOLD
        paired = ok & (previous >= 0)
        dt = t - previous
        out[ok, t, 0] = 1
        out[ok, t, 1] = (CURB - x[ok]) / 20
        out[ok, t, 2] = 2 * right[ok] - 1
        out[ok, t, 3] = 2 * green[ok] - 1
        out[paired, t, 4] = (x[paired] - last_x[paired]) / (4 * dt[paired])
        out[paired, t, 5] = dt[paired] / 8
        previous[ok] = t
        last_x[ok] = x[ok]
        out[:, t, 6] = np.where(previous >= 0, (t - previous) / 8, 1)
    return out


def pool(g, history, semantics):
    """Lecture analytique du graphe. Pente par moindres carrés sur les positions visibles."""
    if not history:
        g = g[:, -1:]
    valid = g[:, :, 0]
    dist = g[:, :, 1] * 20
    count = valid.sum(1)
    times = np.arange(1 - g.shape[1], 1, dtype=float)
    center = (valid * times).sum(1) / count.clip(min=1)
    weights = valid * (times - center[:, None])
    speed = -(dist * weights).sum(1) / (weights**2).sum(1).clip(min=1e-6)
    latest = g.shape[1] - 1 - valid[:, ::-1].argmax(1)
    age = g.shape[1] - 1 - latest
    gap = dist[np.arange(len(g)), latest] - speed * age
    observed = (count > 0).astype(float)
    cols = [observed, (gap - 11.5) * observed]
    if history:
        cols.extend([speed, age, count])
    if semantics:
        cols.extend([g[:, :, k].sum(1) / count.clip(min=1) for k in (2, 3)])
    return np.column_stack(cols)


class TemporalGraph(nn.Module):
    """Messages propres au type de relation, somme puis mémoire du piéton."""

    def __init__(self):
        super().__init__()

        def message(n):
            return nn.Sequential(nn.Linear(n, 16), nn.SiLU(), nn.Linear(16, 16))

        self.curb = message(2)  # distance, orientation
        self.signal = message(1)  # autorisation de passage
        self.track = message(2)  # déplacement, intervalle
        self.memory = nn.GRU(18, 24, batch_first=True)
        self.readout = nn.Linear(24, 1)

    def forward(self, g):
        valid = g[:, :, 0:1]
        m = self.curb(g[:, :, 1:3]) + self.signal(g[:, :, 3:4])
        m = m + self.track(g[:, :, 4:6]) * (g[:, :, 5:6] > 0)
        seq = torch.cat([m * valid, valid, g[:, :, 6:7]], 2)
        _, last = self.memory(seq)
        return self.readout(last[0]).squeeze(-1)
