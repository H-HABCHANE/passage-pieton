from dataclasses import replace

import numpy as np
import pytest
import torch

from evaluate import interval, targets
from graph import TemporalGraph, pool, relations
from language import CAPTIONS, Aligner, patches, tensor
from observe import SPLITS, window
from scenes import CURB, HORIZON, N, box, frame, sample


def test_reproducibility_and_splits():
    assert len(set(s for s, n in SPLITS.values())) == len(SPLITS)
    assert sample(3, 1) == sample(3, 1) != sample(3, 2)
    for name in SPLITS:
        y = targets(name)
        assert len(y) == SPLITS[name][1] and 0.3 < y.mean() < 0.7


def test_future_never_rendered():
    a = replace(sample(3), x=CURB - 9, speed=1.0, future_speed=-1.0)
    b = replace(a, future_speed=5.0)
    assert not a.crosses and b.crosses
    for t in range(1 - N, 1):
        assert frame(a, t).tobytes() == frame(b, t).tobytes()
    assert frame(a, HORIZON).tobytes() != frame(b, HORIZON).tobytes()


def test_mask_is_constant_and_only_last_frames():
    for i in range(24):
        s = sample(i)
        bus = frame(s, 0, N)
        for t in range(1 - N, 1):
            assert frame(s, t, 4).tobytes() == (bus if t > -4 else frame(s, t)).tobytes()


def test_occlusion_no_pixels_or_features():
    obs = np.ones((1, N + 1, 7))
    obs[0, N, 4] = 0
    masked = window(obs, 4)
    masked2 = masked.copy()
    masked2[0, -4:, [0, 1, 2, 3, 5, 6]] = 987
    np.testing.assert_array_equal(relations(masked), relations(masked2))
    assert obs[0, N - 1, 4] == 1
    with pytest.raises(ValueError):
        window(obs, N + 1)


def test_graph_constant_speed_and_gaps():
    a = np.ones((1, N, 7))
    a[0, :, 0] = a[0, :, 2] = np.arange(50, 66, 2)
    a[0, [2, 6, 7], 4] = 0
    g = relations(a)
    assert g[0, 3, 4] == pytest.approx(0.5)
    assert g[0, 3, 5] == pytest.approx(0.25)
    assert g[0, -1, 6] == pytest.approx(0.25)
    h = pool(g, True, True)
    assert h[0, 2] == pytest.approx(2)
    assert h[0, 1] == pytest.approx(CURB - 64 - 11.5)
    assert not pool(g, False, True).any()


def test_missing_detections_keep_outputs_finite():
    g = relations(np.zeros((2, 8, 7)))
    assert np.isfinite(pool(g, True, True)).all()
    assert torch.isfinite(TemporalGraph()(torch.tensor(g))).all()


def test_caption_map_and_crop():
    s = sample(0)
    x = tensor([patches(frame(s, 0), box(s, 0))])
    assert x.shape == (1, 6, 24, 24)
    assert Aligner()(x).shape == (1, len(CAPTIONS))
    assert CAPTIONS[3] == "piéton vers droite feu vert"


def test_paired_auroc_handles_ties():
    y = np.tile([0, 1], 24)
    np.testing.assert_allclose(interval(y, y, y), 0)
    np.testing.assert_allclose(interval(y, y, np.ones(len(y))), 0.5)


def test_stress_changes_only_future():
    changes = 0
    for i in range(40):
        a, b = sample(i, 3), sample(i, 3, context=0.0)
        assert replace(a, future_speed=b.future_speed) == b
        changes += a.crosses != b.crosses
    assert changes > 0


def test_saved_models_reproduce_a_held_out_scene():
    import csv

    from detector import ROOT
    from observe import Perception
    from predict import score

    if not (ROOT / "results/predictions.csv").exists():
        pytest.skip("Modèles non entraînés")
    rows = list(csv.DictReader((ROOT / "results/predictions.csv").read_text().splitlines()))
    s = sample(4, SPLITS["test"][0])
    images = [frame(s, t, 4) for t in range(1 - N, 1)]
    reference = next(r for r in rows if r["id"] == "4" and r["masked_frames"] == "4")
    scores = score(Perception()(images)[None])
    for key, p in scores.items():
        assert float(p[0]) == pytest.approx(float(reference[key]), abs=0.002)
