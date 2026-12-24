import json
from pathlib import Path

import cv2 as cv
import numpy as np
import pytest

from calibration import Calibration, board_svg, calibrate, demo_photos
from clips import decode, demo_video, export_csv, measure, read_csv, score_clip
from transfer import (
    ROOT,
    benchmark,
    eth_windows,
    infer,
    load_eth,
    markdown,
    metrics,
    synthetic_windows,
)


@pytest.fixture(scope="module")
def images():
    return demo_photos()


@pytest.fixture(scope="module")
def video_bytes():
    return demo_video()


def test_calibration_reconstructs_known_camera(images):
    assert board_svg().count("<rect") == 36
    profile, ids = calibrate(images + [images[0]], synthetic=True)
    assert ids == list(range(12))
    assert profile.rms < 0.4
    assert np.sqrt(np.mean(np.square(profile.errors))) == pytest.approx(profile.rms, abs=1e-4)
    np.testing.assert_allclose(np.diag(profile.matrix)[:2], [740, 750], rtol=0.02)
    assert Calibration.load(profile.dumps()) == profile
    assert profile.correct(np.zeros((480, 640, 3), np.uint8)).shape == (480, 640, 3)
    with pytest.raises(ValueError, match="résolution"):
        profile.correct(np.ones((320, 240)))
    with pytest.raises(ValueError, match="démonstration"):
        decode(demo_video(), calibration=profile)


def test_calibration_checks_inputs(images):
    with pytest.raises(ValueError, match="distincte"):
        calibrate([images[0]] * 8)
    other = cv.imencode(".png", np.zeros((128, 128), np.uint8))[1].tobytes()
    with pytest.raises(ValueError, match="résolution"):
        calibrate([images[0], other])
    with pytest.raises(ValueError, match="invalide"):
        Calibration.load('{"matrix":[]}')
    with pytest.raises(ValueError, match="illisible"):
        calibrate([b"abc"])


def test_video_roundtrip_calibration_and_mirror(video_bytes):
    clip = decode(video_bytes)
    assert len(clip.future) == 5 and len(clip.past) == 8
    boxes, gaps = measure(clip.empty, clip.past, 246)
    assert len(boxes) == 8 and 5 < gaps[-1] < 18
    _, mirrored = measure(
        clip.empty[:, ::-1], [i[:, ::-1] for i in clip.past], 383 - 246, direction=-1
    )
    np.testing.assert_allclose(mirrored, gaps, atol=0.5)
    assert 0 < score_clip(gaps, 0)[0] < 1
    profile = Calibration(
        [384, 384], [[300, 0, 192], [0, 300, 192], [0, 0, 1]], [0.0] * 5, 0.0, [], 25.0
    )
    processed = decode(video_bytes, calibration=profile)
    np.testing.assert_array_equal(processed.past, clip.past)
    with pytest.raises(ValueError, match="déjà"):
        measure(clip.empty, clip.past, 2)


def test_unusable_video_is_rejected(video_bytes):
    with pytest.raises(ValueError, match="court"):
        decode(video_bytes, first=1.0)
    with pytest.raises(ValueError, match="illisible"):
        decode(b"bad video")
    empty = np.zeros((100, 100, 3), np.uint8)
    with pytest.raises(ValueError, match="0 silhouettes"):
        measure(empty, [empty] * 8, 75)
    two = empty.copy()
    two[15:80, 5:18] = two[15:80, 50:62] = 255
    with pytest.raises(ValueError, match="2 silhouettes"):
        measure(empty, [two] * 8, 75)


def test_visibility_mask_and_future_independence():
    data = np.array([[6 * i, 1, 5.2 + 0.1 * i] for i in range(10)])
    x, future = eth_windows(data)
    assert x.shape == (1, 8) and future.shape == (1, 5)
    assert x[0, -1] == pytest.approx(5.6)
    assert future[0, -1] == pytest.approx(5.85)
    data[5:, 2] += 100
    x2, f2 = eth_windows(data)
    assert not np.array_equal(future, f2)
    np.testing.assert_array_equal(x, x2)
    x2[:, -4:] = 100
    np.testing.assert_array_equal(infer(x, 4), infer(x2, 4))
    with pytest.raises(ValueError):
        infer(np.hstack([x, future]))
    data[4, 0] += 1
    with pytest.raises(ValueError):
        eth_windows(data)


def test_missing_class_is_not_perfect():
    assert metrics([1, 1], [0.8, 0.2])["auc"] is None
    assert metrics([0, 1], [0.1, 0.4])["fn"] == 1
    for bad in [float("nan"), -1, 2]:
        with pytest.raises(ValueError):
            metrics([0], [bad])


def test_synthetic_reference_and_saved_summary():
    summary = json.loads((ROOT / "results/transfer.json").read_text())
    assert len(summary["rows"]) == 9
    x, y = synthetic_windows()
    assert x.shape == (384, 8)
    for r in summary["rows"][:3]:
        p, _ = infer(x, r["hidden"])
        for k, v in metrics(y, p).items():
            assert v == pytest.approx(r[k])
    assert markdown(summary) == (ROOT / "results/transfer.md").read_text()
    local = ROOT / ".cache/eth.txt"
    if local.is_file():
        assert benchmark(load_eth(local)) == summary


def test_reject_modified_trajectory_source(tmp_path):
    bad = tmp_path / "eth.txt"
    bad.write_text("0 1 2\n0 2 3\n")
    with pytest.raises(ValueError, match="inattendu"):
        load_eth(bad)


def test_csv_roundtrip_and_integrity():
    r = dict(
        clip_sha256="b" * 64,
        hidden=0,
        score=0.6,
        label=1,
        constant_velocity=0,
        start_s=0.2,
        line_px=246,
        threshold=35,
        direction=1,
        profile_sha256="none",
    )
    others = [dict(r, hidden=2), dict(r, hidden=4)]
    assert read_csv(export_csv([r] + others)) == [r] + others
    for bad in [
        r,
        dict(r, hidden=4, label=0),
        dict(r, hidden=4, score=float("nan")),
        dict(r, hidden=1),
    ]:
        with pytest.raises(ValueError):
            read_csv(export_csv([r, bad]))


def test_streamlit_workflow(video_bytes):
    from streamlit.testing.v1 import AppTest

    at = AppTest.from_file(str(Path(ROOT) / "app.py"), default_timeout=45).run()
    assert not at.exception and at.metric[1].value == "61"
    at.radio[1].set_value(4).run()
    assert at.metric[2].value == "10 / 16"
    at.radio[0].set_value("Calibrer la caméra").run()
    at.button[0].click().run()
    assert not at.exception and at.metric[0].value == "12"
    at.radio[0].set_value("Analyser un clip").run()
    assert not at.exception and len(at.metric) == 3
    at.radio[1].set_value("Mon fichier").run()
    at.get("file_uploader")[0].upload("test.avi", video_bytes, "video/x-msvideo").run()
    assert not at.exception and not at.metric
    at.radio[2].set_value("Non").run()
    assert not at.exception and len(at.metric) == 3
    at.button[0].click().run()
    at.button[0].click().run()
    assert len(at.session_state["records"]) == 3
    saved = at.session_state["records"]
    assert read_csv(export_csv(saved)) == saved
    at.radio[0].set_value("Mes essais").run()
    assert not at.exception and len(at.table) == 1
    at.button[0].click().run()
    assert not at.session_state["records"]
    at.get("file_uploader")[0].upload("essais.csv", export_csv(saved).encode(), "text/csv").run()
    at.button[0].click().run()
    assert not at.exception and at.session_state["records"] == saved
