"""Offline video measurements for one walker and a stationary camera."""

import csv
import hashlib
import io
import re
from dataclasses import dataclass, replace
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2 as cv
import numpy as np
from PIL import Image, ImageDraw

from scenes import HORIZON, N, frame, sample
from transfer import infer

HZ = 5


@dataclass
class Clip:
    empty: np.ndarray
    past: list[np.ndarray]
    future: list[np.ndarray]
    fps: float
    key: str


def demo_video():
    """A short, silent MJPEG test clip exercising the real decoder."""
    s = sample(16, 3)
    with TemporaryDirectory() as temp:
        path = str(Path(temp) / "example.avi")
        writer = cv.VideoWriter(path, cv.VideoWriter_fourcc(*"MJPG"), HZ, (384, 384))
        if not writer.isOpened():
            raise ValueError("Encodeur MJPEG indisponible.")
        try:
            frames = [frame(replace(s, x=-80), 0)]
            frames += [frame(s, t) for t in range(1 - N, HORIZON + 1)]
            for image in frames:
                rgb = np.asarray(image.resize((384, 384), Image.Resampling.NEAREST))
                writer.write(cv.cvtColor(rgb, cv.COLOR_RGB2BGR))
        finally:
            writer.release()
        return Path(path).read_bytes()


def decode(content, first=0.2, calibration=None):
    """Frame 0 is an empty reference, then 8 observations and 5 frames for manual labels."""
    if not content or not 0.2 <= first <= 60:
        raise ValueError("Fichier vide ou début hors de l’intervalle de 0,2 à 60 secondes.")
    with TemporaryDirectory() as temp:
        path = Path(temp) / "clip.video"
        path.write_bytes(content)
        capture = cv.VideoCapture(str(path), cv.CAP_FFMPEG)
        try:
            fps = capture.get(cv.CAP_PROP_FPS)
            if not capture.isOpened() or not HZ <= fps <= 240:
                raise ValueError("Vidéo illisible ou cadence hors de 5 à 240 images/s.")
            start = round(first * fps)
            indices = [0] + [start + round(i * fps / HZ) for i in range(N + HORIZON)]
            images = []
            for index in range(indices[-1] + 1):
                if not capture.grab():
                    break
                if index != indices[len(images)]:
                    continue
                ok, image = capture.retrieve()
                if not ok:
                    break
                h, w = image.shape[:2]
                if (
                    w * h > 4096 * 2160
                    or min(w, h) < 64
                    or (images and images[0].shape != image.shape)
                ):
                    raise ValueError("Résolution trop grande, trop petite ou variable.")
                if calibration is not None:
                    if calibration.synthetic:
                        raise ValueError("La calibration de démonstration est réservée au test.")
                    image = calibration.correct(image)
                images.append(cv.cvtColor(image, cv.COLOR_BGR2RGB))
            if len(images) != len(indices):
                raise ValueError(
                    f"Clip trop court. Prévoir au moins {((indices[-1] + 1) / fps):.2f} s."
                )
        finally:
            capture.release()
    return Clip(
        images[0], images[1 : N + 1], images[N + 1 :], fps, hashlib.sha256(content).hexdigest()
    )


def measure(empty, past, line, threshold=35, direction=1):
    """Estimate a silhouette per visible frame. Reject absent or ambiguous components."""
    h, w = empty.shape[:2]
    if len(past) != N or direction not in (-1, 1) or not 0 < line < w or not 1 <= threshold <= 255:
        raise ValueError("Fenêtre, ligne, sens ou seuil incorrect.")
    k = max(3, (min(w, h) // 100) | 1)
    kernel = cv.getStructuringElement(cv.MORPH_ELLIPSE, (k, k))
    boxes = []
    for i, image in enumerate(past):
        delta = cv.absdiff(empty, image).max(axis=2)
        mask = np.uint8(delta >= threshold)
        mask = cv.morphologyEx(mask, cv.MORPH_OPEN, kernel)
        mask = cv.morphologyEx(mask, cv.MORPH_CLOSE, kernel, iterations=2)
        stats = cv.connectedComponentsWithStats(mask)[2][1:]
        valid = [
            (int(x), int(y), int(bw), int(bh))
            for x, y, bw, bh, area in stats
            if h * 0.1 <= bh <= h * 0.98 and 0.09 <= bw / bh <= 1.15 and area > 0.0007 * w * h
        ]
        if len(valid) != 1:
            raise ValueError(
                f"Image {i + 1} sur 8, {len(valid)} silhouettes plausibles. "
                "Vérifie le fond, l’éclairage, le seuil et le début du clip."
            )
        boxes.append(valid[0])
    x = np.array([left + (width - 1) / 2 for left, _, width, _ in boxes])
    # Only the first four measurements are visible under every mask.
    scale = 47 / np.median([height for *_, height in boxes[:4]])
    gaps = direction * (line - x) * scale
    if gaps[-1] <= 0:
        raise ValueError("Le centre est déjà au-delà de la ligne. Vérifie le sens ou le début.")
    return boxes, gaps


def score_clip(gaps, hidden):
    scores, margin = infer(np.array([gaps]), hidden)
    return float(scores[0]), bool(margin[0] >= 0)


def sheet(frames, line, boxes=None):
    """A contact sheet. No future frames are passed to the estimator."""
    width = 300
    height = min(320, round(width * frames[0].shape[0] / frames[0].shape[1]))
    cols = 4 if boxes else 5
    output = Image.new(
        "RGB", ((width + 4) * cols, (height + 4) * ((len(frames) + cols - 1) // cols)), "#fbfaf6"
    )
    for i, array in enumerate(frames):
        im = Image.fromarray(array)
        pen = ImageDraw.Draw(im)
        stroke = max(1, round(im.width / 140))
        pen.line((line, 0, line, im.height), "#ffba32", stroke)
        if boxes:
            x, y, w, h = boxes[i]
            pen.rectangle((x, y, x + w - 1, y + h - 1), outline="#00efce", width=stroke)
        im.thumbnail((width, height))
        output.paste(
            im, ((width + 4) * (i % cols) + (width - im.width) // 2, (height + 4) * (i // cols))
        )
    return output


SETTINGS = ["start_s", "line_px", "threshold", "direction", "profile_sha256"]
FIELDS = ["clip_sha256", "hidden", "score", "label", "constant_velocity", *SETTINGS]


def export_csv(records):
    output = io.StringIO()
    writer = csv.DictWriter(output, fieldnames=FIELDS)
    writer.writeheader()
    writer.writerows(records)
    return output.getvalue()


def read_csv(text):
    """One file per independent clip, one label per file, one row per masking condition."""
    reader = csv.DictReader(io.StringIO(text))
    if reader.fieldnames != FIELDS:
        raise ValueError("En-tête CSV incorrect.")
    seen, metadata, output = set(), {}, []
    for r in reader:
        key = r["clip_sha256"]
        config = tuple(r[name] for name in ["label", *SETTINGS])
        if (
            None in r
            or None in r.values()
            or not re.fullmatch("[0-9a-f]{64}", key)
            or r["hidden"] not in {"0", "2", "4"}
            or r["label"] not in {"0", "1"}
            or r["constant_velocity"] not in {"0", "1"}
            or not 0 <= float(r["score"]) <= 1
            or (key, r["hidden"]) in seen
            or metadata.setdefault(key, config) != config
            or not 0.2 <= float(r["start_s"]) <= 60
            or not 1 <= int(r["line_px"]) < 65536
            or not 5 <= int(r["threshold"]) <= 160
            or r["direction"] not in {"-1", "1"}
            or not re.fullmatch(r"[0-9a-f]{64}|none", r["profile_sha256"])
        ):
            raise ValueError("Valeur incorrecte, doublon ou annotation contradictoire.")
        seen.add((key, r["hidden"]))
        output.append(
            dict(
                clip_sha256=key,
                hidden=int(r["hidden"]),
                score=float(r["score"]),
                label=int(r["label"]),
                constant_velocity=int(r["constant_velocity"]),
                start_s=float(r["start_s"]),
                line_px=int(r["line_px"]),
                threshold=int(r["threshold"]),
                direction=int(r["direction"]),
                profile_sha256=r["profile_sha256"],
            )
        )
    if not output:
        raise ValueError("Le fichier ne contient aucune mesure.")
    return output
