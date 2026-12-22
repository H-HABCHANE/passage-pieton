"""Entraînement YOLOv8n sur un flux indépendant de la tâche de prédiction."""

import os
from dataclasses import replace
from pathlib import Path

import numpy as np

from scenes import SIZE, box, frame, sample

ROOT = Path(__file__).resolve().parent
os.environ.setdefault("YOLO_CONFIG_DIR", str(ROOT / ".cache/yolo"))
os.environ.setdefault("YOLO_OFFLINE", "true")


def dataset(path):
    rng = np.random.default_rng(42)
    for stream, (part, count) in enumerate([("train", 384), ("val", 96)], start=81):
        for d in ("images", "labels"):
            (path / d / part).mkdir(exist_ok=True, parents=True)
        for i in range(count):
            s = replace(sample(i, stream), x=rng.uniform(13, 86))
            neg = i % 6 == 0
            frame(s, 0, int(neg)).save(path / "images" / part / f"{i}.png")
            left, t, r, b = box(s, 0) / SIZE
            line = "" if neg else f"0 {(left + r) / 2} {(t + b) / 2} {r - left} {b - t}\n"
            (path / "labels" / part / f"{i}.txt").write_text(line)
    spec = path / "data.yaml"
    spec.write_text(f"path: {path}\ntrain: images/train\nval: images/val\nnames: [pedestrian]\n")
    return spec


def train():
    import shutil

    from ultralytics import YOLO

    data = dataset(ROOT / ".cache/data")
    model = YOLO("yolov8n.yaml")
    model.train(
        data=str(data),
        epochs=16,
        imgsz=SIZE,
        batch=32,
        device="cpu",
        workers=0,
        optimizer="AdamW",
        lr0=0.003,
        warmup_epochs=1,
        pretrained=False,
        project=str(ROOT / ".cache"),
        name="detect",
        exist_ok=True,
        mosaic=0,
        scale=0.04,
        translate=0.03,
        fliplr=0.0,
        amp=False,
        plots=False,
        seed=7,
        cache=False,
        verbose=False,
    )
    (ROOT / "models").mkdir(exist_ok=True)
    shutil.copyfile(model.trainer.best, ROOT / "models/people.pt")
    (ROOT / "results").mkdir(exist_ok=True)
    shutil.copyfile(model.trainer.csv, ROOT / "results/detector.csv")


if __name__ == "__main__":
    train()
