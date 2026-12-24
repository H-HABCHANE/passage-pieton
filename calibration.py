"""Local chessboard calibration for a fixed pedestrian observation camera."""

import json
from dataclasses import asdict, dataclass

import cv2 as cv
import numpy as np

PATTERN = (9, 6)
MIN_VIEWS = 8


def board_svg():
    """A4 landscape. Print at actual size, check the edge with a ruler."""
    squares = "".join(
        f'<rect x="{23.5 + 25 * x}" y="{17.5 + 25 * y}" width="25" height="25"/>'
        for y in range(7)
        for x in range(10)
        if not (x + y) % 2
    )
    return (
        '<svg xmlns="http://www.w3.org/2000/svg" width="297mm" height="210mm" '
        'viewBox="0 0 297 210"><rect width="297" height="210" fill="white"/>' + squares + "</svg>"
    )


@dataclass
class Calibration:
    size: list[int]
    matrix: list[list[float]]
    distortion: list[float]
    rms: float
    errors: list[float]
    square_mm: float
    synthetic: bool = False

    def dumps(self):
        return json.dumps(asdict(self), allow_nan=False, indent=2)

    @classmethod
    def load(cls, content):
        try:
            item = cls(**json.loads(content))
            k, d = np.asarray(item.matrix, float), np.asarray(item.distortion, float)
            if (
                len(item.size) != 2
                or not all(type(i) is int and i > 0 for i in item.size)
                or k.shape != (3, 3)
                or d.shape != (5,)
                or not np.isfinite(k).all()
                or not np.isfinite(d).all()
                or not np.array_equal(k[2], [0, 0, 1])
                or k[0, 0] <= 0
                or k[1, 1] <= 0
                or type(item.synthetic) is not bool
            ):
                raise ValueError
            return item
        except (ValueError, KeyError, TypeError, OverflowError) as exc:
            raise ValueError("Fichier de calibration invalide.") from exc

    def correct(self, image):
        if list(image.shape[1::-1]) != self.size:
            raise ValueError("La vidéo doit avoir la résolution exacte de la calibration.")
        return cv.undistort(image, np.array(self.matrix, float), np.array(self.distortion, float))


def corners(photo):
    image = cv.imdecode(np.frombuffer(photo, dtype=np.uint8), cv.IMREAD_GRAYSCALE)
    if image is None:
        raise ValueError("Photo illisible.")
    ok, points = cv.findChessboardCornersSB(image, PATTERN)
    return image.shape[1::-1], points if ok else None


def calibrate(photos, square_mm=25.0, synthetic=False):
    if not np.isfinite(square_mm) or square_mm <= 0:
        raise ValueError("Taille de case invalide.")
    size, views, accepted = None, [], []
    for i, photo in enumerate(photos):
        shape, points = corners(photo)
        if size and size != shape:
            raise ValueError("Toutes les vues doivent avoir la même résolution.")
        size = shape
        if points is None:
            continue
        if any(
            min(np.linalg.norm(points - order, axis=-1).mean() for order in (v, v[::-1]))
            < 0.01 * min(shape)
            for v in views
        ):
            continue
        views.append(points)
        accepted.append(i)
    if len(views) < MIN_VIEWS:
        raise ValueError(
            f"{len(views)} vue(s) distincte(s) détectée(s) sur {len(photos)}. "
            f"Il en faut {MIN_VIEWS}. Varie les angles et garde la mire entière."
        )
    grid = np.zeros((np.prod(PATTERN), 3), np.float32)
    grid[:, :2] = np.mgrid[: PATTERN[0], : PATTERN[1]].T.reshape(-1, 2) * square_mm
    rms, k, distortion, rotations, translations = cv.calibrateCamera(
        [grid] * len(views), views, size, None, None, flags=cv.CALIB_FIX_K3
    )
    if (
        not np.isfinite(rms)
        or not np.isfinite(distortion).all()
        or not np.isfinite(k).all()
        or not (0 < k[0, 2] < size[0] and 0 < k[1, 2] < size[1])
        or not 0.2 * max(size) < min(k[0, 0], k[1, 1]) <= max(k[0, 0], k[1, 1]) < 8 * max(size)
    ):
        raise ValueError("Géométrie instable. Ajoute des vues inclinées sur plusieurs axes.")
    errors = []
    for v, rot, trans in zip(views, rotations, translations):
        fitted = cv.projectPoints(grid, rot, trans, k, distortion)[0]
        errors.append(
            float(np.sqrt(((fitted.reshape(-1, 2) - v.reshape(-1, 2)) ** 2).sum(axis=-1).mean()))
        )
    return Calibration(
        list(size),
        k.tolist(),
        distortion.ravel().tolist(),
        float(rms),
        errors,
        float(square_mm),
        synthetic,
    ), accepted


def demo_photos():
    """Known pinhole camera, 12 tilted planes. For testing only."""
    board = np.kron(
        (np.indices((7, 10)).sum(axis=0) % 2).astype(np.uint8), np.full((60, 60), 255, np.uint8)
    )
    src = np.float32([[0, 0], [600, 0], [600, 420], [0, 420]])
    plane = np.column_stack(((src - [300, 210]) * (25 / 60), np.zeros(4)))
    camera = np.array([[740.0, 0, 320], [0, 750.0, 240], [0, 0, 1.0]])
    out = []
    for i in range(12):
        t = i * np.pi / 6
        rot = np.array([0.38 * np.sin(t), 0.42 * np.cos(t), 0.16 * np.sin(2 * t)])
        translation = np.array([50 * np.sin(2 * t), 40 * np.cos(t), 525 + 50 * np.cos(3 * t)])
        dst = cv.projectPoints(plane, rot, translation, camera, None)[0].astype(np.float32)
        h = cv.getPerspectiveTransform(src, dst.reshape(4, 2))
        img = cv.warpPerspective(board, h, (640, 480), borderValue=255)
        out.append(cv.imencode(".png", cv.GaussianBlur(img, (3, 3), 0.6))[1].tobytes())
    return out
