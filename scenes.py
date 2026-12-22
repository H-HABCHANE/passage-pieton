"""Simulateur déterministe. Une caméra fixe, un piéton, pas de données réelles."""

from dataclasses import dataclass

import numpy as np
from PIL import Image, ImageDraw

SIZE, CURB, N, HORIZON = 128, 82, 8, 5  # 5 images par seconde
OCC = (0, 2, 4)
COLORS = ("#d44827", "#06746c", "#ee9f23", "#5960b5", "#2872aa", "#be416b")
SKINS = ("#ffcc9a", "#aa6445", "#dc9264", "#754537")
WALLS = ("#d9c5a5", "#c6d3db", "#d7bdad", "#adbeb3")


@dataclass(frozen=True)
class Scene:
    x: float
    speed: float
    accel: float
    green: bool
    right: bool
    foot: int
    height: int
    shirt: str
    skin: str
    wall: str
    offset: int
    phase: float
    future_speed: float

    def position(self, t):
        if t <= 0:
            return self.x + t * self.speed + 0.5 * self.accel * t * t
        # Transition à vitesse moyenne pendant le premier pas.
        return self.x + self.speed * 0.5 + (t - 0.5) * self.future_speed

    @property
    def crosses(self):
        return int(max(self.position(t) for t in range(1, HORIZON + 1)) >= CURB)


def sample(i, stream=0, context=1.0):
    r = np.random.default_rng([812, stream, i])
    green = bool(r.integers(2))
    speed = r.uniform(-0.65, 4.6)
    right = bool(r.random() < 0.62)
    # Ni la couleur du feu ni l'orientation ne déterminent seules le futur.
    v = np.clip(
        0.75 * speed
        + context * 1.65 * (green - 0.5)
        + context * 1.6 * (right - 0.5)
        + 0.65
        + r.normal(0, 0.83),
        -1.2,
        5.8,
    )
    return Scene(
        CURB - r.uniform(5, 18),
        speed,
        r.uniform(-0.095, 0.095),
        green,
        right,
        int(r.integers(93, 101)),
        int(r.integers(42, 53)),
        r.choice(COLORS),
        r.choice(SKINS),
        r.choice(WALLS),
        int(r.integers(-12, 13)),
        r.uniform(0, 6),
        v,
    )


def frame(s, t, masked=0):
    """Image RGB. Le véhicule masque entièrement la zone du piéton en fin d'observation."""
    im = Image.new("RGB", (SIZE, SIZE), "#c5e1ea")
    d = ImageDraw.Draw(im)
    d.rectangle((0, 6, 104, 75), s.wall)
    d.rectangle((0, 6, 104, 9), "#63768a")
    for k in range(-1, 5):
        x = 26 * k + s.offset
        for y in (16, 45):
            d.rectangle((x, y, x + 14, y + 19), "#f5f2e7")
            d.rectangle((x + 2, y + 2, x + 12, y + 17), "#617b8b")
            d.rectangle((x + 2, y + 3, x + 11, y + 9), "#abc9ce")
            d.line((x + 7, y, x + 7, y + 18), "#e7e7e2")
    d.rectangle((0, 72, 127, 127), "#d0cdc3")
    for y in (80, 94, 112):
        d.line((0, y, CURB, y), "#b2b0a7")
    d.polygon([(90, 72), (127, 72), (127, 127), (72, 127)], "#46566a")
    d.line((88, 72, 70, 127), "#fff7dd", 3)
    for k in range(4):
        x = 91 + 12 * k
        d.polygon([(x, 86), (x + 6, 86), (x - 7, 109), (x - 14, 109)], "#dce0db")
    d.rectangle((110, 26, 113, 80), "#32445b")
    d.rounded_rectangle((102, 10, 121, 45), 4, "#1b2b42")
    d.ellipse((106, 14, 117, 25), "#344356" if s.green else "#ff463c")
    d.ellipse((106, 29, 117, 40), "#42efaa" if s.green else "#344356")
    x = round(s.position(t))
    y = s.foot
    top = y - s.height
    q = 1 if s.right else -1
    stride = round(2 + 5 * abs(np.sin(s.phase + t * 0.94))) if abs(s.speed) > 0.65 else 2
    dark = "#172944"
    d.ellipse((x - 10, y - 2, x + 12, y + 2), "#8e928e")
    hip = y - int(s.height * 0.40)
    for side in (-1, 1):
        a = x + side * stride
        d.line([(x, hip), (x + side * stride // 2 + q, hip + 9), (a, y - 2)], dark, 4)
        d.line((a - q, y - 1, a + 3 * q, y - 1), "#222734", 3)
    d.rounded_rectangle((x - 6, top + 13, x + 6, hip + 1), 3, s.shirt)
    d.rounded_rectangle(
        (x - 8 if q > 0 else x + 4, top + 15, x - 4 if q > 0 else x + 8, hip - 1), 2, "#304564"
    )
    d.line((x, top + 16, x + q * 3, top + 23, x + q * 7, top + 25), s.skin, 3)
    d.ellipse((x - 5, top + 2, x + 5, top + 13), s.skin)
    d.rectangle((x + q * 5, top + 8, x + q * 5, top + 9), s.skin)
    d.ellipse((x - 6, top, x + 5, top + 6), dark)
    d.line((x - q * 4, top + 4, x - q * 4, top + 10), dark, 4)
    d.line((x, top + 5, x + q * 8, top + 5), dark, 2)
    d.point((x + q * 3, top + 8), dark)
    if -masked < t <= 0:
        d.rounded_rectangle((-10, 22, 97, 118), 8, "#156378", outline="#143952", width=2)
        d.rectangle((0, 32, 93, 68), "#173548")
        for k in range(3):
            a = k * 31
            d.rectangle((a, 35, a + 27, 64), "#7193a3")
            d.polygon([(a, 35), (a + 24, 35), (a, 59)], "#9dbaca")
        d.rectangle((0, 79, 96, 85), "#f3c342")
        d.rectangle((88, 98, 95, 104), "#fff4c0")
        for a in (8, 70):
            d.ellipse((a - 10, 106, a + 10, 126), "#142736")
            d.ellipse((a - 5, 111, a + 5, 121), "#9aaab0")
    return im


def box(s, t):
    x = round(s.position(t))
    return np.array([x - 9, s.foot - s.height, x + 9, s.foot + 1], float)
