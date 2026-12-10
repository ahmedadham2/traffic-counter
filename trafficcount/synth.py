"""Synthetic top-down road scene with known ground truth.

Lets anyone run and verify the counter with no downloads and no private footage.
Cars are drawn rectangles on a noisy road with lane markings and brightness flicker.
"""
from dataclasses import dataclass
import numpy as np
import cv2

W, H = 960, 540
LANES_X = [150, 290, 430, 570, 710, 850]  # lane centres; first 3 go down, last 3 go up
LANE_DIR = ["down", "down", "down", "up", "up", "up"]


@dataclass
class Car:
    lane: int
    y: float
    speed: float
    w: int
    h: int
    color: tuple

    @property
    def x(self):
        return LANES_X[self.lane]


def _background(rng):
    bg = np.full((H, W, 3), 92, np.uint8)
    cv2.rectangle(bg, (60, 0), (W - 60, H), (78, 78, 78), -1)
    for x in (80, 220, 360, 500, 640, 780, 920):
        for y in range(0, H, 60):
            if x == 500:
                continue
            cv2.line(bg, (x, y), (x, y + 30), (200, 200, 200), 2)
    cv2.line(bg, (500 - 4, 0), (500 - 4, H), (60, 190, 230), 3)
    cv2.line(bg, (500 + 4, 0), (500 + 4, H), (60, 190, 230), 3)
    bg = bg.astype(np.int16) + rng.integers(-3, 4, bg.shape, dtype=np.int16)
    return np.clip(bg, 0, 255).astype(np.uint8)


def _draw_car(img, car):
    x, y = int(car.x), int(car.y)
    x0, y0, x1, y1 = x - car.w // 2, y - car.h // 2, x + car.w // 2, y + car.h // 2
    cv2.rectangle(img, (x0, y0), (x1, y1), car.color, -1)
    cv2.rectangle(img, (x0 + 5, y0 + car.h // 5), (x1 - 5, y0 + car.h // 2), (50, 50, 50), -1)
    cv2.rectangle(img, (x0, y0), (x1, y1), (20, 20, 20), 1)


def generate(n_frames=900, seed=7, spawn_rate=0.022, min_gap=170, fps=25):
    """Yield (frame_bgr, truth) for each frame.

    truth is a dict with cumulative ground-truth crossings of the counting line
    (y = H // 2) per direction, so a counter can be scored exactly.
    """
    rng = np.random.default_rng(seed)
    bg = _background(rng)
    cars, truth = [], {"down": 0, "up": 0}
    line_y = H // 2
    palette = [(40, 40, 200), (200, 80, 30), (30, 160, 60), (210, 210, 210),
               (30, 30, 30), (0, 190, 230), (150, 40, 150)]
    for _ in range(n_frames):
        for lane in range(6):
            going_down = LANE_DIR[lane] == "down"
            in_lane = [c for c in cars if c.lane == lane]
            start = -60.0 if going_down else H + 60.0
            clear = all(abs(c.y - start) > min_gap for c in in_lane)
            if clear and rng.random() < spawn_rate:
                spd = rng.uniform(3.5, 7.5) * (1 if going_down else -1)
                cars.append(Car(lane, start, spd, int(rng.integers(50, 66)),
                                int(rng.integers(95, 125)),
                                palette[int(rng.integers(len(palette)))]))
        # car following: no overtaking inside a lane, keep a visible gap
        for lane in range(6):
            sign = 1 if LANE_DIR[lane] == "down" else -1
            lane_cars = sorted((c for c in cars if c.lane == lane), key=lambda c: -sign * c.y)
            for lead, foll in zip(lane_cars, lane_cars[1:]):
                gap = abs(lead.y - foll.y)
                if gap < min_gap and abs(foll.speed) > abs(lead.speed):
                    foll.speed = lead.speed
        frame = bg.copy()
        for c in cars:
            prev = c.y
            c.y += c.speed
            if (prev < line_y <= c.y):
                truth["down"] += 1
            if (prev > line_y >= c.y):
                truth["up"] += 1
            _draw_car(frame, c)
        cars = [c for c in cars if -150 < c.y < H + 150]
        f = frame.astype(np.int16) + rng.integers(-4, 5, frame.shape, dtype=np.int16)
        f += int(rng.integers(-2, 3))  # slight global brightness flicker
        yield np.clip(f, 0, 255).astype(np.uint8), dict(truth)
