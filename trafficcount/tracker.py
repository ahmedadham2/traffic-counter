"""Multi-object tracker: constant-velocity Kalman filter per object plus
greedy nearest-centroid association with a distance gate."""
import cv2
import numpy as np


class Track:
    _next_id = 1

    def __init__(self, cx, cy):
        self.id = Track._next_id
        Track._next_id += 1
        kf = cv2.KalmanFilter(4, 2)  # state: x, y, vx, vy
        kf.transitionMatrix = np.array(
            [[1, 0, 1, 0], [0, 1, 0, 1], [0, 0, 1, 0], [0, 0, 0, 1]], np.float32)
        kf.measurementMatrix = np.array([[1, 0, 0, 0], [0, 1, 0, 0]], np.float32)
        kf.processNoiseCov = np.eye(4, dtype=np.float32) * 1e-2
        kf.measurementNoiseCov = np.eye(2, dtype=np.float32) * 4.0
        kf.errorCovPost = np.eye(4, dtype=np.float32) * 10.0
        kf.statePost = np.array([[cx], [cy], [0], [0]], np.float32)
        self.kf = kf
        self.hits = 1
        self.missed = 0
        self.trail = [(cx, cy)]
        self.box = None
        self.counted = False
        self.prev_y = cy

    def predict(self):
        p = self.kf.predict()
        return float(p[0, 0]), float(p[1, 0])

    def update(self, cx, cy, box):
        self.kf.correct(np.array([[cx], [cy]], np.float32))
        s = self.kf.statePost
        self.hits += 1
        self.missed = 0
        self.box = box
        self.trail.append((float(s[0, 0]), float(s[1, 0])))
        self.trail = self.trail[-40:]

    @property
    def pos(self):
        s = self.kf.statePost
        return float(s[0, 0]), float(s[1, 0])

    @property
    def velocity(self):
        s = self.kf.statePost
        return float(s[2, 0]), float(s[3, 0])


class Tracker:
    def __init__(self, max_dist=90, max_missed=8, min_hits=3):
        self.max_dist, self.max_missed, self.min_hits = max_dist, max_missed, min_hits
        self.tracks = []

    def step(self, boxes):
        preds = [t.predict() for t in self.tracks]
        cents = [(x + w / 2, y + h / 2) for x, y, w, h in boxes]
        pairs = sorted(
            ((np.hypot(px - cx, py - cy), ti, di)
             for ti, (px, py) in enumerate(preds) for di, (cx, cy) in enumerate(cents)))
        used_t, used_d = set(), set()
        for d, ti, di in pairs:
            if d > self.max_dist:
                break
            if ti in used_t or di in used_d:
                continue
            used_t.add(ti)
            used_d.add(di)
            self.tracks[ti].update(*cents[di], boxes[di])
        for ti, t in enumerate(self.tracks):
            if ti not in used_t:
                t.missed += 1
        for di, (cx, cy) in enumerate(cents):
            if di not in used_d:
                t = Track(cx, cy)
                t.box = boxes[di]
                self.tracks.append(t)
        self.tracks = [t for t in self.tracks if t.missed <= self.max_missed]
        return [t for t in self.tracks if t.hits >= self.min_hits and t.missed == 0]
