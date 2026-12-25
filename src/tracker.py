import numpy as np
from scipy.optimize import linear_sum_assignment
from .frame_detector import C


def center(b):
    return (b[:2] + b[2:]) / 2


def iou(a, b):
    wh = np.maximum(0, np.minimum(a[2:], b[2:]) - np.maximum(a[:2], b[:2]))
    inter = wh[0] * wh[1]
    return inter / (np.prod(a[2:] - a[:2]) + np.prod(b[2:] - b[:2]) - inter)


def match(a, b, gate=0.5):
    if not a or not b:
        return []
    scores = np.array([[iou(x, y) for y in b] for x in a])
    valid = scores >= gate
    rows, cols = linear_sum_assignment(
        -valid.astype(float) * (scores + min(scores.shape) + 1)
    )
    return [(i, j) for i, j in zip(rows, cols) if valid[i, j]]


class Track:
    def __init__(self, b, t):
        self.x = np.r_[center(b), 0.0, 0.0]
        self.P = np.diag([4.0, 4.0, 40000.0, 40000.0])
        self.size = b[2:] - b[:2]
        self.path = [center(b)]
        self.seen = t

    def predict(self, dt):
        F = np.eye(4)
        F[:2, 2:] = np.eye(2) * dt
        self.x = F @ self.x
        self.P = F @ self.P @ F.T + np.diag([1, 1, 400, 400]) * dt

    def update(self, b, t):
        K = self.P[:, :2] @ np.linalg.inv(self.P[:2, :2] + np.eye(2) * 4)
        self.x += K @ (center(b) - self.x[:2])
        self.P -= K @ self.P[:2]
        self.size = 0.6 * (b[2:] - b[:2]) + 0.4 * self.size
        self.seen = t
        self.path.append(self.x[:2].copy())

    @property
    def box(self):
        return np.r_[self.x[:2] - self.size / 2, self.x[:2] + self.size / 2]


class Tracker:
    def __init__(self, interval=None):
        self.interval = interval
        self.bounds = None
        self.trace = None
        self.active = {}
        self.serial = 0
        self.time = 0

    def step(self, boxes, t, disabled=False, *, flow=None):
        if t < self.time:
            raise ValueError("time reversal")
        self.active = {
            k: v
            for k, v in self.active.items()
            if not disabled
            and t - v.seen
            <= (2 * self.interval + 1e-8 if self.interval else C["max_gap"])
        }
        for key, tr in self.active.items():
            dt = t - self.time
            if self.interval:
                # Same acceleration allowance on both branches. Flow measures
                # velocity, so relative shifts do not become absolute fixes.
                tr.P[2:, 2:] += np.eye(2) * 400**2 * dt
                if dt and flow and key in flow:
                    velocity = (flow[key] - tr.x[:2]) / dt
                    if self.bounds is not None:
                        # At a clipped edge only one side of the visible box moves.
                        lo, hi = np.split(tr.box, 2)
                        edge = (lo <= 2) | (hi >= self.bounds[:2] - 2)
                        velocity[edge] *= 0.5
                    gain = tr.P[:, 2:] @ np.linalg.inv(
                        tr.P[2:, 2:] + np.eye(2) * (2 / dt) ** 2
                    )
                    tr.x += gain @ (velocity - tr.x[2:])
                    tr.P -= gain @ tr.P[2:]
                tr.predict(dt)
                if self.bounds is not None:
                    b = tr.box
                    clipped = np.clip(b, 0, self.bounds)
                    size = clipped[2:] - clipped[:2]
                    if min(size) > 2 and not np.array_equal(b, clipped):
                        tr.x[:2] = center(clipped)
                        tr.size = size
                continue
            tr.predict(dt)
            if flow and key in flow:
                # A relative displacement is less reliable than a new detection.
                gain = tr.P[:, :2] @ np.linalg.inv(tr.P[:2, :2] + np.eye(2) * 9)
                tr.x += gain @ (flow[key] - tr.x[:2])
                tr.P -= gain @ tr.P[:2]
        self.time = t
        if self.trace is not None:
            self.trace.update({k: v.box.copy() for k, v in self.active.items()})
        tracks = list(self.active.values())
        used = set()
        for i, j in match([tr.box for tr in tracks], boxes, C["gate"]):
            tracks[i].measurement_index = j
            tracks[i].update(boxes[j], t)
            used.add(j)
        for j, b in enumerate(boxes):
            if j not in used:
                self.serial += 1
                self.active[self.serial] = Track(b, t)
                self.active[self.serial].measurement_index = j
        if self.interval:
            for tr in self.active.values():
                if tr.seen != t:
                    tr.path.append(tr.x[:2].copy())
            return {k: v.box for k, v in self.active.items()}
        return {k: v.box for k, v in self.active.items() if v.seen == t}
