"""Fixed-camera fallback. Motion candidates have no semantic class."""

import numpy as np
from .frame_detector import Frame, C
from .tracker import Track, match, center
from .video_flow import flow_centers

MODE = "YOLO + MOG2 ~5 Hz"


def overlap(a, b):
    inter = np.maximum(0, np.minimum(a[2:], b[2:]) - np.maximum(a[:2], b[:2])).prod()
    return inter / min(np.prod(a[2:] - a[:2]), np.prod(b[2:] - b[:2]))


class Rescue:
    def __init__(self, *, mog=True, flow=True, baseline=True):
        self.mog, self.flow, self.baseline = mog, flow, baseline
        self.axis = 0
        self.extra = []
        self.bg = Frame("MOG2", learning=0.01)
        self.previous = []
        self.events = [[], []]
        self.states = {}
        self.calls = 0

    # Propose foreground boxes for regions poorly covered by detections.
    def proposals(self, gray, boxes):
        candidates = self.bg.detect(gray, max_area=gray.size * 0.4)
        # Widespread foreground is unreliable under camera shake or lighting changes.
        if len(candidates) > 12:
            return []
        extra = []
        for b in candidates:
            w, h = b[2:] - b[:2]
            if (
                min(w, h) < 8
                or not 0.002 <= w * h / gray.size <= 0.32
                or not 0.35 <= w / h <= 4
            ):
                continue
            if all(overlap(a, b) < 0.35 for a in boxes + extra):
                extra.append(b)
        return extra

    def step(self, m, boxes, gray, t):

        def crossing(side, a, b, k, source):
            direction = m.zone.crossing(a, b, gray.shape)
            if direction:
                self.events[side].append(
                    (m.index + 1, direction, float(b[1 - self.axis]), k, source)
                )
            return direction

        extra = []
        if m.detected:
            self.calls += 1
            for i, j in match(self.previous, boxes, C["gate"]) if self.baseline else []:
                crossing(0, center(self.previous[i]), center(boxes[j]), j, "YOLO")
            self.previous = boxes
            extra = (
                [b for b in self.proposals(gray, boxes) if m.zone.allows(b, gray.shape)]
                if self.mog
                else []
            )
            if self.baseline:
                m.left.tr.active = {i: Track(b, t) for i, b in enumerate(boxes)}
        self.extra = extra
        m.left.tr.time = t
        m.left.tracks = {i: b for i, b in enumerate(self.previous)}
        m.flow = (
            flow_centers(m.previous, gray, m.tr, continuous=True) if self.flow else {}
        )
        m.previous = gray
        m.tracks = m.tr.step(boxes + extra, t, flow=m.flow)
        # Drop small foreground fragments that have moved inside a larger
        # track. Never suppress a YOLO-confirmed target this way.
        for k, tr in list(m.tr.active.items()):
            if not m.zone.allows(tr.box, gray.shape):
                del m.tr.active[k]
                del m.tracks[k]
                continue
            if getattr(tr, "has_yolo", False) or (
                tr.seen == t and tr.measurement_index < len(boxes)
            ):
                continue
            if any(
                other.size.prod() > 2 * tr.size.prod()
                and overlap(tr.box, other.box) > 0.8
                for other in m.tr.active.values()
            ):
                del m.tr.active[k]
                del m.tracks[k]
        m.used = m.flow.keys() & m.tracks.keys()
        self.states = {}
        for k, tr in m.tr.active.items():
            measured = tr.seen == t
            if measured:
                source = "YOLO" if tr.measurement_index < len(boxes) else "MOG2"
                tr.observations = getattr(tr, "observations", 0) + 1
                tr.has_yolo = getattr(tr, "has_yolo", False) or source == "YOLO"
            else:
                source = "FLOW" if k in m.used else "PREDICT"
            self.states[k] = source
            if len(tr.path) == 1:
                tr.anchor = tr.x[:2].copy()
                tr.counted = set()
                tr.flow_hits = 0
            if source == "PREDICT":
                continue
            if source == "FLOW":
                tr.flow_hits += 1
            if not tr.has_yolo and tr.observations < 2 and tr.flow_hits < 2:
                continue
            direction = 1 if tr.x[self.axis] > tr.anchor[self.axis] else -1
            if direction not in tr.counted and crossing(
                1, tr.anchor, tr.x[:2], k, "YOLO" if tr.has_yolo else "MOG2"
            ):
                tr.counted.add(direction)
            tr.anchor = tr.x[:2].copy()
        for j, side in enumerate((m.left, m)):
            side.crossings = sum(e[1] < 0 for e in self.events[j])
            side.rightward = len(self.events[j]) - side.crossings
            side.pending = {}
