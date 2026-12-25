import sys
from types import SimpleNamespace as NS
import numpy as np, cv2
from src.tracker import Tracker, match, center, iou
from src.motion_rescue import Rescue, overlap
from scipy.optimize import linear_sum_assignment
from .core import KF, observe, associate

sys.path.insert(0, "results/sparse/lib")


class Memory:
    def __init__(self, c, axis):
        self.c = c
        self.axis = axis
        self.history = {}
        self.events = []
        self.blocked = []
        self.counted = set()

    def add(self, k, b, t):
        self.history.setdefault(k, []).append((t, *center(b)))

    def cross(self, k, b, i, t, sign, cls, position, source):
        # Count each track at most once in each direction.
        if not sign or (k, sign) in self.counted:
            return
        self.counted.add((k, sign))
        h = self.history[k]
        dt = t - h[max(0, len(h) - 4)][0]
        v = (np.array(h[-1][1:]) - h[max(0, len(h) - 4)][1:]) / max(dt, 1e-9)
        e = dict(
            timestamp=t,
            frame_index=i + 1,
            track_id=k,
            crossing_position=float(position),
            direction=sign,
            velocity=v,
            bounding_box_size=b[2:] - b[:2],
            class_id=cls,
            track_age=t - h[0][0],
            track_history=h[-10:],
            source=source,
        )
        if self.c["enable_cross_id_suppression"]:
            for old in reversed(self.events):
                gap = t - old["timestamp"]
                if gap > self.c["window"]:
                    break
                if old["direction"] != sign or (
                    old["class_id"] >= 0 and cls >= 0 and cls != old["class_id"]
                ):
                    continue
                size = old["bounding_box_size"]
                u = old["velocity"]
                ratio = e["bounding_box_size"] / size
                if (
                    abs(position - old["crossing_position"]) > 0.4 * size[1 - self.axis]
                    or min(ratio) < 0.45
                    or max(ratio) > 2.2
                ):
                    continue
                if (
                    np.linalg.norm(u - v) > 0.6 * max(1, np.linalg.norm(u))
                    or v @ u <= 0
                ):
                    continue
                past = self.history[old["track_id"]]
                coexist = h[0][0] <= past[-1][0]
                reason = None
                if coexist:
                    if (
                        source == old["source"] == "MOG2"
                        and abs(h[0][0] - past[0][0]) < 1e-6
                        and past[-1][0] == t
                        and np.linalg.norm(np.array(past[-1][1:]) - h[-1][1:])
                        < 0.6 * size[self.axis]
                    ):
                        reason = "co-born converging foreground fragments"
                elif (
                    gap * np.linalg.norm(u) < 0.85 * size[self.axis]
                    and np.linalg.norm(
                        np.array(past[-1][1:]) + u * (t - past[-1][0]) - h[-1][1:]
                    )
                    < 0.75 * size[self.axis]
                ):
                    reason = "broken track with consistent extrapolation"
                if reason:
                    self.blocked.append(
                        dict(**e, reason=reason, prior_id=old["track_id"])
                    )
                    return
        self.events.append(e)


# Fixed deadlines and the optional adaptive budget use video timestamps.
class Schedule:
    def __init__(self, hz, offset, adaptive, c):
        self.hz = hz
        self.next = offset
        self.last = None
        self.calls = 0
        self.c = c
        self.adaptive = adaptive

    def decide(self, t, tracks, axis, extent, entry=0):
        age = t - self.last if self.last is not None else 0
        risk = np.array([0.0, 0.0, 0.0, 0.0, entry, min(1, age * self.hz)])
        if self.adaptive:
            for tr in tracks.values():
                risk[:4] = np.maximum(
                    risk[:4],
                    [
                        min(1, np.sqrt(tr.P[axis, axis]) / max(1, tr.x[axis + 2])),
                        1 - tr.r,
                        max(0, 1 - abs(tr.x[axis] / extent - 0.5) * 6),
                        min(1, (t - tr.seen) * self.hz),
                    ],
                )
        score = float(risk @ self.c["risk"])
        if self.adaptive:
            tokens = (
                min(2, 1 + self.hz * t - self.calls)
                if self.last is None
                else min(2, self.tokens + (t - self.prev) * self.hz)
            )
            self.prev = t
            why = (
                "start"
                if self.last is None
                else "minimum"
                if age + 1e-8 < self.c["min_gap"]
                else "budget"
                if tokens < 1 - 1e-8
                else "forced"
                if age >= self.c["max_gap"] - 1e-8
                else "risk"
                if score >= 0.44
                else "periodic"
                if age >= 1.35 / self.hz
                else "low"
            )
            run = why in ("start", "forced", "risk", "periodic")
            self.tokens = tokens - int(run)
        else:
            run = t + 1e-8 >= self.next
            why = "fixed" if run else "skip"
            if run:
                while self.next <= t + 1e-8:
                    self.next += 1 / self.hz
        if run:
            self.last = t
            self.calls += 1
        return run, why, score


class Engine:
    def __init__(self, method, c, zone, axis, hz, p, trace=True):
        self.method = method
        self.c = c
        self.zone = zone
        self.axis = axis
        self.p = p
        self.mem = Memory(
            dict(
                c,
                enable_cross_id_suppression=c["enable_cross_id_suppression"]
                and method in ("New", "B7M"),
            ),
            axis,
        )
        self.serial = 0
        self.prev = {}
        self.tracks = {}
        self.gray = None
        self.time = None
        self.logs = {
            s: [] if trace else None for s in ["motion", "kalman", "association"]
        }
        self.r = Rescue(mog=method != "B2", flow=method != "B2", baseline=False)
        self.r.axis = axis
        self.m = NS(zone=zone, tr=Tracker(1 / hz), left=NS(tr=Tracker()), previous=None)
        if method == "B3":
            from sort.sort import Sort, KalmanBoxTracker

            KalmanBoxTracker.count = 0
            self.external = Sort(
                max_age=max(1, round(hz * 0.4)), min_hits=1, iou_threshold=0.12
            )
        if method == "B4":
            from ByteTrack.byte_tracker import BYTETracker, BaseTrack

            BaseTrack._count = 0
            self.external = BYTETracker(
                NS(track_thresh=0.3, match_thresh=0.8, mot20=False, track_buffer=30),
                frame_rate=hz,
            )
        if method == "B5":
            from OC_SORT.ocsort import OCSort

            self.external = OCSort(
                0.30, max_age=max(1, round(hz * 0.4)), min_hits=1, iou_threshold=0.12
            )

    def basic(self, boxes, raw, shape, t, i):
        mode = self.method
        if mode in ("B0", "B1"):
            a = list(self.prev.values())
            ids = list(self.prev)
            pairs = match(a, boxes, 0.12)
            if mode == "B1" and a and boxes:

                def dist(u, v):
                    x = u[2:] - u[:2]
                    y = v[2:] - v[:2]
                    return (
                        2
                        * np.linalg.norm(center(u) - center(v))
                        / (np.linalg.norm(x) + np.linalg.norm(y))
                        if 0.25 <= x.prod() / y.prod() <= 4
                        else 1e6
                    )

                d = np.array([[dist(u, v) for v in boxes] for u in a])
                pairs = [
                    (x, y)
                    for x, y in zip(*linear_sum_assignment(np.where(d <= 1.5, d, 1e6)))
                    if d[x, y] <= 1.5
                ]
            keys = {j: ids[x] for x, j in pairs}
            now = {}
            for j, b in enumerate(boxes):
                if j not in keys:
                    self.serial += 1
                    keys[j] = self.serial
                now[keys[j]] = b
            self.prev = now
        else:
            a = np.array(
                [r[:5] for r in raw if mode == "B4" or r[4] > 0.3], float
            ).reshape(-1, 5)
            if mode == "B4":
                now = {
                    int(q.track_id): q.tlbr
                    for q in self.external.update(a, shape, shape)
                }
            else:
                rows = (
                    self.external.update(a)
                    if mode == "B3"
                    else self.external.update(a, shape, shape)
                )
                now = {int(q[4]): q[:4] for q in rows}
        with self.p.time("counting"):
            for k, b in now.items():
                self.mem.add(k, b, t)
                h = self.mem.history[k]
                z = center(b)
                if len(h) > 1:
                    self.mem.cross(
                        k,
                        b,
                        i,
                        t,
                        self.zone.crossing(np.array(h[-2][1:]), z, shape),
                        -1,
                        z[1 - self.axis],
                        "YOLO",
                    )
        return now

    def step(self, i, t, im, raw, run):
        if self.time is not None and t <= self.time:
            raise ValueError("nonmonotone timestamp")
        dt = t - self.time if self.time is not None else 0
        self.time = t
        shape = im.shape[:2]
        h, w = shape
        mode = self.method
        c = self.c
        p = self.p
        raw = [x for x in raw if self.zone.allows(x[:4], shape)]
        high = [x for x in raw if x[4] > 0.30]
        boxes = [x[:4] for x in high]
        # These adapters only advance when the detector actually ran.
        if mode in ("B0", "B1", "B3", "B4", "B5"):
            if not run:
                return {}
            with p.time("adapter"):
                return self.basic(boxes, raw, shape, t, i)
        gray = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY)
        if mode != "New":
            m = self.m
            m.index = i
            m.detected = run
            m.tr.bounds = np.array([w, h, w, h])
            n = len(self.r.events[1])
            with p.time("legacy"):
                self.r.step(m, boxes, gray, t)
            for k, b in m.tracks.items():
                self.mem.add(k, b, t)
            for f, sg, y, k, src in self.r.events[1][n:]:
                self.mem.cross(k, m.tracks[k], i, t, sg, -1, y, src)
            return m.tracks
        with p.time("management"):
            self.tracks = {
                k: q for k, q in self.tracks.items() if t - q.seen <= c["ttl"] + 1e-8
            }
        fg = None
        extra = []
        if run and c["mog"] and getattr(self, "tick", 0) % c["mog_stride"] == 0:
            with p.time("mog2"):
                sc = c["scale"]
                self.r.bg.trace = {}
                g = gray if c["shared"] else cv2.cvtColor(im, cv2.COLOR_BGR2GRAY)
                small = cv2.resize(g, None, fx=sc, fy=sc) if sc != 1 else g
                extra = [
                    b / sc
                    for b in self.r.proposals(small, [b * sc for b in boxes])
                    if self.zone.allows(b / sc, shape)
                ]
                fg = self.r.bg.trace.get("clean")
                if fg is not None and sc != 1:
                    fg = cv2.resize(fg, (w, h), interpolation=cv2.INTER_NEAREST)
        if run:
            self.tick = getattr(self, "tick", 0) + 1
        # Measure flow at previous track locations before predicting the new state.
        obs = observe(self.tracks, self.gray, gray, fg, c, p, i + 1)
        self.gray = gray
        if self.logs["motion"] is not None:
            self.logs["motion"].extend(obs.values())
        used = set()
        gated = c["mode"] == "KF_ADAPTIVE_FLOW_GATED" or c.get("gate_fixed", False)
        for k, q in self.tracks.items():
            with p.time("prediction"):
                q.predict(t)
            o = obs[k]
            if not o["valid_observation"]:
                continue
            r = o["motion_reliability"]
            q.r = r
            # Lower reliability increases the velocity variance in adaptive mode.
            R = (
                (2 / dt) ** 2
                if c["mode"] == "KF_FIXED_FLOW"
                else c["rmin"] + (1 - r) ** c["gamma"] * (c["rmax"] - c["rmin"])
            )
            with p.time("update"):
                if q.correct(
                    np.array([o["estimated_dx"], o["estimated_dy"]]) / dt,
                    R,
                    c["nis"] if gated else np.inf,
                    True,
                    self.logs["kalman"],
                ):
                    q.flow_hits += 1
                    used.add(k)
                else:
                    q.r = 0
        if run:
            tr = list(self.tracks.values())
            bb = boxes + extra
            matched = set()
            with p.time("association"):
                pairs = associate(tr, bb, c, self.logs["association"])
            for a, j in pairs:
                q = tr[a]
                b = bb[j]
                with p.time("update"):
                    ok = q.correct(
                        np.r_[center(b), b[2:] - b[:2]],
                        [4, 4, 16, 16],
                        c["det_gate"] if gated else np.inf,
                        False,
                        self.logs["kalman"],
                    )
                if ok:
                    q.seen = t
                    q.hits += 1
                    q.last = center(b)
                    matched.add(j)
                    used.add(q.id)
                    if j < len(high):
                        q.cls = int(high[j][5])
            with p.time("management"):
                for j, b in enumerate(bb):
                    if j not in matched:
                        self.serial += 1
                        self.tracks[self.serial] = KF(
                            b, t, self.serial, int(high[j][5]) if j < len(high) else -1
                        )
        with p.time("management"):
            for k, q in list(self.tracks.items()):
                if not self.zone.allows(q.box, shape) or (
                    q.cls < 0
                    and any(
                        np.prod(u.x[2:4]) > 2 * np.prod(q.x[2:4])
                        and overlap(u.box, q.box) > 0.8
                        for u in self.tracks.values()
                    )
                ):
                    del self.tracks[k]
        with p.time("counting"):
            for k, q in self.tracks.items():
                self.mem.add(k, q.box, t)
                if k not in used or (q.cls < 0 and q.hits < 2 and q.flow_hits < 2):
                    continue
                self.mem.cross(
                    k,
                    q.box,
                    i,
                    t,
                    self.zone.crossing(q.anchor, q.x[:2], shape),
                    q.cls,
                    q.x[1 - self.axis],
                    "YOLO" if q.cls >= 0 else "MOG2",
                )
                q.anchor = q.x[:2].copy()
        return {k: q.box for k, q in self.tracks.items()}
