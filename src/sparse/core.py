import numpy as np, cv2, json
from time import perf_counter
from collections import defaultdict
from contextlib import contextmanager
from scipy.optimize import linear_sum_assignment
from src.tracker import center, iou


class Profile:
    def __init__(self):
        self.data = defaultdict(list)

    @contextmanager
    def time(self, key):
        start = perf_counter()
        yield
        self.data[key].append(1000 * (perf_counter() - start))

    def report(self):
        return {
            k: [len(v), np.mean(v), np.median(v), np.percentile(v, 95), sum(v)]
            for k, v in self.data.items()
            if v
        }


def validate(c):
    for key in ("weights", "cost", "risk"):
        a = np.array(c[key])
        if (
            min(a) < 0
            or not np.isclose(a.sum(), 1)
            or len(a) != (6 if key == "risk" else 4)
        ):
            raise ValueError(key)
    if not 0 < c["rmin"] <= c["rmax"] or c["gamma"] <= 0 or c["ttl"] <= 0:
        raise ValueError("noise or age")
    return c


# The eight states are box center, size and their four rates of change.
class KF:
    def __init__(self, b, t, k, cls=-1):
        self.x = np.r_[center(b), b[2:] - b[:2], np.zeros(4)]
        self.P = np.diag([4.0, 4.0, 16.0, 16.0, 40000.0, 40000.0, 400.0, 400.0])
        self.id = k
        self.cls = cls
        self.first = self.t = self.seen = t
        self.r = 0.0
        self.hits = 1
        self.flow_hits = 0
        self.anchor = self.x[:2].copy()
        self.last = self.anchor.copy()
        self.applied = set()
        self.points = None

    @property
    def box(self):
        return np.r_[self.x[:2] - self.x[2:4] / 2, self.x[:2] + self.x[2:4] / 2]

    def check(self):
        self.P = (self.P + self.P.T) * 0.5
        if not np.isfinite(self.x).all() or not np.isfinite(self.P).all():
            raise ValueError("nonfinite")
        try:
            np.linalg.cholesky(self.P)
        except np.linalg.LinAlgError:
            raise ValueError("covariance")
        self.x[2:4] = np.maximum(2, self.x[2:4])

    def predict(self, t):
        dt = t - self.t
        if dt <= 0 or not np.isfinite(dt):
            raise ValueError("timestamp")
        self.check()
        self.applied.clear()
        self.t = t
        F = np.eye(8)
        F[:4, 4:] = np.eye(4) * dt
        Q = np.kron(
            [[dt**3 / 3, dt**2 / 2], [dt**2 / 2, dt]],
            np.diag([400**2, 400**2, 25**2, 25**2]),
        )
        self.x = F @ self.x
        self.P = F @ self.P @ F.T + Q
        self.check()

    def correct(self, z, R, gate, flow=False, log=None):
        if flow in self.applied:
            raise ValueError("duplicate observation")
        # Optical flow measures center velocity. A box measures center and size.
        H = np.eye(8)[4:6] if flow else np.eye(8)[:4]
        R = np.eye(len(H)) * R
        if (
            not np.isfinite(z).all()
            or not np.isfinite(R).all()
            or min(R.diagonal()) <= 0
        ):
            raise ValueError("observation")
        self.applied.add(flow)
        d = z - H @ self.x
        S = H @ self.P @ H.T + R
        gain = np.linalg.solve(S, H @ self.P).T
        nis = float(d @ np.linalg.solve(S, d))
        # Reject outliers before mutating the state or its covariance.
        ok = nis <= gate
        before = self.x.copy()
        if ok:
            self.x += gain @ d
            # Joseph covariance update preserves symmetry up to rounding.
            A = np.eye(8) - gain @ H
            self.P = A @ self.P @ A.T + gain @ R @ gain.T
            self.check()
        if log is not None:
            log.append(
                dict(
                    timestamp=self.t,
                    track_id=self.id,
                    flow=flow,
                    predicted_state=before,
                    updated_state=self.x.copy(),
                    measurement_covariance=R,
                    state_covariance=self.P,
                    innovation=d,
                    NIS=nis,
                    measurement_rejected=not ok,
                    kalman_gain=gain,
                    motion_reliability=self.r,
                )
            )
        return ok


def observe(tracks, prev, gray, fg, c, p, index):
    out = {}
    pts = []
    ids = []
    h, w = gray.shape
    with p.time("features"):
        for k, tr in tracks.items():
            tr.r = 0
            out[k] = dict(
                frame_index=index,
                track_id=k,
                valid_point_count=0,
                feature_count=0,
                fb_error=None,
                motion_dispersion=None,
                foreground_ratio=None,
                motion_reliability=0,
                estimated_dx=None,
                estimated_dy=None,
                valid_observation=False,
                direction_consistency=None,
            )
            if (
                prev is None
                or c["mode"] == "KF_ONLY"
                or (c["conditional"] and tr.P[0, 0] < 9 and tr.cls >= 0)
            ):
                continue
            x, y, u, v = np.clip(np.rint(tr.box), 0, [w, h, w, h]).astype(int)
            if min(u - x, v - y) < 10:
                continue
            a = tr.points if index % c["refresh"] else None
            if a is None or len(a) < 6:
                a = cv2.goodFeaturesToTrack(prev[y:v, x:u], c["points"], 0.015, 5)
                if a is None:
                    continue
                a += np.float32([x, y])
            ids.extend([k] * len(a))
            pts.append(a)
            tr.points = None
    if not pts:
        return out
    a = np.concatenate(pts)
    ids = np.array(ids)

    def lk(im, jm, a, key):
        with p.time(key):
            if c["roi"]:
                lo = np.maximum(0, np.floor(a[:, 0].min(0) - 48)).astype(int)
                x, y = lo
                u, v = np.ceil(a[:, 0].max(0) + 49).astype(int)
                b, s, _ = cv2.calcOpticalFlowPyrLK(
                    im[y:v, x:u], jm[y:v, x:u], a - lo.astype("f"), None
                )
                return b + lo.astype("f"), s
            b, s, _ = cv2.calcOpticalFlowPyrLK(im, jm, a, None)
            return b, s

    def run(im, jm, a, key):
        if c["batch"]:
            return lk(im, jm, a, key)
        pairs = [lk(im, jm, a[ids == k], key) for k in dict.fromkeys(ids)]
        return tuple(np.concatenate(i) for i in zip(*pairs))

    b, s = run(prev, gray, a, "forward")
    valid = (
        (s.ravel() > 0)
        & (b[:, 0, 0] >= 0)
        & (b[:, 0, 0] < w)
        & (b[:, 0, 1] >= 0)
        & (b[:, 0, 1] < h)
    )
    fb = c["enable_fb_check"]
    if fb:
        back, s = run(gray, prev, b, "backward")
        err = np.linalg.norm((back - a)[:, 0], axis=1)
        valid &= (s.ravel() > 0) & (err < 1.5)
    with p.time("reliability"):
        for k in dict.fromkeys(ids):
            tr = tracks[k]
            ix = valid & (ids == k)
            n = int(ix.sum())
            N = int((ids == k).sum())
            row = out[k]
            row.update(feature_count=N, valid_point_count=n)
            if n < 6:
                continue
            d = (b - a)[ix, 0]
            med = np.median(d, axis=0)
            speed = np.linalg.norm(med)
            dev = np.linalg.norm(d - med, axis=1)
            mad = np.median(dev)
            direction = (
                np.clip(
                    np.mean(d @ med / (speed * np.linalg.norm(d, axis=1) + 1e-6)), 0, 1
                )
                if speed > 0.5
                else 1.0
            )
            ef = float(np.median(err[ix])) if fb else None
            fgval = None
            if fg is not None and c["enable_foreground_support"]:
                x, y = b[ix, 0].astype(int).T
                fgval = float(np.mean(fg[y, x] > 0))
            terms = [
                n / N,
                np.exp(-ef) if fb else None,
                direction * np.exp(-mad / (1 + speed * 0.15))
                if c["enable_motion_consistency"]
                else None,
                fgval if speed > 0.5 else None,
            ]
            pairs = [
                (z, q) for z, q in zip(terms, c["weights"]) if z is not None and q > 0
            ]
            r = (
                sum(z * q for z, q in pairs) / sum(q for z, q in pairs)
                if pairs
                else 0.0
            )
            if not c["enable_reliability"]:
                r = 1.0
            ok = bool(
                r >= c["min_r"]
                and speed <= 0.6 * max(tr.x[2:4])
                and (
                    not c["enable_motion_consistency"]
                    or np.mean(dev < max(2, 0.15 * speed)) >= 0.6
                )
            )
            if ok:
                tr.points = b[ix][dev < max(2, 0.15 * speed)]
            row.update(
                fb_error=ef,
                motion_dispersion=mad,
                foreground_ratio=fgval,
                motion_reliability=float(r),
                estimated_dx=med[0],
                estimated_dy=med[1],
                valid_observation=ok,
                direction_consistency=direction,
            )
    return out


def associate(tracks, boxes, c, logs=None):
    cost = np.full((len(tracks), len(boxes)), 1e6)
    rows = {}
    for i, tr in enumerate(tracks):
        for j, b in enumerate(boxes):
            z = np.r_[center(b), b[2:] - b[:2]]
            d = z - tr.x[:4]
            nis = d @ np.linalg.solve(tr.P[:4, :4] + np.diag([4, 4, 16, 16]), d)
            v = tr.x[4:6]
            shift = z[:2] - tr.last
            w = np.array(c["cost"], float)
            a = 1 - iou(tr.box, b)
            g = c["det_gate"]
            m = min(1, np.sqrt(nis / g))
            s = min(1, np.max(abs(np.log(z[2:] / tr.x[2:4]))) / np.log(3))
            if np.linalg.norm(v) < 3 or np.linalg.norm(shift) < 1:
                w[2] = 0
            ang = np.clip(
                (1 - v @ shift / (np.linalg.norm(v) * np.linalg.norm(shift) + 1e-8))
                / 2,
                0,
                1,
            )
            if c["association"] == "adaptive":
                w[2] *= tr.r
                w[1] *= 0.5 + 0.5 * tr.r
            val = float(w @ [a, m, ang, s] / w.sum()) if w.sum() else a
            why = (
                "scale"
                if s >= 1
                else "innovation"
                if nis > g
                else "cost"
                if val > 0.85
                else ""
            )
            if c["association"] == "iou":
                val = a
                why = "iou" if a > 0.88 else ""
            if not why:
                cost[i, j] = val
            if logs is not None:
                rows[i, j] = dict(
                    timestamp=tr.t,
                    track_id=tr.id,
                    detection_id=j,
                    iou_cost=a,
                    motion_cost=m,
                    direction_cost=ang,
                    scale_cost=s,
                    combined_cost=val,
                    accepted=False,
                    rejected_reason=why or "assignment",
                )
    pairs = [(i, j) for i, j in zip(*linear_sum_assignment(cost)) if cost[i, j] < 1e6]
    if logs is not None:
        for pair in pairs:
            rows[pair].update(accepted=True, rejected_reason="")
        logs.extend(rows.values())
    return pairs
