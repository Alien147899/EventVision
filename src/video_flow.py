"""Sparse optical flow on two ordinary video frames. No event data."""

import cv2
import numpy as np


def flow_centers(previous, current, tracker, *, continuous=False, trace=None):
    if previous is None:
        return {}
    h, w = previous.shape
    points = []
    owners = []
    for k, tr in tracker.active.items():
        if not continuous and tr.seen != tracker.time:
            continue
        box = tr.box
        inset = 0.12 * tr.size
        x, y, u, v = np.clip(
            np.rint(box + np.r_[inset, -inset]), 0, [w, h, w, h]
        ).astype(int)
        if min(u - x, v - y) < 10:
            continue
        p = cv2.goodFeaturesToTrack(previous[y:v, x:u], 48, 0.015, 5)
        if p is not None:
            points.append(p + np.float32([x, y]))
            owners.extend([k] * len(p))
    if not points:
        return {}
    a = np.concatenate(points)
    b, ok, _ = cv2.calcOpticalFlowPyrLK(previous, current, a, None)
    back, valid, _ = cv2.calcOpticalFlowPyrLK(current, previous, b, None)
    good = (ok & valid).ravel().astype(bool) & (
        np.linalg.norm(back - a, axis=2).ravel() < 1.5
    )
    good &= (b[:, 0, 0] >= 0) & (b[:, 0, 0] < w) & (b[:, 0, 1] >= 0) & (b[:, 0, 1] < h)
    delta = (b - a)[:, 0]
    centers = {}
    for k in set(owners):
        d = delta[good & (np.asarray(owners) == k)]
        if len(d) < 6:
            continue
        movement = np.median(d, axis=0)
        support = np.linalg.norm(d - movement, axis=1) < max(
            2, 0.15 * np.linalg.norm(movement)
        )
        if support.sum() < max(6, 0.6 * len(d)):
            continue
        tr = tracker.active[k]
        if np.linalg.norm(movement) > 0.6 * max(tr.size):
            continue
        if trace is not None:
            ix = good & (np.asarray(owners) == k)
            trace[k] = (a[ix, 0][support], b[ix, 0][support])
        centers[k] = tr.x[:2] + np.median(d[support], axis=0)
    return centers
