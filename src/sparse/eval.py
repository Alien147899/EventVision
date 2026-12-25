"""Offline only. Event and dense metrics consume finished predictions."""

import csv, json
from pathlib import Path
import numpy as np
from scipy.optimize import linear_sum_assignment
from src.tracker import center, match, iou
from .data import sequence


def labels(meta):
    if "seq" in meta:
        s = meta["seq"]
        files, t = sequence(meta)
        folder = files[0].parent.parent.name
        gt = [{} for _ in files]
        with open(
            Path("data/raw/Dataset/gt") / folder / s / (s + "-custom24.txt")
        ) as f:
            for row in csv.reader(f):
                i = int(row[0]) - 1
                assert int(row[1]) == int(files[i].stem)
                for j in range(2, len(row), 5):
                    x, y, w, h = map(float, row[j + 1 : j + 5])
                    gt[i][int(row[j])] = np.array([x, y, x + w, y + h])
        return gt
    if "annotation" in meta:
        gt = [{} for f in sequence(meta)[0]]
        with open(meta["annotation"]) as f:
            for r in csv.DictReader(f):
                gt[int(r["frame"]) - 1][int(r["id"])] = np.array(
                    [float(r[k]) for k in ("x1", "y1", "x2", "y2")]
                )
        return gt


# Match crossings one-to-one within 0.55 s, with the same direction and a 12% spatial gate.
def events(pred, ref, size):
    dist = np.array(
        [
            [
                abs(e["timestamp"] - t)
                if s == e["direction"]
                and abs(x - e["crossing_position"]) <= size * 0.12
                else 99
                for t, s, x in ref
            ]
            for e in pred
        ]
    ).reshape(len(pred), len(ref))
    good = dist <= 0.55
    pairs = [
        (i, j)
        for i, j in zip(*linear_sum_assignment(np.where(good, dist, len(pred) + 1)))
        if good[i, j]
    ]
    n = len(pairs)
    a = len(pred)
    b = len(ref)
    return dict(
        TP=n,
        FP=a - n,
        FN=b - n,
        Precision=n / a if a else None,
        Recall=n / b if b else None,
        F1=2 * n / (a + b) if a + b else None,
        MAE=abs(a - b),
        RMSE=abs(a - b),
        Duplicate=sum(int(row.any()) for row in good) - n,
        Missed=b - n,
        TimeError=np.mean([dist[p] for p in pairs]) if n else None,
    )


def score(name, meta, zone, shape, rows, pred):
    axis = meta["axis"]
    sign = meta["sign"]
    gt = labels(meta)
    result = dict.fromkeys(
        "MOTA MOTP IDF1 HOTA IDSW Frag MeanIoU CenterError NormalizedError".split()
    )
    details = []
    rho = []
    if gt is None:
        raise ValueError("This evaluation requires reference labels")
    else:
        import trackeval

        assert len(gt) == len(rows)
        ref = []
        prev = {}
        last = {}
        gid = {}
        pid = {}
        data = dict(
            gt_ids=[], tracker_ids=[], similarity_scores=[], num_timesteps=len(gt)
        )
        since = None
        for g, (t, run, p) in zip(gt, rows):
            if run:
                since = t
            for key, items, mapping in [("gt_ids", g, gid), ("tracker_ids", p, pid)]:
                data[key].append(
                    np.array([mapping.setdefault(k, len(mapping)) for k in items], int)
                )
            sim = np.array(
                [[iou(u, v) for v in p.values()] for u in g.values()]
            ).reshape(len(g), len(p))
            data["similarity_scores"].append(sim)
            hits = {
                list(g)[a]: list(p)[b]
                for a, b in match(list(g.values()), list(p.values()), 0.5)
            }
            for k, b in g.items():
                z = center(b)
                if k in prev:
                    sg = zone.crossing(center(prev[k]), z, shape)
                    if sg and (not sign or sg == sign):
                        ref.append((t, sg, z[1 - axis]))
                if k in hits:
                    v = p[hits[k]]
                    err = np.linalg.norm(center(v) - z)
                    details.append(
                        [
                            t,
                            k,
                            None if since is None else t - since,
                            err,
                            err / np.linalg.norm(b[2:] - b[:2]),
                            iou(b, v),
                        ]
                    )
                if run and k in last:
                    u, j = last[k]
                    ratio = np.linalg.norm(center(u) - z) / (u[2] - u[0])
                    rho.append([ratio, int(j is not None and hits.get(k) == j)])
            if run:
                last = {k: (v, hits.get(k)) for k, v in g.items()}
            prev = g
        for prefix, m in [("gt", gid), ("tracker", pid)]:
            data["num_" + prefix + "_ids"] = len(m)
            data["num_" + prefix + "_dets"] = sum(map(len, data[prefix + "_ids"]))
        for metric in [
            trackeval.metrics.CLEAR,
            trackeval.metrics.Identity,
            trackeval.metrics.HOTA,
        ]:
            raw = metric({"PRINT_CONFIG": False}).eval_sequence(data)
            for key in result.keys() & raw.keys():
                result[key] = float(np.mean(raw[key]))
        if details:
            result.update(
                zip(
                    ["CenterError", "NormalizedError", "MeanIoU"],
                    np.mean([x[3:] for x in details], axis=0),
                )
            )
    result.update(
        events(
            [e for e in pred if not sign or e["direction"] == sign], ref, shape[axis]
        )
    )
    return result, details, rho, ref
