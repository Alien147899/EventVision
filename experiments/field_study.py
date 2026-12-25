"""Frozen additional trials. XML is loaded only by the offline scorer."""

import argparse, hashlib, json, zipfile, itertools
from pathlib import Path
from functools import lru_cache
from unittest.mock import patch
import xml.etree.ElementTree as ET
import cv2, numpy as np
from src.dataset import catalog
from src.sparse import eval as offline
from . import sparse
from .sparse_matrix import version

root = sparse.root
out = root / "field"
plan = json.loads(Path("config/field_study.json").read_text())


def sha(f):
    return hashlib.sha256(f.read_bytes()).hexdigest()


def configs(which, only=None):
    if which == "test":
        return {
            "test" + r["seq"]: dict(
                seq=r["seq"],
                fps=24,
                split="test",
                camera="MEVDT_" + r["scene"],
                axis=0,
                sign=0,
            )
            for r in catalog()
            if r["split"] == "Test"
        }
    result = {}
    for code, axis in plan["axes"].items():
        name = "MVI_" + code
        if only and name not in only:
            continue
        f = root / (name + ".mp4")
        cap = cv2.VideoCapture(str(f))
        assert [cap.get(i) for i in (3, 4, 5)] == [960, 540, 25] and cap.get(7) >= plan[
            "frames"
        ]
        cap.release()
        result[name] = dict(
            path=str(f),
            fps=25,
            split="test",
            camera=name,
            axis=axis,
            sign=0,
            sha=sha(f),
        )
    return result


@lru_cache(None)
def annotation(name):
    with zipfile.ZipFile(root / "annotations.zip") as z:
        key = next(f for f in z.namelist() if f.endswith("/" + name + ".xml"))
        xml = ET.fromstring(z.read(key))
    assert xml.get("name") == name
    gt = [{} for _ in range(plan["frames"])]

    def box(b):
        x, y, w, h = [float(b.get(k)) for k in ["left", "top", "width", "height"]]
        assert w > 0 and h > 0
        return np.array([x, y, x + w, y + h])

    for fr in xml.findall("frame"):
        i = int(fr.get("num")) - 1
        if i >= len(gt):
            break
        for r in fr.findall("target_list/target"):
            k = int(r.get("id"))
            assert i >= 0 and k not in gt[i]
            gt[i][k] = box(r.find("box"))
    ignores = [box(b) for b in xml.findall("ignored_region/box")]
    return gt, ignores, xml.find("sequence_attribute").get("sence_weather")


def fieldscore(name, meta, zone, shape, rows, pred):
    gt, ignores, weather = annotation(name)
    assert len(rows) == len(gt)

    def allowed(x, y):
        return not any(l <= x <= r and a <= y <= b for l, a, r, b in ignores)

    def keep(b):
        return allowed(*(b[:2] + b[2:]) * 0.5)

    filtered = [{k: b for k, b in g.items() if keep(b)} for g in gt]
    pp = [(t, d, {k: b for k, b in p.items() if keep(b)}) for t, d, p in rows]
    events = [e for e in pred if allowed(*e["track_history"][-1][1:])]
    with patch.object(offline, "labels", return_value=filtered):
        return offline.score(name, meta, zone, shape, pp, events)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("which", choices=["test", "ua"])
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--end", type=int)
    parser.add_argument("--only", nargs="+")
    args = parser.parse_args()
    assert version() == plan["version"]
    cv2.setNumThreads(2)
    out.mkdir(exist_ok=True)
    sources = configs(args.which, args.only)
    if args.only and set(args.only) - sources.keys():
        parser.error("Unknown sequence")
    sparse.sources = lambda: sources
    if args.which == "ua":
        stream = sparse.stream
        sparse.stream = lambda m, p: itertools.islice(stream(m, p), plan["frames"])
        sparse.score = fieldscore
    ids = []
    for name, meta in sources.items():
        if args.only and name not in args.only:
            continue
        for method in plan["methods"][args.start : args.end]:
            r = sparse.run(
                name,
                "New" if method == "Half" else method,
                hz=plan["hz"],
                group="field_v1",
                options={"scale": 0.5} if method == "Half" else {},
                version=plan["version"],
                trace=False,
            )
            ids.append(r["id"])
            print(
                name, method, r["calls"], r["gt"], r["TP"], r["FP"], r["FN"], flush=True
            )
    tag = (
        args.which
        + "_"
        + str(args.start)
        + "_"
        + str(args.end)
        + "_"
        + "_".join(args.only or [])
    )
    sparse.dump(out / (tag + ".json"), ids)


if __name__ == "__main__":
    main()
