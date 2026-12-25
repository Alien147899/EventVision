"""Run as python -m experiments.sparse from EventVision."""

import argparse, json, csv, sys, hashlib, traceback, time
from pathlib import Path
import cv2, numpy as np
from src.count_zone import CountZone
from src.sparse.core import Profile, validate
from src.sparse.engine import Engine, Schedule
from src.sparse.data import root, stream, Detector, digest, sources, YOLO, infer, cfg
from src.sparse.eval import score


class Horizontal(CountZone):
    def crossing(self, a, b, shape):
        return super().crossing(a[::-1], b[::-1], shape[::-1])


def encode(x):
    return x.tolist() if hasattr(x, "tolist") else str(x)


def dump(f, x):
    tmp = f.with_suffix(".part")
    tmp.write_text(json.dumps(x, default=encode, allow_nan=False))
    tmp.replace(f)


def write(f, rows):
    if not rows:
        return
    with f.open("w", newline="") as out:
        w = csv.DictWriter(out, fieldnames=rows[0].keys())
        w.writeheader()
        w.writerows(rows)


def degrade(im, kind, rng):
    if kind == "clean":
        return im
    if kind == "blur":
        return cv2.GaussianBlur(im, (9, 9), 3)
    if kind == "motion":
        return cv2.filter2D(im, -1, np.ones((1, 13)) / 13)
    if kind == "dark":
        return cv2.convertScaleAbs(im, alpha=0.5)
    if kind == "noise":
        return np.clip(im.astype(float) + rng.normal(0, 18, im.shape), 0, 255).astype(
            "uint8"
        )
    h, w = im.shape[:2]
    if kind == "resolution":
        return cv2.resize(cv2.resize(im, (w // 2, h // 2)), (w, h))
    if kind == "jitter":
        return cv2.warpAffine(
            im,
            np.float32([[1, 0, rng.integers(-3, 4)], [0, 1, rng.integers(-3, 4)]]),
            (w, h),
        )
    if kind == "occlusion":
        im = im.copy()
        im[:, int(0.45 * w) : int(0.55 * w)] = 110
        return im
    raise ValueError(kind)


def run(
    name,
    method="New",
    hz=5,
    offset=0,
    adaptive=False,
    variant="clean",
    live=0,
    options=None,
    group="baseline",
    trace=True,
    version="v1",
):
    meta = sources()[name]
    c = validate(
        dict(json.loads(Path("config/sparse.json").read_text()), **(options or {}))
    )
    if hz <= 0 or (adaptive and method != "New"):
        raise ValueError("schedule")
    if group == "sensitivity" and meta["split"] == "test":
        raise ValueError("test forbidden")
    zone = Horizontal() if meta["axis"] else CountZone.read(meta.get("path", ""))
    info = dict(
        name=name,
        method=method,
        hz=hz,
        offset=offset,
        adaptive=adaptive,
        variant=variant,
        live=live,
        group=group,
        version=version,
        options=options or {},
        trace=trace,
    )
    folder = root / "raw" / digest([info, c, cfg, meta, vars(zone)])
    folder.mkdir(exist_ok=True, parents=True)
    f = folder / "result.json"
    if f.exists():
        return json.loads(f.read_text())
    dump(
        folder / "config.json",
        dict(**info, params=c, video=meta, zone=vars(zone), detector=cfg),
    )
    p = Profile()
    runner = Engine(method, c, zone, meta["axis"], hz, p, trace and not live)
    schedule = Schedule(hz, offset, adaptive, c)
    det = Detector(
        name, meta, [variant, c["seed"]] if variant != "clean" else variant, bool(live)
    )
    if live and method != "B6":
        if Detector.model is None:
            Detector.model = YOLO()
        im = next(stream(meta, Profile()))[2]
        for _ in range(3):
            infer(Detector.model, im, Profile())
    rows = []
    decisions = []
    rng = np.random.default_rng(c["seed"])
    prev = None
    for i, t, im in stream(meta, p):
        im = degrade(im, variant, rng)
        shape = im.shape[:2]
        with p.time("core"):
            entry = 0
            if adaptive:
                thumb = cv2.resize(im, (48, 32))
                if prev is not None:
                    diff = cv2.absdiff(thumb, prev)
                    diff = diff.transpose(1, 0, 2) if meta["axis"] else diff
                    entry = min(1, float(np.mean(diff[:, [0, 1, 2, -3, -2, -1]])) / 12)
                prev = thumb
            run_now, reason, risk = schedule.decide(
                t, runner.tracks, meta["axis"], shape[1 - meta["axis"]], entry
            )
            called = run_now and method != "B6"
            raw = (
                [
                    np.array([*r["bounding_box"], r["confidence"], r["class_id"]])
                    for r in det(i, t, im, p)
                ]
                if called
                else []
            )
            boxes = runner.step(i, t, im, raw, run_now)
        p.data["e2e"].append(p.data["core"][-1] + p.data["decode"][-1])
        state = (
            "DETECTION_SKIPPED"
            if not called
            else "DETECTION_EXECUTED_WITH_BOXES"
            if any(x[4] > 0.3 for x in raw)
            else "DETECTION_EXECUTED_EMPTY"
        )
        decisions.append(
            dict(
                frame=i + 1,
                timestamp=t,
                state=state,
                reason=reason,
                risk=risk,
                raw_count=len(raw),
            )
        )
        rows.append((t, called, boxes))
    dump(
        folder / "events.json",
        dict(events=runner.mem.events, suppressed=runner.mem.blocked),
    )
    write(folder / "decisions.csv", decisions)
    if trace:
        dump(folder / "tracks.json", rows)
        for k, v in runner.logs.items():
            if v:
                if k == "kalman":
                    dump(folder / "kalman.json", v)
                else:
                    write(folder / (k + ".csv"), v)
    result, details, rho, ref = score(name, meta, zone, shape, rows, runner.mem.events)
    dump(folder / "offline.json", dict(details=details, rho=rho, reference=ref))
    calls = sum(int(x[1]) for x in rows)
    duration = t + 1 / meta["fps"]
    record = dict(
        **info,
        **result,
        id=folder.name,
        frames=len(rows),
        calls=calls,
        rate=calls / duration,
        gt=len(ref),
        suppressed=len(runner.mem.blocked),
        device=str(getattr(Detector.model, "device", "cached")),
        profile=p.report() if live else None,
    )
    dump(f, record)
    return record


if __name__ == "__main__":
    cv2.setNumThreads(2)
    parser = argparse.ArgumentParser()
    parser.add_argument("--job", default="{}")
    a = parser.parse_args()
    print(run(**json.loads(a.job)))
