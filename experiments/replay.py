"""Replay two UA-DETRAC prefixes. Only derived graphics go into docs/."""
import argparse
import json
import itertools
from pathlib import Path

import cv2
import imageio_ffmpeg as enc
import numpy as np
from . import field_study as fs, sparse
from src.sparse.core import Profile
from src.sparse.engine import Engine
from src.sparse.data import Detector, stream
from src.count_zone import CountZone

NAMES = ["MVI_40901", "MVI_39511"]
METHODS = ["B0", "B7"]
WHITE, MUTED = (247, 244, 238), (198, 183, 162)
COLORS = [(83, 186, 255), (182, 222, 67)]


def label(img, text, x, y, color=WHITE, size=.55, weight=1):
    cv2.putText(img, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, size, color, weight, cv2.LINE_AA)


def evaluate(name, meta):
    axis = meta["axis"]
    zone = sparse.Horizontal() if axis else CountZone()
    p = Profile()
    det = Detector(name, meta, "clean")
    config = json.loads(Path("config/sparse.json").read_text())
    engines = [Engine(m, config.copy(), zone, axis, 5, p, False) for m in METHODS]
    rows = [[], []]
    for i, t, im in itertools.islice(stream(meta, p), 375):
        call = i % 5 == 0
        raw = [np.array([*r["bounding_box"], r["confidence"], r["class_id"]])
               for r in det(i, t, im, p)] if call else []
        for engine, history in zip(engines, rows):
            boxes = engine.step(i, t, im, raw, call)
            history.append((t, call, {k: b.copy() for k, b in boxes.items()}))

    # Labels enter only after both sets of predictions are complete.
    _, ignores, weather = fs.annotation(name)

    def allowed(x, y):
        return not any(l <= x <= r and a <= y <= b for l, a, r, b in ignores)

    summaries, times = [], []
    for engine, history in zip(engines, rows):
        events = engine.mem.events
        score, _, _, refs = fs.fieldscore(name, meta, zone, im.shape[:2], history, events)
        summary = tuple(score[k] for k in ("TP", "FP", "FN"))
        summaries.append(summary)
        times.append([e["timestamp"] for e in events
                      if allowed(*e["track_history"][-1][1:])])
        assert len(times[-1]) == sum(summary[:2])
    print(name, summaries, flush=True)
    return rows, times, summaries, refs, weather, allowed


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--footage", action="store_true", help="Local camera overlay")
    local = parser.parse_args().footage
    target = fs.out if local else Path("docs")
    target.mkdir(parents=True, exist_ok=True)
    dest = target / ("camera.mp4" if local else "comparison.mp4")
    cv2.setNumThreads(2)
    writer = enc.write_frames(str(dest), (1152, 464), fps=25, codec="libx264",
                              pix_fmt_in="bgr24", quality=None, macro_block_size=1,
                              output_params=["-crf", "21" if local else "25", "-preset",
                                             "medium", "-movflags", "+faststart"])
    writer.send(None)
    snapshots = []
    sources = fs.configs("ua", NAMES)
    for name in NAMES:
        meta = sources[name]
        rows, times, summaries, refs, weather, allowed = evaluate(name, meta)
        histories = [{}, {}]
        for i, t, im in itertools.islice(stream(meta, Profile()), 375):
            canvas = np.full((464, 1152, 3), (39, 27, 15), np.uint8)
            label(canvas, f"UA-DETRAC   /   {name}   /   {weather.upper()}", 18, 26, MUTED)
            label(canvas, f"{t:05.2f} s    |    YOLO  5 Hz    |    Reference crossings  {sum(r[0] <= t for r in refs)}", 614, 26)
            for j in range(2):
                x = j * 576 + 8
                color = COLORS[j]
                sample = i if j else i - i % 5
                if j == 0 and sample == i:
                    last = im
                frame = im if j else last
                layer = frame.copy() if local else np.full_like(frame, (63, 46, 30))
                if not local:
                    layer[::90, :] = (76, 56, 39)
                    layer[:, ::120] = (76, 56, 39)
                line = ((0, 270), (959, 270)) if meta["axis"] else ((480, 0), (480, 539))
                cv2.line(layer, *line, (229, 191, 124), 3)
                for k, b in rows[j][sample][2].items():
                    center = (b[:2] + b[2:]) / 2
                    if not allowed(*center):
                        continue
                    point = tuple(np.rint(center).astype(int))
                    path = histories[j].setdefault(k, [])
                    if i == sample:
                        path.append(point)
                    cv2.polylines(layer, [np.array(path[-(16 if j else 4):], np.int32)], False, WHITE, 3)
                    cv2.circle(layer, point, 5, color, -1)
                    lo, hi = np.rint(b).astype(int).reshape(2, 2)
                    cv2.rectangle(layer, lo, hi, color, 2)
                title = "B7   Motion-assisted" if j else "B0   YOLO + IoU"
                label(canvas, title, x+8, 62, color, .73, 2)
                count = sum(v <= t + 1e-7 for v in times[j])
                label(canvas, f"Count  {count:02}", x+424, 62, WHITE, .63, 2)
                canvas[75:390, x:x+560] = cv2.resize(layer, (560, 315), interpolation=cv2.INTER_AREA)
                state = "Detector call" if i % 5 == 0 else ("Tracking update" if j else "Last detector sample")
                label(canvas, f"{state}    /    {sample/25:05.2f} s", x+8, 415, color)
                a, b, c = summaries[j]
                label(canvas, f"15 s totals     {a} matched     {b} extra     {c} missed", x+8, 448)
            writer.send(canvas)
            if i == 374:
                snapshots.append(canvas.copy())
    writer.close()
    cap = cv2.VideoCapture(str(dest))
    assert cap.get(7) == 750 and cap.get(5) == 25
    cap.release()
    cv2.imwrite(str(target / "tracking.png"), np.vstack(snapshots))


if __name__ == "__main__":
    main()

