from pathlib import Path
import hashlib, json, cv2, numpy as np, openvino as ov
from src.vehicle_yolo import SHA, YOLO
from src.count_zone import CountZone
from src.dataset import catalog
from .core import Profile

root = Path("results/sparse")
cfg = dict(
    model_version="yolov8n",
    model_hash=SHA,
    inference_config=dict(
        input=640,
        confidence=0.05,
        nms=0.5,
        classes=[1, 2, 3, 5, 7],
        ov=ov.__version__,
        opencv=cv2.__version__,
    ),
)


def sources():
    return json.loads(Path("config/sparse_data.json").read_text())


def digest(x):
    return hashlib.sha256(json.dumps(x, sort_keys=True).encode()).hexdigest()[:16]


def sequence(meta):
    if "seq" in meta:
        seq = meta["seq"]
        folder = next(Path("data/raw/Dataset/Traffic Sequences").glob("*/" + seq))
        ns = np.loadtxt(folder / (seq + "_imageTimes.csv"), dtype="i8")[:, 1]
        return [folder / f"{s}.png" for s in ns], (ns - ns[0]) * 1e-9
    if "images" in meta:
        files = sorted(Path(meta["images"]).glob("*.jpg"))
        return files, np.arange(len(files)) / meta["fps"]
    return None, None


def stream(meta, p):
    files, ts = sequence(meta)
    if files is not None:
        if not files:
            raise FileNotFoundError(meta)
        for i, f in enumerate(files):
            with p.time("decode"):
                im = cv2.imread(str(f))
            if im is None:
                raise FileNotFoundError(f)
            yield i, float(ts[i]), im
        return
    cap = cv2.VideoCapture(meta["path"])
    fps = cap.get(5)
    if not cap.isOpened() or fps <= 0:
        raise ValueError(meta)
    i = 0
    try:
        while True:
            with p.time("decode"):
                ok, im = cap.read()
            if not ok:
                break
            yield i, i / fps, im
            i += 1
        p.data["decode"].pop()
        if i != int(cap.get(7)):
            raise RuntimeError("incomplete decode")
    finally:
        cap.release()


def infer(model, im, p):
    with p.time("pre"):
        h, w = im.shape[:2]
        scale = 640 / max(h, w)
        sx, sy = round(w * scale), round(h * scale)
        left, top = (640 - sx) // 2, (640 - sy) // 2
        inp = np.full((640, 640, 3), 114, np.uint8)
        inp[top : top + sy, left : left + sx] = cv2.resize(im, (sx, sy))
        tensor = cv2.dnn.blobFromImage(inp, 1 / 255.0, swapRB=True)
    with p.time("inference"):
        raw = model.net([tensor])[0][0]
    with p.time("post"):
        ids = np.array(cfg["inference_config"]["classes"])
        scores = raw[ids + 4]
        keep = scores.max(0) > 0.05
        classes = ids[scores[:, keep].argmax(0)]
        score = scores.max(0)[keep]
        b = raw[:4, keep].T.copy()
        b[:, :2] -= b[:, 2:] / 2
        b[:, 2:] += b[:, :2]
        # Undo the letterbox padding and scale before evaluating boxes in camera pixels.
        b = np.clip(
            (b - [left, top, left, top]) * [w / sx, h / sy, w / sx, h / sy],
            0,
            [w, h, w, h],
        )
        xy = b.copy()
        xy[:, 2:] -= xy[:, :2]
        return [
            dict(
                bounding_box=b[i].tolist(),
                confidence=float(score[i]),
                class_id=int(classes[i]),
            )
            for i in cv2.dnn.NMSBoxes(xy.tolist(), score.tolist(), 0.05, 0.5)
            if min(xy[i, 2:]) > 2
        ]


# Share cached detections across methods only for the same input and inference settings.
class Detector:
    model = None

    def __init__(self, name, meta, variant, live=False):
        self.name = name
        self.live = live
        self.folder = root / "cache" / name / digest([cfg, meta, variant])
        self.folder.mkdir(parents=True, exist_ok=True)

    def __call__(self, i, t, im, p):
        f = self.folder / f"{i}.json"
        if not self.live and f.exists():
            r = json.loads(f.read_text())
            if r["timestamp"] != t or r["frame_index"] != i:
                raise ValueError("cache mismatch")
            return r["boxes"]
        if Detector.model is None:
            Detector.model = YOLO()
        boxes = infer(Detector.model, im, p)
        if not self.live:
            tmp = f.with_suffix(".part")
            tmp.write_text(
                json.dumps(
                    dict(
                        **cfg,
                        video_id=self.name,
                        frame_index=i,
                        timestamp=t,
                        original_resolution=im.shape[1::-1],
                        boxes=boxes,
                        device=str(self.model.device),
                    )
                )
            )
            tmp.replace(f)
        return boxes


if __name__ == "__main__":
    cv2.setNumThreads(2)
    for name, meta in sources().items():
        d = Detector(name, meta, "clean")
        p = Profile()
        for i, t, im in stream(meta, p):
            d(i, t, im, p)
        print(name, i + 1, flush=True)
