from pathlib import Path
import numpy as np, cv2, csv


def catalog():
    with open("data/metadata/split.csv") as f:
        return list(csv.DictReader(f))


def validate(e):
    x, y, t, p = e.T
    if np.any(
        (x < 0) | (x >= 240) | (y < 0) | (y >= 180) | (p < 0) | (p > 1)
    ) or np.any(np.diff(t) < 0):
        raise ValueError("event range/order")


def xyxy(x, y, w, h):
    if min(w, h) <= 0 or not np.isfinite([x, y, w, h]).all():
        raise ValueError("box")
    return np.array([x, y, x + w, y + h])


class Sequence:
    def __init__(self, s, root="data/raw/Dataset", *, labels=True):
        self.s = s
        self.path = next((Path(root) / "Traffic Sequences").glob("*/" + s))
        a = np.loadtxt(self.path / (s + "_imageTimes.csv"), dtype="i8", ndmin=2)
        self.ns = a[:, 1]
        self.t = self.ns - int(s)
        if (
            self.t[0] != 0
            or (np.diff(self.t) <= 0).any()
            or len(list(self.path.glob("*.png"))) != len(a)
        ):
            raise ValueError("frame times/count")
        self.e = np.loadtxt(
            self.path / (s + "_events.csv"), delimiter=",", dtype="i8", ndmin=2
        )[:, [1, 2, 0, 3]]
        self.e[:, 2] -= int(s)
        validate(self.e)
        self.gt = {}
        if labels:
            self.load_labels(root)

    def load_labels(self, root="data/raw/Dataset"):
        s = self.s
        file = Path(root) / "gt" / self.path.parent.name / s / (s + "-custom24.txt")
        with file.open() as f:
            for row in csv.reader(f):
                idx, stamp = map(int, row[:2])
                if self.ns[idx - 1] != stamp or (len(row) - 2) % 5:
                    raise ValueError(row)
                boxes = {
                    int(row[j]): xyxy(*map(float, row[j + 1 : j + 5]))
                    for j in range(2, len(row), 5)
                }
                if len(boxes) * 5 != len(row) - 2 or stamp in self.gt:
                    raise ValueError(row)
                self.gt[stamp] = boxes

    def frame(self, i):
        im = cv2.imread(str(self.path / f"{self.ns[i]}.png"), 0)
        if im is None or im.shape != (180, 240):
            raise ValueError(self.ns[i])
        return im

    def window(self, t, w):
        l, r = self.e[:, 2].searchsorted([t - round(w * 1e6), t], side="right")
        return self.e[l:r]
