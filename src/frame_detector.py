import cv2, numpy as np, yaml
from pathlib import Path

C = yaml.safe_load(Path("config/default.yaml").read_text())


def kernel(size):
    return np.ones(size[::-1], np.uint8)


def regions(mask, count=None, max_area=None):
    n, labels, stats, _ = cv2.connectedComponentsWithStats(mask)
    boxes = []
    if count is not None:
        support = np.bincount(labels.ravel(), weights=count.ravel(), minlength=n)
    for j, (x, y, w, h, a) in enumerate(stats[1:], 1):
        if C["min_area"] <= a <= (max_area or C["max_area"]) and (
            count is None or support[j] >= C["min_events"]
        ):
            boxes.append(np.array([x, y, x + w, y + h], float))
    return boxes


class Frame:
    def __init__(self, mode, *, learning=None):
        self.learning = C["learning"] if learning is None else learning
        self.mode = mode
        self.prev = None
        self.trace = None
        self.bg = cv2.createBackgroundSubtractorMOG2(
            C["history"], C["variance"], C["shadows"]
        )

    def detect(self, im, max_area=None):
        cur = cv2.GaussianBlur(im, (C["blur"],) * 2, 0)
        if self.mode == "MOG2":
            mask = self.bg.apply(cur, learningRate=self.learning) == 255
        elif self.prev is not None:
            mask = cv2.absdiff(cur, self.prev) > C["threshold"]
        cold = self.prev is None
        self.prev = cur
        if cold:
            return []
        if self.trace is not None:
            self.trace["raw"] = mask.astype("uint8") * 255
        mask = cv2.morphologyEx(
            mask.astype("uint8"), cv2.MORPH_OPEN, kernel([C["open"]] * 2)
        )
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel(C["close"]))
        if self.trace is not None:
            self.trace["clean"] = mask * 255
        return regions(mask, max_area=max_area)
