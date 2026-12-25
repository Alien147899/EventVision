"""Per-camera line counting. Optional <video>.count.json uses normalized coordinates."""

from dataclasses import dataclass
import json
from pathlib import Path
import cv2


@dataclass(frozen=True)
class CountZone:
    top_left: float = 0
    top_right: float = 0
    direction: int = 0

    def __post_init__(self):
        if not (
            0 <= self.top_left < 1
            and 0 <= self.top_right < 1
            and self.direction in (-1, 0, 1)
        ):
            raise ValueError("Invalid count zone limits or direction")

    @classmethod
    def read(cls, video):
        p = Path(str(video) + ".count.json")
        return (
            cls(**json.loads(p.read_text(encoding="utf-8-sig")))
            if p.is_file()
            else cls()
        )

    def top(self, x):
        return self.top_left + (self.top_right - self.top_left) * x

    def allows(self, box, shape):
        h, w = shape[:2]
        return (box[1] + box[3]) / (2 * h) >= self.top((box[0] + box[2]) / (2 * w))

    def crossing(self, a, b, shape):
        h, w = shape[:2]
        x = w / 2
        sign = 1 if a[0] < x <= b[0] else -1 if a[0] > x >= b[0] else 0
        if not sign or (self.direction and sign != self.direction):
            return 0
        y = a[1] + (b[1] - a[1]) * (x - a[0]) / (b[0] - a[0])
        return sign if self.top(0.5) * h <= y < h else 0

    def draw(self, im):
        h, w = im.shape[:2]
        start = round(self.top(0.5) * h)
        color = (255, 205, 0)
        if start:
            cv2.line(
                im,
                (0, round(self.top_left * h)),
                (w - 1, round(self.top_right * h)),
                (180, 180, 180),
                1,
                cv2.LINE_AA,
            )
        cv2.line(im, (w // 2, start), (w // 2, h - 1), color, 2)
        if self.direction:
            y = start + int((h - start) * 0.72)
            dx = self.direction * w // 16
            cv2.arrowedLine(
                im,
                (w // 2 - dx, y),
                (w // 2 + dx, y),
                color,
                3,
                cv2.LINE_AA,
                tipLength=0.22,
            )
