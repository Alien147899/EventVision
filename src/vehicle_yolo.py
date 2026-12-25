"""YOLOv8n / COCO on native MEVDT grayscale frames."""

import hashlib
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np
import openvino as ov

MODEL = Path("models/yolov8n.onnx")
SHA = "162ec5e9d2886fc411e4b81811c731e81a72c8f85571de1e0ab040833d92d4f2"


class YOLO:
    def __init__(self, device="GPU"):
        if hashlib.sha256(MODEL.read_bytes()).hexdigest() != SHA:
            raise ValueError("Unexpected model checksum")
        core = ov.Core()
        self.devices = core.available_devices
        for dev in dict.fromkeys([device, "CPU"]):
            try:
                self.net = core.compile_model(
                    str(MODEL), dev, {"PERFORMANCE_HINT": "LATENCY"}
                )
                self.net([np.zeros((1, 3, 640, 640), np.float32)])
                self.device = core.get_property(dev, "FULL_DEVICE_NAME")
                print(
                    self.device, self.net.get_property("EXECUTION_DEVICES"), flush=True
                )
                return
            except RuntimeError as err:
                print(str(err)[:500], flush=True)
                if dev == "CPU":
                    raise

    def detect(self, gray, scene, preset="native", threshold=0.20, scored=False):
        start = perf_counter()
        if preset == "contrast":
            gray = cv2.createCLAHE(2.0, (6, 6)).apply(gray)
        size = 480 if preset == "small" else 640
        height = size * 3 // 4
        left = (640 - size) // 2
        top = (640 - height) // 2
        img = cv2.resize(gray, (size, height))
        img = np.pad(img, ((top, top), (left, left)), constant_values=114)
        tensor = np.repeat(img[None, None], 3, axis=1).astype("float32") / 255
        raw = self.net([tensor])[0][0]
        scores = raw[[6, 9, 11]].max(axis=0)
        valid = scores >= threshold
        boxes = raw[:4, valid].T.copy()
        scores = scores[valid]
        boxes[:, :2] -= boxes[:, 2:] / 2
        boxes[:, 1] -= top
        boxes[:, 0] -= left
        boxes *= 240 / size
        ids = cv2.dnn.NMSBoxes(boxes.tolist(), scores.tolist(), threshold, 0.5)
        detections = []
        for k in ids:
            x, y, w, h = boxes[k]
            if scene == "A" and y + h / 2 < 34:
                continue
            box = np.clip([x, y, x + w, y + h], 0, [240, 180, 240, 180]).astype(float)
            if min(box[2:] - box[:2]) > 2:
                detections.append((box, float(scores[k])) if scored else box)
        return detections, 1000 * (perf_counter() - start)
