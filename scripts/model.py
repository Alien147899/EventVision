import hashlib
import subprocess
from pathlib import Path

path = Path("models/yolov8n.onnx")
url = "https://huggingface.co/salim4n/yolov8n-detect-onnx/resolve/98100409491fa67f62a2e780a4efe485b86dfd0b/yolov8n-onnx-web/yolov8n.onnx"
digest = "162ec5e9d2886fc411e4b81811c731e81a72c8f85571de1e0ab040833d92d4f2"
path.parent.mkdir(exist_ok=True)
if not path.exists():
    temp = path.with_suffix(".part")
    subprocess.run(
        ["curl", "-fLsS", "--retry", "3", url, "-o", str(temp)], check=True
    )
    if hashlib.sha256(temp.read_bytes()).hexdigest() != digest:
        raise ValueError("Model checksum mismatch")
    temp.replace(path)
if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
    raise ValueError("Unexpected model. Check models/yolov8n.onnx")
print("YOLOv8n SHA-256 verified")
