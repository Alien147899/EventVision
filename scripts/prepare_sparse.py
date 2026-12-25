"""Prepare isolated imports. Does not edit upstream sources or the venv."""

from pathlib import Path
import hashlib, json, subprocess, argparse

root = Path("results/sparse")
lib = root / "lib"
sources = {
    "sort": "abewley/sort/master/",
    "OC_SORT": "noahcao/OC_SORT/master/trackers/ocsort_tracker/",
    "ByteTrack": "FoundationVision/ByteTrack/main/yolox/tracker/",
}
expected = json.loads(Path("scripts/upstream.json").read_text())
parser = argparse.ArgumentParser()
parser.add_argument("--core", action="store_true", help="Skip external baselines B3-B5")
if parser.parse_args().core:
    root.mkdir(parents=True, exist_ok=True)
    (root / "upstream.json").write_text(json.dumps(expected, indent=2))
    print("Core mode. Only expected hashes recorded. B3-B5 require full setup.")
    raise SystemExit(0)
for path, digest in expected.items():
    f = Path(path)
    f.parent.mkdir(parents=True, exist_ok=True)
    if not f.exists():
        url = "https://raw.githubusercontent.com/" + sources[f.parent.name] + f.name
        data = subprocess.check_output(["curl", "-fsSL", "--retry", "3", "--retry-all-errors", "--max-time", "30", url])
        if hashlib.sha256(data).hexdigest() != digest:
            raise ValueError("Upstream source changed: " + path)
        f.write_bytes(data)
    if hashlib.sha256(f.read_bytes()).hexdigest() != digest:
        raise ValueError("Source checksum mismatch: " + path)
hashes = {}
for folder in ("sort", "OC_SORT", "ByteTrack"):
    d = lib / folder
    d.mkdir(parents=True, exist_ok=True)
    (d / "__init__.py").touch()
    for f in sorted(Path(k) for k in expected if Path(k).parent.name == folder):
        hashes[f.as_posix()] = hashlib.sha256(f.read_bytes()).hexdigest()
        s = f.read_text(encoding="utf8")
        if folder == "sort":
            s = s[: s.index("import matplotlib")] + s[s.index("import glob") :]
            s = s.replace("np.random.seed(0)", "")
        if folder == "ByteTrack":
            s = (
                s.replace("import torch.nn.functional as F", "")
                .replace("import torch", "")
                .replace("np.float)", "float)")
                .replace("from yolox.tracker import", "from . import")
            )
            s = s.replace(
                "from cython_bbox import bbox_overlaps as bbox_ious",
                """def bbox_ious(a,b):
    # cython_bbox uses inclusive pixel extents
    x=np.maximum(0,np.minimum(a[:,None,2:],b[:,2:])-np.maximum(a[:,None,:2],b[:,:2])+1).prod(2)
    return x/((a[:,2:]-a[:,:2]+1).prod(1)[:,None]+(b[:,2:]-b[:,:2]+1).prod(1)-x)""",
            )
        (d / f.name).write_text(s, encoding="utf8")
(root / "upstream.json").write_text(json.dumps(hashes, indent=2))
