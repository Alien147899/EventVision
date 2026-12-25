import hashlib
from pathlib import Path
from .sparse import root


def version():
    h = hashlib.sha256()
    for f in sorted(
        [
            *Path("src/sparse").glob("*.py"),
            Path("experiments/sparse.py"),
            root / "upstream.json",
            Path("config/default.yaml"),
            *Path("src").glob("*.py"),
        ]
    ):
        h.update(f.read_bytes().replace(b"\r\n", b"\n"))
    return h.hexdigest()[:12]


