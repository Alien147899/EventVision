"""Full-length extension, includes the short prefixes. No parameter search."""

import json
import cv2
from . import field_study as fs
from . import sparse


def main():
    assert fs.version() == fs.plan["version"]
    cv2.setNumThreads(2)
    fs.out.mkdir(parents=True, exist_ok=True)
    sources = fs.configs("ua")
    sparse.sources = lambda: sources
    sparse.score = fs.fieldscore
    ids = []
    for name, m in sources.items():
        cap = cv2.VideoCapture(m["path"])
        fs.plan["frames"] = int(cap.get(7))
        cap.release()
        for method in ("B0", "B2", "B7", "New"):
            r = sparse.run(
                name,
                method,
                hz=5,
                group="field_full_v1",
                version=fs.plan["version"],
                trace=False,
            )
            assert r["frames"] == fs.plan["frames"]
            print(
                name,
                method,
                r["frames"],
                r["gt"],
                r["TP"],
                r["FP"],
                r["FN"],
                flush=True,
            )
            ids.append(r["id"])
    sparse.dump(fs.out / "full.json", ids)


if __name__ == "__main__":
    main()
