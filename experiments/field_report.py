"""Check frozen field trials and export event-level and tracking results."""

import csv, json, itertools
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from . import field_study as fs
from . import sparse


def f1(g):
    a, b, c = [sum(x[k] for x in g) for k in ("TP", "FP", "FN")]
    return 2 * a / (2 * a + b + c)


def main():
    assert fs.version() == fs.plan["version"]
    rows = []
    summary = []
    keys = set()
    sources = fs.configs("ua")
    manifest = dict(
        xml=fs.sha(fs.root / "annotations.zip"),
        videos=sources,
        version=fs.version(),
        configuration=fs.sha(fs.Path("config/sparse.json")),
    )
    sparse.dump(fs.out / "sources.json", manifest)
    for dataset, filename in [
        ("MEVDT", "test_0_None_"),
        ("UA15", "ua_0_None_"),
        ("UAfull", "full"),
    ]:
        ids = json.loads((fs.out / (filename + ".json")).read_text())
        assert len(ids) == {"MEVDT": 132, "UA15": 88, "UAfull": 32}[dataset]
        observed = {}
        for key in ids:
            assert key not in keys
            keys.add(key)
            path = fs.root / "raw" / key
            r = json.loads((path / "result.json").read_text())
            m = "Half" if r["options"] else r["method"]
            assert r["version"] == fs.plan["version"] and r["hz"] == 5
            assert r["gt"] == r["TP"] + r["FN"]
            with (path / "decisions.csv").open() as f:
                d = list(csv.DictReader(f))
            assert len(d) == r["frames"]
            if m != "B6":
                calls = [
                    (x["frame"], x["state"], x["raw_count"])
                    for x in d
                    if x["state"] != "DETECTION_SKIPPED"
                ]
                assert len(calls) == r["calls"]
                assert observed.setdefault(r["name"], calls) == calls
            setting = (
                fs.annotation(r["name"])[2]
                if dataset != "MEVDT"
                else json.loads((path / "config.json").read_text())["video"]["camera"]
            )
            rows.append(
                dict(
                    dataset=dataset,
                    scene=setting,
                    name=r["name"],
                    method=m,
                    **{
                        k: r[k]
                        for k in "frames calls gt TP FP FN Precision Recall F1 Duplicate TimeError MOTA IDF1 HOTA IDSW Frag CenterError id".split()
                    },
                )
            )
        for method in fs.plan["methods"]:
            g = [x for x in rows if x["dataset"] == dataset and x["method"] == method]
            if not g:
                continue
            assert len(g) == len(observed)
            a, b, c = [sum(x[k] for x in g) for k in ("TP", "FP", "FN")]
            summary.append(
                dict(
                    dataset=dataset,
                    method=method,
                    n=len(g),
                    frames=sum(x["frames"] for x in g),
                    calls=sum(x["calls"] for x in g),
                    gt=a + c,
                    TP=a,
                    FP=b,
                    FN=c,
                    precision=a / (a + b),
                    recall=a / (a + c),
                    F1=f1(g),
                    MAE=np.mean([abs(x["FP"] - x["FN"]) for x in g]),
                    IDF1_macro=np.mean([x["IDF1"] for x in g]),
                    HOTA_macro=np.mean([x["HOTA"] for x in g]),
                )
            )
    sparse.write(fs.out / "per_video.csv", rows)
    sparse.write(fs.out / "summary.csv", summary)
    full = [x for x in rows if x["dataset"] == "UAfull"]
    methods = ["B0", "B2", "B7", "New"]
    rng = np.random.default_rng(42)
    sample = rng.integers(8, size=(10000, 8))
    fig, ax = plt.subplots(2, 1, figsize=(10, 6.4), layout="constrained", sharex=True)
    labels = []
    scores = {}
    for j, m in enumerate(methods):
        g = [x for x in full if x["method"] == m]
        labels = [x["name"][4:] + "\n" + x["scene"] for x in g]
        a, b, c = (
            np.array([[x[k] for k in ["TP", "FP", "FN"]] for x in g])[sample]
            .sum(axis=1)
            .T
        )
        scores[m] = 2 * a / (2 * a + b + c)
        for k, metric in enumerate(["FN", "FP"]):
            ax[k].bar(
                np.arange(8) + (j - 1.5) * 0.19,
                [x[metric] for x in g],
                width=0.18,
                label=m,
                color=["#31577e", "#159b89", "#ec9d38", "#b74652"][j],
            )
            ax[k].set_ylabel(["Missed crossings", "Extra counts"][k])
            ax[k].spines[["top", "right"]].set_visible(False)
    ax[0].legend(ncol=4, frameon=False)
    ax[0].set_title(
        "Full UA-DETRAC videos   /   5 Hz YOLO   /   bidirectional counts",
        loc="left",
        pad=14,
    )
    ax[1].set_xticks(range(8), labels)
    for ext in ["png", "pdf", "svg"]:
        fig.savefig(fs.out / ("errors." + ext), dpi=300)
    ci = []
    for m in methods[1:]:
        low, high = np.quantile(scores[m] - scores["B0"], [0.025, 0.975])
        ci.append(dict(method=m, reference="B0", low=low, high=high))
    sparse.write(fs.out / "paired_f1.csv", ci)
    print(len(keys), "runs validated")


if __name__ == "__main__":
    main()
