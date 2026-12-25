"""Rebuild the public figures from the archived aggregate measurements."""
import csv
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
import numpy as np

dest = Path("docs")
dest.mkdir(exist_ok=True)
navy, teal, orange, gray = "#10293e", "#00786e", "#cb591e", "#496175"
plt.rcParams.update({"font.size": 12, "text.color": navy, "axes.labelcolor": gray,
                     "xtick.color": gray, "ytick.color": navy})
with open("evidence/summary.csv", newline="") as f:
    runs = {r["method"]: r for r in csv.DictReader(f) if r["dataset"] == "UAfull"}
keys = ["B0", "B2", "B7", "New"]
labels = ["B0   Overlap", "B2   Kalman", "B7   Motion", "New   Weighted"]
values = lambda key: np.array([float(runs[m][key]) for m in keys])
miss, extra, tp = map(values, ["FN", "FP", "TP"])
assert np.all(miss + tp == values("gt"))
assert np.allclose(values("F1"), 2*tp/(2*tp+miss+extra))
y = np.arange(4)


def chart(title):
    fig, ax = plt.subplots(figsize=(10, 4.25))
    fig.subplots_adjust(left=.22, bottom=.16, top=.77, right=.92)
    fig.text(.035, .895, title, fontsize=19, weight="bold")
    fig.text(.035, .815, "UA-DETRAC   /   8 full recordings   /   297 crossings   /   YOLO at 5 Hz", color=gray)
    ax.set_yticks(y, labels)
    ax.set_ylim(3.55, -.55)
    ax.spines[:].set_visible(False)
    ax.grid(axis="x", color="#dae4eb")
    ax.set_axisbelow(True)
    ax.tick_params(length=0, pad=9)
    return fig, ax


fig, ax = chart("Missed crossings and extra counts")
for v, delta, c, label in [(miss, -.18, orange, "Missed"), (extra, .18, teal, "Extra")]:
    bars = ax.barh(y+delta, v, height=.28, color=c, label=label)
    ax.bar_label(bars, padding=5, fontsize=11)
ax.set_xlim(0, 50)
ax.legend(frameon=False, ncol=2, loc="lower right", bbox_to_anchor=(1.09, 1.04))
fig.savefig(dest/"errors.png", dpi=140)

fig, ax = chart("Event F1 across the same recordings")
f1 = values("F1")*100
ax.set_xlim(86, 96)
ax.set_xticks(np.arange(86, 97, 2), [f"{n}%" for n in range(86, 97, 2)])
ax.axvline(f1[0], ls="--", lw=1, color=gray, zorder=0)
for i, v in enumerate(f1):
    ax.scatter(v, i, s=135, color=teal if i == 1 else navy)
    ax.text(v+.21, i, f"{v:.2f}%", va="center", weight="bold", bbox=dict(fc="white", ec="none", pad=1))
fig.savefig(dest/"f1.png", dpi=140)

fig, ax = plt.subplots(figsize=(12, 5.5))
fig.subplots_adjust(0, 0, 1, 1)
ax.axis("off")
ax.set(xlim=(0, 12), ylim=(0, 5.5))
ax.text(.32, 5, "Vehicle counting with sparse detection", weight="bold", size=20)
ax.text(.32, 4.61, "UA-DETRAC   /   The four methods share detections and run independently.", color=gray)


def box(x, y, w, h, title, sub, color=navy):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.03,rounding_size=.09",
                                facecolor=color, linewidth=0))
    ax.text(x+w/2, y+h/2+.12, title, color="white", weight="bold", va="center", ha="center", size=11)
    ax.text(x+w/2, y+h/2-.14, sub, color="white", va="center", ha="center", size=10)


def arrow(a, b):
    ax.annotate("", xy=b, xytext=a, arrowprops=dict(arrowstyle="-|>", color=gray, lw=1.5))


box(.35, 2.05, 2, 1, "Camera", "25 frames / s")
box(3, 2.05, 2, 1, "YOLOv8n", "5 calls / s")
arrow((2.4, 2.55), (2.97, 2.55))
for i, (title, desc) in enumerate([("B0   Overlap", "Match sampled boxes"),
                                    ("B2   Kalman", "Predict and correct"),
                                    ("B7   Motion", "Foreground and flow"),
                                    ("New   Weighted", "Flow reliability and gating")]):
    h = 3.97-i*.95
    box(5.8, h-.39, 3, .78, title, desc, navy if i<2 else teal)
    arrow((5.04, 2.55), (5.77, h))
    arrow((8.83, h), (9.5, 2.55))
box(9.55, 2.05, 2.1, 1, "Line crossings", "Count per method")
ax.plot([1.35, 1.35, 5.49, 5.49], [2, .37, .37, 2.07], color=teal, lw=1.5)
for h in [1.12, 2.07]:
    arrow((5.46, h), (5.79, h))
ax.text(1.55, .55, "Intermediate frames for B7 and New", size=10, color=teal)
arrow((10.6, 2.02), (10.6, 1.45))
box(9.55, .55, 2.1, .83, "Offline scoring", "Reference labels", gray)
fig.savefig(dest/"architecture.png", dpi=130)
