# Motion-Assisted Vehicle Tracking and Counting with Sparse Detector Calls

This repository contains the field experiments for EventVision. We count crossings of a virtual line while calling a pretrained YOLOv8n detector at 5 Hz. The tracker can use intermediate video frames. MEVDT is used for grayscale images and labels only. A crossing event here means a vehicle center crossing the line.

## Watch the comparison

[Download the 30-second MP4](https://raw.githubusercontent.com/Alien147899/EventVision/main/docs/comparison.mp4) | [Rebuild the replay](experiments/replay.py) | [Experiment results](#findings)

Both methods receive the same 75 YOLO calls in each 15-second segment. The replay plots measured box coordinates and short center trails on a blank canvas. The blue line is the counting boundary. The left panel holds the last detector sample between calls. The right panel runs the motion tracker on the 25 FPS video. The top counter shows reference crossings to date. The bottom row gives offline totals for the entire segment.

![End of each segment with detection overlap on the left and motion assistance on the right](docs/tracking.png)

- **00:00 to 00:15, MVI_40901.** B7 matched all 10 crossings. B0 missed one. Neither method added an extra count.
- **00:15 to 00:30, MVI_39511.** Both matched 5 of 8 crossings. B7 produced 6 extra counts versus 1 for B0. An apparent increase in traffic can therefore be a counting error.

These two examples illustrate different outcomes. The main comparison uses all eight full recordings.

## System architecture

![Four methods receive identical sparse YOLO detections. B7 and New also process intermediate frames.](docs/architecture.png)

The tracker processes frames in time order. An empty detector result and a skipped call are handled separately. Offline scoring matches events one-to-one with the same direction, a time difference up to 0.55 seconds and a position difference up to 12% of the line length.

## Findings

Eight full UA-DETRAC recordings, 11,365 frames, 297 reference crossings, 2,273 scheduled detector calls per method.

| Method | Matched | Extra | Missed | Event F1 |
| --- | ---: | ---: | ---: | ---: |
| B0 consecutive detection overlap | 265 | 9 | 32 | 0.9282 |
| B2 Kalman | 271 | 11 | 26 | 0.9361 |
| B7 foreground and flow assistance | 275 | 25 | 22 | 0.9213 |
| New reliability-weighted extension | 269 | 45 | 28 | 0.8805 |

B7 recovered ten more crossings than B0 and added sixteen extra counts. B2 had the highest F1. The paired video bootstrap interval for B2 minus B0 includes zero. See [summary](evidence/summary.csv) and [paired intervals](evidence/paired_f1.csv). UA15 is the first 375 frames of each UAfull video. Do not pool the two evaluations.

![Missed and extra crossing counts by method](docs/errors.png)

![Pooled crossing F1 by method](docs/f1.png)

The dashed line marks the B0 score. F1 is pooled across events. IDF1 and HOTA in the CSV are averages over sequences.

## Software requirements

Run from the repository root. The reference machine used Windows, Python 3.14, Intel Arc 140V and OpenVINO with CPU fallback. Use a virtual environment and curl. PowerShell commands follow.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m pip install --no-deps filterpy==1.4.5 lap==0.5.12 trackeval==1.3.0
python -m pytest -q
python scripts/model.py
python scripts/prepare_sparse.py --core
```

## Pretrained model

The [pretrained YOLOv8n ONNX weights](https://huggingface.co/salim4n/yolov8n-detect-onnx/resolve/98100409491fa67f62a2e780a4efe485b86dfd0b/yolov8n-onnx-web/yolov8n.onnx) are downloaded to models/yolov8n.onnx and verified by SHA-256. We did no detector training. The download is pinned to an external revision. See the [model host](https://huggingface.co/salim4n/yolov8n-detect-onnx) and [Ultralytics licensing](https://www.ultralytics.com/license) before redistribution.

Expected SHA-256 is `162ec5e9d2886fc411e4b81811c731e81a72c8f85571de1e0ab040833d92d4f2`. Run `python scripts/model.py` to verify an existing file.

The unit tests need no dataset. TrackEval may warn about optional BURST support without pycocotools. The evaluation uses bounding boxes.

## Reproduce a single sequence

Obtain [UA-DETRAC](https://sites.google.com/view/daweidu/projects/ua-detrac) under its data terms. Use the [test MP4 files](https://www.kaggle.com/datasets/longhn0108/ua-detrac-video-test) and [XML annotations](https://www.kaggle.com/datasets/sudharsannv/detrac-xml). Place MVI_39271.mp4 (960 by 540, 25 FPS) and annotations.zip under results/sparse/. The ZIP must contain a directory with MVI_39271.xml inside. [Input hashes](evidence/inputs.json) identify the original files. Repacking a ZIP changes its hash.

```powershell
python -m experiments.field_study ua --only MVI_39271 --end 4
```

The columns are sequence, method, detector calls, reference crossings, TP, FP and FN. On this prefix B0, B7, B7M and New each gave 75 calls and 5 matched crossings without extras or misses. This short check does not establish comparative accuracy.

## Full protocol

Place all eight MP4s listed in evidence/inputs.json in results/sparse/. Run the following for the four main methods. Results are cached locally. Use a fresh working directory if changing data or dependencies.

```powershell
python -m experiments.field_full
```

For all controls, the preparation script downloads and checks [SORT](https://github.com/abewley/sort), [ByteTrack](https://github.com/FoundationVision/ByteTrack) and [OC-SORT](https://github.com/noahcao/OC_SORT) against scripts/upstream.json. It adapts imports and builds local copies in results/sparse/lib. Each dependency retains its upstream license. Core mode records the expected hashes only. The complete setup requires the actual matching sources.

Extract [MEVDT](https://doi.org/10.7302/d5k3-9150) under data/raw/Dataset/ preserving `Traffic Sequences/<scene>/<sequence>/` with PNGs and imageTimes CSVs, and `gt/<scene>/<sequence>/<sequence>-custom24.txt`. The test split is in data/metadata/split.csv.

```powershell
python scripts/prepare_sparse.py
python -m experiments.field_study ua
python -m experiments.field_study test
python -m experiments.field_report
```

Run field_full before field_report. The report checks 252 field runs and writes CSVs and error plots under results/sparse/field/. See src/sparse/engine.py for scheduling and tracking, core.py for motion estimation and gating, and eval.py for offline scoring. The public subset excludes private development clips and related experiments. Its normalized code fingerprint is f6118fab4b47. The archived results came from workspace version 9e7d6720c499.

## Regenerate the visual evidence

Run `python scripts/figures.py` from the repository root to regenerate the architecture, error and F1 plots using the archived CSV. To render the comparison, complete the core setup and supply MVI_40901.mp4, MVI_39511.mp4 and annotations.zip using the paths above.

```powershell
python -m experiments.replay
python -m experiments.replay --footage
```

The first command writes the derived replay and stills to docs/. The second renders a local camera overlay under results/sparse/field/camera.mp4. Both commands score predictions after tracking. XML annotations supply the reference counters and evaluation masks. The source videos and raw annotations remain outside the repository.

Dataset credit: Longyin Wen et al., *UA-DETRAC: A New Benchmark and Protocol for Multi-Object Detection and Tracking*, Computer Vision and Image Understanding, 2020. [Project and citation](https://sites.google.com/view/daweidu/projects/ua-detrac).
