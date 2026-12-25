# Motion-Assisted Vehicle Tracking and Counting with Sparse Detector Calls

This repository contains the field experiments for EventVision. We count crossings of a virtual line while calling a pretrained YOLOv8n detector at 5 Hz. The tracker can use intermediate video frames. MEVDT is used for grayscale images and labels only. A crossing event here means a vehicle center crossing the line.

## Findings

Eight full UA-DETRAC recordings, 11,365 frames, 297 reference crossings, 2,273 scheduled detector calls per method.

| Method | Matched | Extra | Missed | Event F1 |
| --- | ---: | ---: | ---: | ---: |
| B0 consecutive detection overlap | 265 | 9 | 32 | 0.9282 |
| B2 Kalman | 271 | 11 | 26 | 0.9361 |
| B7 foreground and flow assistance | 275 | 25 | 22 | 0.9213 |
| New reliability-weighted extension | 269 | 45 | 28 | 0.8805 |

B7 recovered ten more crossings than B0 and added sixteen extra counts. B2 had the highest F1. The paired video bootstrap interval for B2 minus B0 includes zero. See [summary](evidence/summary.csv) and [paired intervals](evidence/paired_f1.csv). UA15 is the first 375 frames of each UAfull video. Do not pool the two evaluations.

## Setup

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

The [pretrained YOLOv8n ONNX weights](https://huggingface.co/salim4n/yolov8n-detect-onnx/resolve/98100409491fa67f62a2e780a4efe485b86dfd0b/yolov8n-onnx-web/yolov8n.onnx) are downloaded to models/yolov8n.onnx and verified by SHA-256. We did no detector training. The unit tests need no dataset. TrackEval may warn about optional BURST support without pycocotools. The evaluation uses bounding boxes.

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

Extract [MEVDT](https://doi.org/10.7302/d5k3-9150) under data/raw/Dataset/ preserving Traffic Sequences/<scene>/<sequence>/ with PNGs and imageTimes CSVs, and gt/<scene>/<sequence>/<sequence>-custom24.txt. The test split is in data/metadata/split.csv.

```powershell
python scripts/prepare_sparse.py
python -m experiments.field_study ua
python -m experiments.field_study test
python -m experiments.field_report
```

Run field_full before field_report. The report checks 252 field runs and writes CSVs and error plots under results/sparse/field/. See src/sparse/engine.py for scheduling and tracking, core.py for motion estimation and gating, and eval.py for offline scoring. The public subset excludes private development clips and related experiments. Its normalized code fingerprint is 0a38b6f4085a. The archived results came from workspace version 9e7d6720c499.