# SORT+GMC

## 2026-1 KHU Graduation Project

**Online Optical Flow-based Global Motion Compensation for Multi-Object Tracking in Moving Camera Environments**

- [Final Report Paper (PDF)](docs/2026-1_졸업프로젝트_최종보고서_신민기.pdf)
- [Final Presentation (PDF)](docs/2026-1_졸업프로젝트_최종발표_신민기.pdf)

---

## Overview

SORT+GMC is a multi-object tracking framework that integrates online optical flow-based camera motion compensation (GMC) into the lightweight SORT tracker. It estimates camera motion in real time on every frame without precomputed files or camera calibration, and is structurally robust to frame rate changes.

## Architecture

```
Input Detections → GMC Module (C1, C3) → Kalman Filter (C2) → Data Association (C4, C5) → Output Tracks
                   └ Background-level ┘                       └ Foreground-level ──────┘
```

| # | Contribution | Level | Description |
|---|---|---|---|
| C1 | Adaptive Masking | Background | Exclude tracked bbox regions to estimate GMC from background keypoints only |
| C2 | Adaptive Kalman Q | Background | Scale process noise proportionally to camera motion magnitude |
| C3 | RANSAC Inlier Weighting | Background | Blend affine matrix with identity based on inlier ratio |
| C4 | Adaptive IoU Threshold | Foreground | Per-tracklet matching threshold based on velocity and bbox size |
| C5 | GMC-Warped Temporal IoU | Foreground | Blend current IoU with GMC-warped historical bbox IoU for matching |

## Structure

```
├── run.py          # Main entry point
├── sort_gmc.py     # Tracker (SortGMC, KalmanBoxTracker, association)
├── gmc.py          # GMC module (Optical Flow, masking, RANSAC weighting)
├── utils.py        # IoU, bbox conversions, affine warp
├── eval.py         # Evaluation wrapper (py-motmetrics)
├── requirements.txt
└── README.md
```

## Install

```bash
pip install -r requirements.txt
```

## Usage

### Run tracker

```bash
# Full model (all contributions), normal speed
python run.py --mot_dir ./MOT17/train --seqs MOT17-10 MOT17-13

# 2x speed simulation
python run.py --mot_dir ./MOT17/train --seqs MOT17-10 --step 2

# Baseline SORT (no GMC, no contributions)
python run.py --mot_dir ./MOT17/train --seqs MOT17-10 --mode baseline

# GMC only (C1~C3, no C4/C5)
python run.py --mot_dir ./MOT17/train --seqs MOT17-10 --mode gmc_only
```

### Evaluate

```bash
python eval.py --gt_dir ./MOT17/train --res_dir ./output/full_step1
```

### Ablation modes

| Mode | GMC | C2 | C4 | C5 |
|---|---|---|---|---|
| `full` | ✓ | ✓ | ✓ | ✓ |
| `baseline` | ✗ | ✗ | ✗ | ✗ |
| `gmc_only` | ✓ | ✗ | ✗ | ✗ |
| `no_c4c5` | ✓ | ✓ | ✗ | ✗ |
| `no_temporal` | ✓ | ✓ | ✓ | ✗ |

## Results

### MOT17 Moving Camera Sequences (FRCNN public detection)

**Normal (1x)**

| Method | MOT17-10 IDF1 | MOT17-10 MOTA | MOT17-13 IDF1 | MOT17-13 MOTA |
|---|---|---|---|---|
| SORT | 59.8% | 62.1% | 62.4% | 53.8% |
| ByteTrack | 60.4% | 60.4% | 62.7% | 51.7% |
| OC-SORT | 53.3% | 57.3% | 58.2% | 48.7% |
| UCMCTrack | 77.7% | 82.0% | 83.5% | 78.1% |
| **SORT+GMC (ours)** | **64.6%** | **62.8%** | **64.5%** | **55.1%** |

**2x Speed (IDF1 drop from normal)**

| Method | MOT17-10 | MOT17-13 |
|---|---|---|
| SORT | −7.6pp | −7.0pp |
| ByteTrack | −7.0pp | −7.5pp |
| OC-SORT | −7.8pp | −7.3pp |
| UCMCTrack | −23.8pp | −23.1pp |
| **SORT+GMC (ours)** | **−1.6pp** | **−4.0pp** |

## References

- [SORT](https://arxiv.org/abs/1602.00763) — Bewley et al., ICIP 2016
- [ByteTrack](https://arxiv.org/abs/2110.06864) — Zhang et al., ECCV 2022
- [OC-SORT](https://arxiv.org/abs/2203.14360) — Cao et al., CVPR 2023
- [UCMCTrack](https://arxiv.org/abs/2312.08952) — Yi et al., AAAI 2024
- [BoT-SORT](https://arxiv.org/abs/2206.14651) — Aharon et al., 2022
