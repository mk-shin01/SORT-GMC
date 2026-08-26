# SORT+GMC

**이동 카메라 환경에서의 온라인 Optical Flow 기반 다중 객체 추적에 대한 연구**

Online Optical Flow-based Global Motion Compensation for Multi-Object Tracking in Moving Camera Environments

---

## Overview

SORT+GMC는 경량 트래커 SORT에 온라인 Optical Flow 기반 카메라 모션 보상(GMC)을 통합한 다중 객체 추적 프레임워크입니다. 사전 계산 파일이나 카메라 캘리브레이션 없이 매 프레임 실시간으로 카메라 모션을 추정하며, 프레임율 변화에 구조적으로 강건합니다.

## Architecture

```
Input Detections → GMC Module (C1, C3) → Kalman Filter (C2) → Data Association (C4, C5) → Output Tracks
                   └ Background-level ┘                       └ Foreground-level ──────┘
```

| # | Contribution | Level | Description |
|---|---|---|---|
| C1 | Adaptive Masking | Background | tracked bbox 영역 제외 후 배경 keypoint만으로 GMC 추정 |
| C2 | Adaptive Kalman Q | Background | 카메라 모션 크기에 비례하여 process noise 적응 조절 |
| C3 | RANSAC Inlier Weighting | Background | inlier 비율로 affine 행렬 신뢰도 가중 |
| C4 | Adaptive IoU Threshold | Foreground | 트랙 속도/크기 기반 per-tracklet 매칭 임계값 |
| C5 | GMC-Warped Temporal IoU | Foreground | GMC 보정된 과거 bbox 이력과 현재 IoU 혼합 매칭 |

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
