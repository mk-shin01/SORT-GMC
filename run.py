"""
SORT+GMC — main entry point.

Examples:
  # Full model, normal speed
  python run.py --mot_dir ./MOT17/train --seqs MOT17-10 MOT17-13

  # 2x speed simulation
  python run.py --mot_dir ./MOT17/train --seqs MOT17-10 --step 2

  # Ablation: baseline SORT (no GMC)
  python run.py --mot_dir ./MOT17/train --seqs MOT17-10 --mode baseline

  # Ablation: GMC only (no C4/C5)
  python run.py --mot_dir ./MOT17/train --seqs MOT17-10 --mode gmc_only
"""

import os
import sys
import time
import argparse
import numpy as np
import cv2

from sort_gmc import SortGMC


# ── I/O helpers ──────────────────────────────────────────────────────────────

def load_detections(path):
    """Load MOT-format det.txt → {frame: (N,5) array}."""
    raw = np.loadtxt(path, delimiter=',')
    out = {}
    for r in raw:
        f = int(r[0])
        x1, y1, w, h, s = r[2], r[3], r[4], r[5], r[6]
        if s < 0:
            s = 1.
        entry = [x1, y1, x1 + w, y1 + h, s]
        out.setdefault(f, []).append(entry)
    return {f: np.array(v) for f, v in out.items()}


def save_results(results, path):
    """Save {frame: (M,5)} to MOT-format txt."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, 'w') as f:
        for fr in sorted(results):
            for trk in results[fr]:
                x1, y1, x2, y2, tid = trk
                f.write(f'{fr},{int(tid)},{x1:.2f},{y1:.2f},'
                        f'{x2 - x1:.2f},{y2 - y1:.2f},1,-1,-1,-1\n')


# ── Ablation configs ─────────────────────────────────────────────────────────

MODES = {
    'full': dict(
        use_gmc=True, use_adaptive_q=True,
        use_adaptive_thr=True, use_temporal_iou=True,
    ),
    'baseline': dict(
        use_gmc=False, use_adaptive_q=False,
        use_adaptive_thr=False, use_temporal_iou=False,
    ),
    'gmc_only': dict(
        use_gmc=True, use_adaptive_q=False,
        use_adaptive_thr=False, use_temporal_iou=False,
    ),
    'no_c4c5': dict(
        use_gmc=True, use_adaptive_q=True,
        use_adaptive_thr=False, use_temporal_iou=False,
    ),
    'no_temporal': dict(
        use_gmc=True, use_adaptive_q=True,
        use_adaptive_thr=True, use_temporal_iou=False,
    ),
}


# ── Run one sequence ─────────────────────────────────────────────────────────

def run_seq(mot_dir, seq, det, step, mode, max_age, min_hits, iou_thr, out_dir):

    # Resolve paths
    seq_dir = os.path.join(mot_dir, f'{seq}-{det}')
    if not os.path.exists(seq_dir):
        seq_dir = os.path.join(mot_dir, seq)
    det_file = os.path.join(seq_dir, 'det', 'det.txt')
    img_dir = os.path.join(seq_dir, 'img1')

    if not os.path.exists(det_file):
        print(f'[skip] {det_file} not found')
        return

    dets = load_detections(det_file)

    n_frames = len(os.listdir(img_dir)) if os.path.isdir(img_dir) else max(dets, default=0)
    frames = list(range(1, n_frames + 1))[::step]

    cfg = MODES[mode]
    tracker = SortGMC(
        max_age=max_age, min_hits=min_hits, iou_threshold=iou_thr, **cfg
    )

    results = {}
    t0 = time.time()

    for fid in frames:
        img = None
        if cfg['use_gmc'] and os.path.isdir(img_dir):
            p = os.path.join(img_dir, f'{fid:06d}.jpg')
            if os.path.exists(p):
                img = cv2.imread(p)

        d = dets.get(fid, np.empty((0, 5)))
        tracks = tracker.update(d, frame=img)
        if len(tracks):
            results[fid] = tracks

    elapsed = time.time() - t0
    fps = len(frames) / elapsed if elapsed else 0

    tag = f'{mode}_step{step}'
    out_path = os.path.join(out_dir, tag, f'{seq}-{det}.txt')
    save_results(results, out_path)

    print(f'  {seq:12s} | mode={mode:12s} | step={step} | '
          f'{len(frames):4d} frames | {elapsed:5.1f}s | {fps:5.1f} FPS | → {out_path}')


# ── CLI ──────────────────────────────────────────────────────────────────────

def parse_args():
    p = argparse.ArgumentParser(description='SORT+GMC tracker')
    p.add_argument('--mot_dir', required=True, help='MOT17/train directory')
    p.add_argument('--seqs', nargs='+', default=['MOT17-10', 'MOT17-13'])
    p.add_argument('--det', default='FRCNN')
    p.add_argument('--step', type=int, default=1, help='Frame sampling step (1=normal, 2=2x)')
    p.add_argument('--mode', default='full', choices=MODES.keys())
    p.add_argument('--max_age', type=int, default=3)
    p.add_argument('--min_hits', type=int, default=3)
    p.add_argument('--iou_thr', type=float, default=0.3)
    p.add_argument('--out_dir', default='output')
    return p.parse_args()


def main():
    args = parse_args()
    print(f'\n{"=" * 70}')
    print(f'  SORT+GMC  |  mode={args.mode}  |  step={args.step}')
    print(f'{"=" * 70}\n')

    for seq in args.seqs:
        run_seq(
            args.mot_dir, seq, args.det, args.step, args.mode,
            args.max_age, args.min_hits, args.iou_thr, args.out_dir
        )

    print(f'\nDone. Results in {args.out_dir}/\n')


if __name__ == '__main__':
    main()
