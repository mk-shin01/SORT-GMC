"""
Simple evaluation wrapper using py-motmetrics.

Usage:
  pip install motmetrics
  python eval.py --gt_dir ./MOT17/train --res_dir ./output/full_step1
"""

import os
import argparse
import motmetrics as mm


def evaluate(gt_dir, res_dir, seqs=None, det='FRCNN'):
    acc = mm.MOTAccumulator.create()
    accs, names = [], []

    if seqs is None:
        seqs = sorted([
            d.replace(f'-{det}', '')
            for d in os.listdir(gt_dir)
            if d.endswith(f'-{det}') and os.path.isdir(os.path.join(gt_dir, d))
        ])

    for seq in seqs:
        gt_file = os.path.join(gt_dir, f'{seq}-{det}', 'gt', 'gt.txt')
        res_file = os.path.join(res_dir, f'{seq}-{det}.txt')

        if not os.path.exists(gt_file) or not os.path.exists(res_file):
            print(f'[skip] {seq}')
            continue

        gt = mm.io.loadtxt(gt_file, fmt='mot15-2D', min_confidence=1)
        res = mm.io.loadtxt(res_file, fmt='mot15-2D')

        a = mm.utils.compare_to_groundtruth(gt, res, 'iou', distth=0.5)
        accs.append(a)
        names.append(seq)

    if not accs:
        print('No sequences evaluated.')
        return

    mh = mm.metrics.create()
    summary = mh.compute_many(
        accs, names=names,
        metrics=['idf1', 'mota', 'motp', 'num_switches',
                 'num_false_positives', 'num_misses', 'recall', 'precision'],
        generate_overall=True
    )
    print(mm.io.render_summary(summary, namemap=mm.io.motchallenge_metric_names))


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--gt_dir', required=True)
    p.add_argument('--res_dir', required=True)
    p.add_argument('--seqs', nargs='+', default=None)
    p.add_argument('--det', default='FRCNN')
    args = p.parse_args()
    evaluate(args.gt_dir, args.res_dir, args.seqs, args.det)
