"""
Utility functions for SORT+GMC.
Bounding box format conversions and IoU computation.
"""

import numpy as np


def iou_batch(bb_test, bb_gt):
    """
    Compute IoU between two sets of bboxes.
    Args:
        bb_test: (N, 4) array in [x1, y1, x2, y2]
        bb_gt:   (M, 4) array in [x1, y1, x2, y2]
    Returns:
        (N, M) IoU matrix
    """
    bb_gt = np.expand_dims(bb_gt, 0)
    bb_test = np.expand_dims(bb_test, 1)

    xx1 = np.maximum(bb_test[..., 0], bb_gt[..., 0])
    yy1 = np.maximum(bb_test[..., 1], bb_gt[..., 1])
    xx2 = np.minimum(bb_test[..., 2], bb_gt[..., 2])
    yy2 = np.minimum(bb_test[..., 3], bb_gt[..., 3])

    w = np.maximum(0., xx2 - xx1)
    h = np.maximum(0., yy2 - yy1)
    inter = w * h

    area_test = (bb_test[..., 2] - bb_test[..., 0]) * (bb_test[..., 3] - bb_test[..., 1])
    area_gt = (bb_gt[..., 2] - bb_gt[..., 0]) * (bb_gt[..., 3] - bb_gt[..., 1])

    union = area_test + area_gt - inter
    return inter / np.maximum(union, 1e-7)


def bbox_to_z(bbox):
    """[x1, y1, x2, y2] -> [cx, cy, area, aspect_ratio]"""
    w = bbox[2] - bbox[0]
    h = bbox[3] - bbox[1]
    return np.array([
        bbox[0] + w / 2.,
        bbox[1] + h / 2.,
        w * h,
        w / float(h) if h > 0 else 1.
    ]).reshape((4, 1))


def z_to_bbox(x):
    """[cx, cy, area, aspect_ratio] -> [x1, y1, x2, y2]"""
    s = max(x[2], 1e-7)
    r = x[3]
    w = np.sqrt(s * r)
    h = s / w if w > 0 else 0
    return np.array([
        x[0] - w / 2.,
        x[1] - h / 2.,
        x[0] + w / 2.,
        x[1] + h / 2.
    ]).flatten()


def warp_bbox(bbox, M):
    """Warp [x1, y1, x2, y2] by 2x3 affine matrix M."""
    corners = np.array([
        [bbox[0], bbox[1], 1.],
        [bbox[2], bbox[1], 1.],
        [bbox[2], bbox[3], 1.],
        [bbox[0], bbox[3], 1.]
    ])
    warped = (M @ corners.T).T
    return np.array([
        warped[:, 0].min(),
        warped[:, 1].min(),
        warped[:, 0].max(),
        warped[:, 1].max()
    ])
