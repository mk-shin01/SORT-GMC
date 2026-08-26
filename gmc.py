"""
GMC (Global Motion Compensation) Module

C1: Adaptive Masking
    - Exclude tracked object bbox regions from optical flow keypoints
    - Prevents moving objects from contaminating camera motion estimation

C3: RANSAC Inlier Confidence Weighting
    - Blend estimated affine matrix with identity by RANSAC inlier ratio
    - Low confidence frames get less correction, preventing bad warps
"""

import numpy as np
import cv2


class GMC:
    def __init__(self, max_corners=200, quality_level=0.01, min_distance=30,
                 block_size=3, win_size=(15, 15), max_level=2):
        self.max_corners = max_corners
        self.quality_level = quality_level
        self.min_distance = min_distance
        self.block_size = block_size

        self.lk_params = dict(
            winSize=win_size,
            maxLevel=max_level,
            criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 30, 0.01)
        )

        self.prev_gray = None

    def _build_mask(self, shape, tracked_bboxes):
        """C1: mask out tracked object regions."""
        mask = np.ones(shape[:2], dtype=np.uint8) * 255
        for bbox in tracked_bboxes:
            x1 = max(0, int(bbox[0]))
            y1 = max(0, int(bbox[1]))
            x2 = min(shape[1], int(bbox[2]))
            y2 = min(shape[0], int(bbox[3]))
            mask[y1:y2, x1:x2] = 0
        return mask

    def apply(self, frame, tracked_bboxes=None):
        """
        Estimate camera motion from prev frame to current frame.

        Returns:
            M:          2x3 affine matrix (confidence-weighted)
            magnitude:  translation magnitude (for adaptive Kalman Q)
            confidence: RANSAC inlier ratio
        """
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        I = np.eye(2, 3, dtype=np.float64)

        if self.prev_gray is None:
            self.prev_gray = gray.copy()
            return I, 0., 1.

        # C1: background-only keypoints
        mask = None
        if tracked_bboxes is not None and len(tracked_bboxes) > 0:
            mask = self._build_mask(self.prev_gray.shape, tracked_bboxes)

        prev_pts = cv2.goodFeaturesToTrack(
            self.prev_gray,
            maxCorners=self.max_corners,
            qualityLevel=self.quality_level,
            minDistance=self.min_distance,
            blockSize=self.block_size,
            mask=mask
        )

        if prev_pts is None or len(prev_pts) < 4:
            self.prev_gray = gray.copy()
            return I, 0., 0.

        # Sparse Optical Flow (Lucas-Kanade)
        curr_pts, status, _ = cv2.calcOpticalFlowPyrLK(
            self.prev_gray, gray, prev_pts, None, **self.lk_params
        )

        ok = status.flatten() == 1
        if ok.sum() < 4:
            self.prev_gray = gray.copy()
            return I, 0., 0.

        # RANSAC affine estimation
        M, inliers = cv2.estimateAffinePartial2D(
            prev_pts[ok], curr_pts[ok],
            method=cv2.RANSAC, ransacReprojThreshold=3.0
        )

        if M is None:
            self.prev_gray = gray.copy()
            return I, 0., 0.

        # C3: confidence weighting
        n_inlier = int(inliers.sum()) if inliers is not None else 0
        confidence = n_inlier / max(ok.sum(), 1)

        M_final = confidence * M + (1. - confidence) * I

        magnitude = np.hypot(M_final[0, 2], M_final[1, 2])

        self.prev_gray = gray.copy()
        return M_final, magnitude, confidence
