"""
SORT+GMC Tracker

Background-level (GMC quality):
  C1: Adaptive Masking          → gmc.py
  C2: Adaptive Kalman Q         → here
  C3: RANSAC Inlier Weighting   → gmc.py

Foreground-level (association quality):
  C4: Adaptive IoU Threshold    → here
  C5: GMC-Warped Temporal IoU   → here
"""

import numpy as np
from filterpy.kalman import KalmanFilter
from scipy.optimize import linear_sum_assignment

from gmc import GMC
from utils import iou_batch, bbox_to_z, z_to_bbox, warp_bbox


# ---------------------------------------------------------------------------
# Kalman box tracker
# ---------------------------------------------------------------------------
class KalmanBoxTracker:
    """Single-object Kalman tracker. State: [cx, cy, s, r, vx, vy, vs]."""
    _count = 0

    def __init__(self, bbox, history_len=5):
        self.kf = KalmanFilter(dim_x=7, dim_z=4)

        self.kf.F = np.eye(7)
        self.kf.F[0, 4] = 1
        self.kf.F[1, 5] = 1
        self.kf.F[2, 6] = 1

        self.kf.H = np.zeros((4, 7))
        self.kf.H[:4, :4] = np.eye(4)

        self.kf.R[2:, 2:] *= 10.
        self.kf.P[4:, 4:] *= 1000.
        self.kf.P *= 10.
        self.kf.Q[-1, -1] *= 0.01
        self.kf.Q[4:, 4:] *= 0.01

        self.Q_base = self.kf.Q.copy()

        self.kf.x[:4] = bbox_to_z(bbox)

        self.time_since_update = 0
        self.id = KalmanBoxTracker._count
        KalmanBoxTracker._count += 1
        self.hits = 0
        self.hit_streak = 0
        self.age = 0

        # C5 history
        self.bbox_history = []
        self.history_len = history_len

    # --- core ---
    def predict(self):
        if self.kf.x[6] + self.kf.x[2] <= 0:
            self.kf.x[6] = 0.
        self.kf.predict()
        self.age += 1
        if self.time_since_update > 0:
            self.hit_streak = 0
        self.time_since_update += 1
        return self.get_state()

    def update(self, bbox):
        self.time_since_update = 0
        self.hits += 1
        self.hit_streak += 1
        self.kf.update(bbox_to_z(bbox))
        cur = self.get_state()
        self.bbox_history.append(cur.copy())
        if len(self.bbox_history) > self.history_len:
            self.bbox_history.pop(0)

    def get_state(self):
        return z_to_bbox(self.kf.x)

    # --- GMC warp ---
    def apply_gmc(self, M):
        """Warp position (cx,cy) and velocity (vx,vy) by affine M."""
        cx, cy = self.kf.x[0, 0], self.kf.x[1, 0]
        new_pos = M @ np.array([cx, cy, 1.])
        self.kf.x[0, 0], self.kf.x[1, 0] = new_pos[0], new_pos[1]

        R = M[:2, :2]
        v = np.array([self.kf.x[4, 0], self.kf.x[5, 0]])
        nv = R @ v
        self.kf.x[4, 0], self.kf.x[5, 0] = nv[0], nv[1]

    # --- C2 ---
    def adapt_q(self, motion_mag, k=0.5, scale_max=5.):
        """Adaptive Kalman Q: scale process noise by camera motion magnitude."""
        s = min(1. + k * motion_mag, scale_max)
        self.kf.Q = self.Q_base * s

    # --- C4 ---
    def adaptive_threshold(self, default=0.3, floor=0.1):
        """Per-tracklet IoU threshold from velocity & bbox size."""
        vx, vy = self.kf.x[4, 0], self.kf.x[5, 0]
        s, r = max(self.kf.x[2, 0], 1e-7), self.kf.x[3, 0]
        w = np.sqrt(s * r)
        h = s / max(w, 1.)

        mu = max(0., 1. - abs(vx) / max(w, 1.)) * max(0., 1. - abs(vy) / max(h, 1.))
        sigma = np.hypot(vx, vy) / max(w + h, 1.)
        return min(default, max(floor, mu - sigma))


# ---------------------------------------------------------------------------
# C5: Temporal IoU
# ---------------------------------------------------------------------------
def temporal_iou(tracker, det, acc_affines, alpha=0.3):
    """
    Blended IoU = (1-alpha)*current_iou + alpha*history_iou.
    History bboxes are warped to the current frame via accumulated GMC affines.
    """
    pred = tracker.get_state().reshape(1, -1)
    det_r = det.reshape(1, -1)
    cur_iou = iou_batch(pred, det_r)[0, 0]

    hist = tracker.bbox_history
    if len(hist) == 0 or len(acc_affines) == 0:
        return cur_iou

    n = min(len(hist), len(acc_affines))
    w_sum, iou_sum = 0., 0.
    for i in range(n):
        warped = warp_bbox(hist[-(i + 1)], acc_affines[i]).reshape(1, -1)
        h_iou = iou_batch(warped, det_r)[0, 0]
        w = 1. / (i + 1)
        iou_sum += h_iou * w
        w_sum += w

    hist_iou = iou_sum / max(w_sum, 1e-7)
    return (1. - alpha) * cur_iou + alpha * hist_iou


# ---------------------------------------------------------------------------
# Association
# ---------------------------------------------------------------------------
def associate(dets, trks, tracker_objs, acc_affines=None,
              iou_thr=0.3, use_adaptive=True, use_temporal=True, alpha=0.3):
    if len(trks) == 0:
        return np.empty((0, 2), int), np.arange(len(dets)), np.empty(0, int)
    if len(dets) == 0:
        return np.empty((0, 2), int), np.empty(0, int), np.arange(len(trks))

    # Build cost matrix
    cost = np.zeros((len(dets), len(trks)))
    for d in range(len(dets)):
        for t in range(len(trks)):
            if use_temporal and acc_affines:
                cost[d, t] = temporal_iou(tracker_objs[t], dets[d], acc_affines, alpha)
            else:
                cost[d, t] = iou_batch(
                    tracker_objs[t].get_state().reshape(1, -1),
                    dets[d].reshape(1, -1)
                )[0, 0]

    row, col = linear_sum_assignment(-cost)

    unmatched_d = [d for d in range(len(dets)) if d not in row]
    unmatched_t = [t for t in range(len(trks)) if t not in col]
    matches = []

    for r, c in zip(row, col):
        thr = tracker_objs[c].adaptive_threshold(default=iou_thr) if use_adaptive else iou_thr
        if cost[r, c] < thr:
            unmatched_d.append(r)
            unmatched_t.append(c)
        else:
            matches.append([r, c])

    matches = np.array(matches).reshape(-1, 2) if matches else np.empty((0, 2), int)
    return matches, np.array(unmatched_d), np.array(unmatched_t)


# ---------------------------------------------------------------------------
# Main tracker
# ---------------------------------------------------------------------------
class SortGMC:
    """
    SORT + Online Optical-Flow GMC.

    Feature flags let you turn each contribution on/off for ablation.
    """
    def __init__(self, max_age=3, min_hits=3, iou_threshold=0.3,
                 use_gmc=True, use_adaptive_q=True,
                 use_adaptive_thr=True, use_temporal_iou=True,
                 temporal_alpha=0.3, temporal_n=5,
                 q_k=0.5, q_scale_max=5.):
        self.max_age = max_age
        self.min_hits = min_hits
        self.iou_thr = iou_threshold

        self.use_gmc = use_gmc
        self.use_aq = use_adaptive_q
        self.use_at = use_adaptive_thr
        self.use_ti = use_temporal_iou
        self.t_alpha = temporal_alpha
        self.t_n = temporal_n
        self.q_k = q_k
        self.q_smax = q_scale_max

        self.trackers = []
        self.frame_count = 0

        if use_gmc:
            self.gmc = GMC()
        self.affine_hist = []

    def _accumulated_affines(self):
        if not self.affine_hist:
            return []
        acc, out = np.eye(3), []
        for M in self.affine_hist:
            acc = np.vstack([M, [0, 0, 1]]) @ acc
            out.append(acc[:2].copy())
        return out

    def update(self, dets, frame=None):
        """
        Args:
            dets:  (N, 5) array  [[x1, y1, x2, y2, score], ...]
            frame: BGR image (needed when use_gmc=True)
        Returns:
            (M, 5) array  [[x1, y1, x2, y2, track_id], ...]
        """
        self.frame_count += 1
        M = np.eye(2, 3)
        mag = 0.

        # --- GMC ---
        if self.use_gmc and frame is not None:
            bboxes = [t.get_state() for t in self.trackers]
            M, mag, _ = self.gmc.apply(frame, bboxes)
            self.affine_hist.insert(0, M.copy())
            if len(self.affine_hist) > self.t_n:
                self.affine_hist.pop()

        # --- Predict ---
        trks = np.zeros((len(self.trackers), 4))
        to_del = []
        for i, t in enumerate(self.trackers):
            if self.use_gmc and frame is not None:
                t.apply_gmc(M)
            if self.use_aq:
                t.adapt_q(mag, self.q_k, self.q_smax)
            trks[i] = t.predict()
            if np.any(np.isnan(trks[i])):
                to_del.append(i)
        for i in reversed(to_del):
            self.trackers.pop(i)
        trks = np.delete(trks, to_del, axis=0) if to_del else trks

        # --- Associate ---
        d = dets[:, :4] if len(dets) > 0 else np.empty((0, 4))
        acc = self._accumulated_affines() if self.use_ti else None

        matched, um_d, um_t = associate(
            d, trks, self.trackers, acc,
            self.iou_thr, self.use_at, self.use_ti, self.t_alpha
        )

        for m in matched:
            self.trackers[m[1]].update(d[m[0]])

        for i in um_d:
            trk = KalmanBoxTracker(d[i], history_len=self.t_n)
            self.trackers.append(trk)

        ret = []
        for t in reversed(range(len(self.trackers))):
            trk = self.trackers[t]
            if trk.time_since_update > self.max_age:
                self.trackers.pop(t)
                continue
            if trk.time_since_update < 1 and \
               (trk.hit_streak >= self.min_hits or self.frame_count <= self.min_hits):
                ret.append(np.r_[trk.get_state(), trk.id + 1])

        return np.array(ret).reshape(-1, 5) if ret else np.empty((0, 5))
