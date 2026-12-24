"""Lab 2 v9 upgraded real-time drone tracker (Hybrid GMM + Static BG + Shadow Removal + Kalman + Adaptive EMA)."""

import math
from dataclasses import dataclass
from typing import Dict, Any, Optional, Tuple, List
import cv2
import numpy as np


@dataclass
class DroneDetection:
    found: bool
    centroid_px: Optional[Tuple[float, float]]
    bbox_px: Optional[Tuple[float, float, float, float]]  # x, y, w, h (smoothed)
    velocity_px_s: Tuple[float, float]
    mask: np.ndarray
    coasting: bool = False
    raw_wh_px: Optional[Tuple[float, float]] = None       # unsmoothed tight w, h for depth hold
    raw_px: Optional[Tuple[float, float]] = None          # unsmoothed centroid of this very frame (None while coasting)
    wall_gap_px: Optional[float] = None                   # rows between the body and its shadow on the wall (None = far away)


class WallShadowSensor:
    """Distance from the wall, seen as the gap between the drone and its own shadow on the wall.

    The ceiling lamps throw the shadow below the drone: about 80 px below at 40 cm from the wall, touching the body when
    the drone touches the wall. The apparent width of the drone changes by a few percent only over the same distance.
    """

    ROWS = 90          # examined rows below the body [px]
    SKIP = 2           # blurred lower edge of the body [px]

    def __init__(self, cfg: Dict[str, Any]):
        self.enabled = bool(cfg.get("enabled", True))
        self.contrast = float(cfg.get("contrast", 0.034))            # relative darkening that counts as shadow
        self.contrast_near = float(cfg.get("contrast_near", 0.070))  # same for the first rows (legs, motion blur)
        self.tau_s = float(cfg.get("tau_s", 0.25))
        self.profile: Optional[np.ndarray] = None

    def reset(self) -> None:
        self.profile = None

    def update(self, dark: np.ndarray, bg: np.ndarray, body: np.ndarray, c: Tuple[float, float], w: float, dt: float) -> Optional[float]:
        """Rows between body and shadow [px], or None when there is no shadow in range (the wall is far enough away)."""
        h_img, w_img = dark.shape
        w = max(24.0, min(70.0, w))
        cut = lambda a, b: slice(max(0, int(c[0] + a * w)), max(0, min(w_img, int(c[0] + b * w))))
        mid = cut(-0.35, 0.35)
        y0 = max(0, int(c[1]) - 12)
        rows = np.flatnonzero(np.count_nonzero(body[y0 : y0 + 40, mid], axis=1) >= 2)
        y1 = y0 + (int(rows[-1]) if len(rows) else 20) + self.SKIP
        n = min(self.ROWS, h_img - y1)
        if n < 15 or mid.stop - mid.start < 8:
            return None
        sl = slice(y1, y1 + n)
        level = lambda cols: np.median(dark[sl, cols] / np.maximum(bg[sl, cols], 60.0), axis=1)
        side = [level(s) for s in (cut(-1.6, -0.9), cut(0.9, 1.6)) if s.stop - s.start >= 6]
        row = np.zeros(self.ROWS)
        row[:n] = level(mid) - (np.min(side, axis=0) if side else 0.0)
        a = 1.0 - math.exp(-dt / self.tau_s)
        self.profile = row if self.profile is None else self.profile + a * (row - self.profile)
        p = np.convolve(np.pad(self.profile, 3, mode="edge"), np.full(7, 1.0 / 7.0), mode="valid")
        hit = np.flatnonzero(p > np.where(np.arange(self.ROWS) < 10, self.contrast_near, self.contrast))
        return float(hit[0]) if len(hit) else None


class DroneVisionTracker:
    """Real-time drone object extractor & Kalman tracker based on Lab 2 v9."""

    def __init__(self, cfg: Dict[str, Any]):
        vcfg = cfg["vision_drone"]
        self.method = str(vcfg.get("method", "hybrid")).lower()
        self.blur_sigma = float(vcfg.get("blur_sigma", 1.5))
        self.shadow_thresh = int(vcfg.get("shadow_thresh", 150))
        self.shadow_ratio_max = float(vcfg.get("shadow_ratio_max", 0.72))
        self.shadow_dark_floor = int(vcfg.get("shadow_dark_floor", 105))
        self.suppress_brighter_hole = bool(vcfg.get("suppress_brighter_hole", True))
        self.gmm_lr = float(vcfg.get("gmm_learning_rate", 0.002))
        self.static_diff_thresh = int(vcfg.get("static_diff_thresh", 18))

        self.pre_min_area = int(vcfg.get("pre_min_area_px", 15))
        self.close_radius = int(vcfg.get("morph_close_radius", 4))
        self.min_area = int(vcfg.get("min_area_px", 60))
        self.init_min_area = int(vcfg.get("init_min_area_px", 110))
        self.max_area = int(vcfg.get("max_area_px", 15000))

        self.max_jump_px = float(vcfg.get("max_jump_px", 160.0))
        self.max_coast_frames = int(vcfg.get("max_coast_frames", 8))
        # In 14 recorded flights the drone covered 30~175 cm^2 of the picture, never more than 1.5 x its running average,
        # and moved less than 7 cm between frames (21 cm in 0.3 s): anything else is a person, an arm or a bag
        self.px2cm = float(cfg.get("camera", {}).get("px2cm", 0.0) or 0.5)
        self.drone_max_area = min(float(self.max_area), 700.0 / self.px2cm**2)

        ecfg = vcfg["adaptive_ema"]
        self.alpha_min = float(ecfg.get("alpha_min", 0.30))
        self.alpha_max = float(ecfg.get("alpha_max", 0.92))
        self.vel_scale_px = float(ecfg.get("vel_scale_px", 12.0))
        self.alpha_size = float(ecfg.get("alpha_size", 0.20))

        kcfg = vcfg["kalman"]
        self.q_pos = float(kcfg.get("q_pos", 10.0))
        self.q_vel = float(kcfg.get("q_vel", 80.0))
        self.r_pos = float(kcfg.get("r_pos", 6.0))

        self.marker_cfg = vcfg.get("marker_assist", {})
        self.wall = WallShadowSensor(vcfg.get("wall_shadow", {}))

        # "vmax": the drone is dark in every channel, while white wall AND red tape are bright in max(B, G, R)
        self.vmax_ratio = float(vcfg.get("vmax_ratio", 0.62))
        self.vmax_floor = float(vcfg.get("vmax_bg_floor", 70.0))
        self.clean_bg_vmax: Optional[np.ndarray] = None
        self._bg_vmax_acc: List[np.ndarray] = []
        self._vmax_raw: Optional[np.ndarray] = None    # un-closed mask and darkness of the current frame
        self._vmax_dark: Optional[np.ndarray] = None
        self._vmax_ref: Optional[np.ndarray] = None

        self.bg_sub = cv2.createBackgroundSubtractorMOG2(
            history=int(vcfg.get("gmm_history", 400)),
            varThreshold=float(vcfg.get("gmm_var_threshold", 22.0)),
            detectShadows=False,
        )
        self.clean_bg_gray: Optional[np.ndarray] = None
        self.clean_bg_raw: Optional[np.ndarray] = None
        self._bg_acc: List[np.ndarray] = []
        self._bg_raw_acc: List[np.ndarray] = []

        ksize = 2 * self.close_radius + 1
        self.close_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (ksize, ksize))

        # Tracking state
        self.expected_px: Optional[np.ndarray] = None  # where the drone must (re)appear: START, or where it was lost
        self._blobs: List[Tuple[float, np.ndarray, np.ndarray]] = []   # drone candidates of the latest frame
        self._static: List[Tuple[float, np.ndarray, np.ndarray]] = []  # things that were in the picture before take-off
        self.unseen_s = 0.0
        self.ref_area = 0.0   # running average of the drone's area [px], 0 = not locked in this flight yet
        self.lock_age = 0     # frames since the first lock
        self.is_tracking = False
        self.coast_count = 0
        self.smooth_px: Optional[np.ndarray] = None
        self.smooth_wh: Optional[np.ndarray] = None
        self.smooth_vel = np.zeros(2, dtype=np.float64)

        self.x_kf = np.zeros((4, 1), dtype=np.float64)
        self.P_kf = np.eye(4, dtype=np.float64) * 50.0
        self.H_kf = np.array([[1, 0, 0, 0], [0, 1, 0, 0]], dtype=np.float64)
        self.Q_kf = np.diag([self.q_pos, self.q_pos, self.q_vel, self.q_vel])
        self.R_kf = np.diag([self.r_pos, self.r_pos])

    @staticmethod
    def _same_thing(a: Tuple[float, np.ndarray, np.ndarray], b: Tuple[float, np.ndarray, np.ndarray]) -> bool:
        return float(np.linalg.norm(a[1] - b[1])) < 4.0 and 0.6 < a[0] / b[0] < 1.6

    def note_static(self) -> None:
        """Call at the take-off command: whatever is dark now and stays where it is cannot be the drone."""
        self._static = list(self._blobs)

    def expect_at(self, px: Tuple[float, float]) -> None:
        """Forget the present target and lock on the drone-sized blob nearest to px (START, at the end of the take-off)."""
        self.reset_tracking()
        self.expected_px = np.array(px, dtype=np.float64)
        self.unseen_s = 0.0
        self.ref_area = 0.0
        self.lock_age = 0

    def _reacquire(self, candidates: List[Tuple[float, np.ndarray, np.ndarray]]) -> Optional[Tuple[float, np.ndarray, np.ndarray]]:
        """First lock or lock after a loss: people and bags are told from the drone by place and size."""
        if self.expected_px is None:  # before the flight: display only
            return max(candidates, key=lambda c: c[0]) if candidates else None
        # Lost in flight: no farther away than it can have flown. First lock: anywhere, the pad may stand far from START.
        reach = (30.0 + 100.0 * self.unseen_s) / self.px2cm if self.ref_area > 0.0 else float("inf")
        lo, hi = self._size_limits()
        fit = [(float(np.linalg.norm(c[1] - self.expected_px)), i) for i, c in enumerate(candidates) if lo <= c[0] <= hi]
        fit = [f for f in fit if f[0] <= reach]
        return candidates[min(fit)[1]] if fit else None

    def _size_limits(self) -> Tuple[float, float]:
        """Plausible blob areas; relative to the drone's own size once it has been fully in view for a second."""
        if self.lock_age < 30:
            return 0.0, self.drone_max_area
        return 0.3 * self.ref_area, min(self.drone_max_area, 2.2 * self.ref_area)

    def reset_tracking(self) -> None:
        self.is_tracking = False
        self.coast_count = 0
        self.smooth_px = None
        self.smooth_wh = None
        self.smooth_vel = np.zeros(2, dtype=np.float64)

    def learn_background_frame(self, frame_bgr: np.ndarray) -> None:
        """Feed clean background frame before takeoff."""
        k = max(3, int(round(self.blur_sigma * 4)) | 1)
        smooth = cv2.GaussianBlur(frame_bgr, (k, k), self.blur_sigma)
        self.bg_sub.apply(smooth, learningRate=0.2)
        gray = cv2.cvtColor(smooth, cv2.COLOR_BGR2GRAY).astype(np.float32)
        gray_raw = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)
        self._bg_acc.append(gray)
        self._bg_raw_acc.append(gray_raw)
        self.clean_bg_gray = np.median(np.stack(self._bg_acc, axis=0), axis=0).astype(np.uint8)
        self.clean_bg_raw = np.median(np.stack(self._bg_raw_acc, axis=0), axis=0).astype(np.uint8)
        self._bg_vmax_acc.append(self._vmax(frame_bgr))
        self.clean_bg_vmax = np.median(np.stack(self._bg_vmax_acc, axis=0), axis=0).astype(np.float32)

    @staticmethod
    def _filter_area(mask: np.ndarray, min_area: int, max_area: int = 10**9) -> np.ndarray:
        num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
        out = np.zeros_like(mask)
        for idx in range(1, num_labels):
            area = int(stats[idx, cv2.CC_STAT_AREA])
            if min_area <= area <= max_area:
                out[labels == idx] = 255
        return out

    @staticmethod
    def _fill_holes(mask: np.ndarray) -> np.ndarray:
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        filled = np.zeros_like(mask)
        cv2.drawContours(filled, contours, -1, 255, thickness=cv2.FILLED)
        return filled

    @staticmethod
    def _vmax(frame_bgr: np.ndarray) -> np.ndarray:
        """Brightness as max(B, G, R): red tape and white wall look equally bright, so the mask ignores the track."""
        b, g, r = cv2.split(frame_bgr)
        return cv2.GaussianBlur(cv2.max(cv2.max(b, g), r), (3, 3), 0.8)

    def _segment_vmax(self, frame_bgr: np.ndarray) -> np.ndarray:
        """Foreground = pixels much darker than the clean background, relative to the current exposure."""
        v = self._vmax(frame_bgr)
        bg = self.clean_bg_vmax
        # Exposure compensation: median brightness ratio on a coarse grid (the drone covers < 1 % of it)
        sub_bg = bg[4::12, 4::12]
        ok = sub_bg > self.vmax_floor
        expo = float(np.median(v[4::12, 4::12][ok] / sub_bg[ok])) if np.count_nonzero(ok) > 50 else 1.0
        expo = max(0.6, min(1.5, expo))
        lim = np.where(bg > self.vmax_floor, bg * (self.vmax_ratio * expo), 0.0).astype(np.uint8)
        raw = cv2.compare(v, lim, cv2.CMP_LT)
        self._vmax_raw = raw
        self._vmax_dark = np.maximum(0.0, bg * expo - v)
        self._vmax_ref = bg * expo
        bw = cv2.morphologyEx(raw, cv2.MORPH_CLOSE, self.close_kernel)
        return self._filter_area(bw, self.min_area, self.max_area)

    def _segment_foreground(self, frame_bgr: np.ndarray) -> np.ndarray:
        if self.method == "vmax" and self.clean_bg_vmax is not None and self.clean_bg_vmax.shape == frame_bgr.shape[:2]:
            return self._segment_vmax(frame_bgr)
        k = max(3, int(round(self.blur_sigma * 4)) | 1)
        smooth = cv2.GaussianBlur(frame_bgr, (k, k), self.blur_sigma)
        gray_raw = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
        gray_smooth = cv2.cvtColor(smooth, cv2.COLOR_BGR2GRAY)

        bw_gmm = self.bg_sub.apply(smooth, learningRate=self.gmm_lr)
        bw_gmm = (bw_gmm > 127).astype(np.uint8) * 255

        if self.clean_bg_gray is not None:
            diff = cv2.absdiff(gray_smooth, self.clean_bg_gray)
            bw_diff = (diff > self.static_diff_thresh).astype(np.uint8) * 255
        else:
            bw_diff = np.zeros_like(bw_gmm)

        if self.method == "gmm":
            bw = bw_gmm
        elif self.method == "bg_diff":
            bw = bw_diff if self.clean_bg_gray is not None else bw_gmm
        else:  # hybrid
            bw = cv2.bitwise_or(bw_gmm, bw_diff)

        # Lab 2 v9 white-wall shadow elimination + photometric shadow ratio + takeoff brighter-hole removal
        if self.shadow_thresh > 0:
            bw[gray_raw > self.shadow_thresh] = 0
        if self.shadow_ratio_max > 0 and self.clean_bg_raw is not None:
            ratio = gray_raw.astype(np.float32) / np.maximum(1.0, self.clean_bg_raw.astype(np.float32))
            bw[(gray_raw > self.shadow_dark_floor) & (ratio > self.shadow_ratio_max)] = 0
        if self.suppress_brighter_hole and self.clean_bg_gray is not None:
            # Drone body is dark; a region becoming noticeably brighter than clean_bg_gray
            # is the exposed floor/wall where the drone sat before takeoff.
            bw[gray_smooth.astype(np.int16) > self.clean_bg_gray.astype(np.int16) + 8] = 0

        # Optional reflective marker / LED assist (unaffected by shadow_thresh!)
        if bool(self.marker_cfg.get("enabled", False)):
            hsv = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2HSV)
            low = np.array(self.marker_cfg["hsv_low"], dtype=np.uint8)
            high = np.array(self.marker_cfg["hsv_high"], dtype=np.uint8)
            marker_mask = cv2.inRange(hsv, low, high)
            bw = cv2.bitwise_or(bw, marker_mask)

        # Lab 2 v9 sandwich morphology
        bw = self._filter_area(bw, self.pre_min_area)
        bw = cv2.morphologyEx(bw, cv2.MORPH_CLOSE, self.close_kernel)
        bw = self._fill_holes(bw)
        bw = self._filter_area(bw, self.min_area, self.max_area)
        return bw

    def _dark_centroid(
        self, labels: np.ndarray, idx: int, x: int, y: int, w: int, h: int, cx: float, cy: float
    ) -> Tuple[float, float]:
        """Darkness-weighted centroid of one blob (about 35 % less jitter than the binary centroid)."""
        sl = np.s_[y : y + h, x : x + w]
        wt = np.where((labels[sl] == idx) & (self._vmax_raw[sl] > 0), self._vmax_dark[sl], 0.0)
        tot = float(wt.sum())
        if tot < 1.0:
            return cx, cy
        return (
            x + float((wt.sum(axis=0) * np.arange(w)).sum()) / tot,
            y + float((wt.sum(axis=1) * np.arange(h)).sum()) / tot,
        )

    def update(self, frame_bgr: np.ndarray, dt: float) -> DroneDetection:
        """Process one frame and return filtered drone position & mask."""
        dt = max(float(dt), 1e-3)
        bw = self._segment_foreground(frame_bgr)

        self._weights_ready = self.method == "vmax" and self._vmax_dark is not None and self._vmax_dark.shape == bw.shape
        num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(bw, connectivity=8)
        candidates = []
        for idx in range(1, num_labels):
            area = float(stats[idx, cv2.CC_STAT_AREA])
            if self.min_area <= area <= self.max_area:
                x, y, w, h = stats[idx, :4]
                cx, cy = centroids[idx]
                if self._weights_ready:
                    cx, cy = self._dark_centroid(labels, idx, int(x), int(y), int(w), int(h), cx, cy)
                candidates.append((area, np.array([cx, cy], dtype=np.float64), np.array([w, h], dtype=np.float64)))

        self._blobs = candidates
        if self.expected_px is not None and self._static:
            candidates = [c for c in candidates if not any(self._same_thing(c, s) for s in self._static)]

        curr_px: Optional[Tuple[float, float]] = None
        curr_bbox: Optional[Tuple[float, float, float, float]] = None
        curr_raw_wh: Optional[Tuple[float, float]] = None
        curr_raw_px: Optional[Tuple[float, float]] = None
        coasting = False

        if not self.is_tracking:
            self.unseen_s += dt
            found = self._reacquire([c for c in candidates if c[0] >= self.init_min_area])
            if found is not None:
                area, raw_px, raw_wh = found
                if self.ref_area <= 0.0:  # first lock: forget the things that are gone (such as the drone on its pad)
                    self._static = [s for s in self._static if any(self._same_thing(b, s) for b in self._blobs)]
                    self.ref_area = area
                self.unseen_s = 0.0
                self.x_kf = np.array([[raw_px[0]], [raw_px[1]], [0.0], [0.0]], dtype=np.float64)
                self.P_kf = np.eye(4, dtype=np.float64) * 50.0
                self.smooth_px = raw_px.copy()
                self.smooth_wh = raw_wh.copy()
                self.smooth_vel = np.zeros(2, dtype=np.float64)
                curr_raw_wh = (float(raw_wh[0]), float(raw_wh[1]))
                curr_raw_px = (float(raw_px[0]), float(raw_px[1]))
                self.is_tracking = True
                self.coast_count = 0
        else:
            A_kf = np.array(
                [[1.0, 0.0, dt, 0.0], [0.0, 1.0, 0.0, dt], [0.0, 0.0, 1.0, 0.0], [0.0, 0.0, 0.0, 1.0]],
                dtype=np.float64,
            )
            x_pred = A_kf @ self.x_kf
            P_pred = A_kf @ self.P_kf @ A_kf.T + self.Q_kf
            pred_px = x_pred[:2, 0]

            matched = False
            self.unseen_s += dt
            if self.expected_px is not None:  # in flight: nothing larger than a drone, no faster than one
                candidates = [c for c in candidates if c[0] <= self._size_limits()[1]]
                reach = min(self.max_jump_px, (20.0 + 80.0 * self.unseen_s) / self.px2cm)
            else:
                reach = self.max_jump_px
            if candidates:
                dists = [float(np.linalg.norm(c[1] - pred_px)) for c in candidates]
                best_i = int(np.argmin(dists))
                if dists[best_i] <= reach:
                    area, raw_px, raw_wh = candidates[best_i]
                    self.lock_age += 1
                    self.ref_area += (0.3 if self.lock_age < 30 else 0.05) * (area - self.ref_area)
                    self.unseen_s = 0.0
                    if self.expected_px is not None:
                        self.expected_px = raw_px.copy()
                    z = raw_px.reshape(2, 1)
                    S = self.H_kf @ P_pred @ self.H_kf.T + self.R_kf
                    K = P_pred @ self.H_kf.T @ np.linalg.inv(S)
                    self.x_kf = x_pred + K @ (z - self.H_kf @ x_pred)
                    self.P_kf = (np.eye(4) - K @ self.H_kf) @ P_pred

                    kf_px = self.x_kf[:2, 0]
                    motion_step = float(np.linalg.norm(raw_px - self.smooth_px))
                    dyn_alpha = self.alpha_min + (self.alpha_max - self.alpha_min) * min(
                        motion_step / self.vel_scale_px, 1.0
                    )
                    self.smooth_px = dyn_alpha * kf_px + (1.0 - dyn_alpha) * self.smooth_px
                    self.smooth_wh = self.alpha_size * raw_wh + (1.0 - self.alpha_size) * self.smooth_wh
                    self.smooth_vel = self.x_kf[2:4, 0].copy()
                    curr_raw_wh = (float(raw_wh[0]), float(raw_wh[1]))
                    curr_raw_px = (float(raw_px[0]), float(raw_px[1]))
                    matched = True
                    self.coast_count = 0

            if not matched:
                self.coast_count += 1
                if self.coast_count <= self.max_coast_frames:
                    x_pred[2:4, 0] *= 0.85
                    self.x_kf = x_pred
                    self.P_kf = P_pred
                    self.smooth_px = self.x_kf[:2, 0].copy()
                    self.smooth_vel = self.x_kf[2:4, 0].copy()
                    coasting = True
                else:
                    self.reset_tracking()

        if self.is_tracking and self.smooth_px is not None and self.smooth_wh is not None:
            cx, cy = float(self.smooth_px[0]), float(self.smooth_px[1])
            w, h = float(self.smooth_wh[0]), float(self.smooth_wh[1])
            curr_px = (cx, cy)
            curr_bbox = (cx - w / 2.0, cy - h / 2.0, w, h)

        gap_px: Optional[float] = None
        if self.wall.enabled and self._weights_ready and curr_raw_px is not None:
            gap_px = self.wall.update(self._vmax_dark, self._vmax_ref, self._vmax_raw, curr_raw_px, float(self.smooth_wh[0]), dt)
        elif curr_px is None:
            self.wall.reset()

        return DroneDetection(
            found=curr_px is not None,
            centroid_px=curr_px,
            bbox_px=curr_bbox,
            velocity_px_s=(float(self.smooth_vel[0]), float(self.smooth_vel[1])),
            mask=bw,
            coasting=coasting,
            raw_wh_px=curr_raw_wh,
            raw_px=curr_raw_px,
            wall_gap_px=gap_px,
        )
