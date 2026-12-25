"""Lab 2 v9 upgraded real-time drone tracker (Hybrid GMM + Static BG + Shadow Removal + Kalman + Adaptive EMA)."""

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
        self.red_band_assist = vcfg.get("red_band_assist", False)
        self.band_red = None

        self.pre_min_area = int(vcfg.get("pre_min_area_px", 15))
        self.close_radius = int(vcfg.get("morph_close_radius", 4))
        self.min_area = int(vcfg.get("min_area_px", 60))
        self.init_min_area = int(vcfg.get("init_min_area_px", 110))
        self.max_area = int(vcfg.get("max_area_px", 15000))

        self.max_jump_px = float(vcfg.get("max_jump_px", 160.0))
        self.max_coast_frames = int(vcfg.get("max_coast_frames", 8))
        self.ignore_initial_seam = vcfg.get("ignore_initial_seam", False)
        self.seam_skipped = False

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
        if self.red_band_assist:
            # Restrict extra evidence to the red board paint. A dark drone over
            # dark red can have almost no grayscale contrast.
            b, g, r = cv2.split(frame_bgr)
            self.band_red = np.where(cv2.subtract(r, cv2.max(b,g)) > 42, r, 0).astype(np.uint8)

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

    def _segment_foreground(self, frame_bgr: np.ndarray) -> np.ndarray:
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

        if self.band_red is not None:
            red = frame_bgr[:, :, 2]
            bw[(cv2.subtract(self.band_red, red) > 38) & (red < 100)] = 255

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

    def update(self, frame_bgr: np.ndarray, dt: float, *, launch=False) -> DroneDetection:
        """Process one frame and return filtered drone position & mask."""
        dt = max(float(dt), 1e-3)
        bw = self._segment_foreground(frame_bgr)

        num_labels, _, stats, centroids = cv2.connectedComponentsWithStats(bw, connectivity=8)
        candidates = []
        self.seam_skipped = False
        for idx in range(1, num_labels):
            area = float(stats[idx, cv2.CC_STAT_AREA])
            if self.min_area <= area <= self.max_area:
                x, y, w, h = stats[idx, :4]
                # Daytime R423: the board edge was ~190 x 5, the Tello ~47 x 15.
                # During launch the silhouette may briefly merge with this line.
                # Let the existing predictor bridge it. No filtering during a lap.
                if (self.ignore_initial_seam and launch
                        and ((w >= 70 and w >= 6*h) or (h >= 24 and h >= 2*w))):
                    self.seam_skipped = True
                    continue
                cx, cy = centroids[idx]
                candidates.append((area, np.array([cx, cy], dtype=np.float64), np.array([w, h], dtype=np.float64)))

        curr_px: Optional[Tuple[float, float]] = None
        curr_bbox: Optional[Tuple[float, float, float, float]] = None
        curr_raw_wh: Optional[Tuple[float, float]] = None
        coasting = False

        if not self.is_tracking:
            init_cands = [c for c in candidates if c[0] >= self.init_min_area]
            if init_cands:
                _, raw_px, raw_wh = max(init_cands, key=lambda c: c[0])
                self.x_kf = np.array([[raw_px[0]], [raw_px[1]], [0.0], [0.0]], dtype=np.float64)
                self.P_kf = np.eye(4, dtype=np.float64) * 50.0
                self.smooth_px = raw_px.copy()
                self.smooth_wh = raw_wh.copy()
                self.smooth_vel = np.zeros(2, dtype=np.float64)
                curr_raw_wh = (float(raw_wh[0]), float(raw_wh[1]))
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
            if candidates:
                dists = [float(np.linalg.norm(c[1] - pred_px)) for c in candidates]
                best_i = int(np.argmin(dists))
                if dists[best_i] <= self.max_jump_px:
                    _, raw_px, raw_wh = candidates[best_i]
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

        return DroneDetection(
            found=curr_px is not None,
            centroid_px=curr_px,
            bbox_px=curr_bbox,
            velocity_px_s=(float(self.smooth_vel[0]), float(self.smooth_vel[1])),
            mask=bw,
            coasting=coasting,
            raw_wh_px=curr_raw_wh,
        )


def calibrated_tracker(cfg, samples, reference, *, field):
    """Start from a new background, never mix frames from a previous calibration.

    R423 uses static subtraction for position and the red channel for width.
    Both must see the same scene, after the camera has settled. Other modes
    retain their original multi-frame learning, in particular MOG2.
    """
    tracker = DroneVisionTracker(cfg)
    if field and tracker.method == "bg_diff":
        tracker.learn_background_frame(reference)
    else:
        for sample in samples:
            tracker.learn_background_frame(sample)
    return tracker
