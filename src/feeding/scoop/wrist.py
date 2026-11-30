"""Wrist camera on the spoon: the spoon's fixed footprint in the image, the touch-off detector and the fill estimate.

The camera is rigid with the spoon, so the spoon's pixels never move. The footprint is the spoon model (dish inside
face + neck top) projected through the hand-eye calibration (config/calibration/wrist_hand_eye.json: camera ->
gripperframe, the frame the spoon's mount_offset / R_mount are given in) and the wrist lens calibration. A pixel of the
footprint is "visible" while it still looks like the empty spoon in a reference frame taken in free air
(SpoonView.capture_reference, stored in config/calibration/spoon_view.npz).

  touch-off   tip band (dish pixels within tip_band_mm of the tip along the spoon axis) < visible_threshold visible
              (sim, experiments/scrape_transic sec. 5 and wrist_depth: on a thin layer it fires at first spoon-floor
              contact, 0.1-0.3 mm; on a pile it fires late but consistently, ~11 mm in, hence the calibrated bias)
  fill        covered fraction of the dish footprint after the lift (the stop rule: near empty below empty_cover)

Sim results are with perfect rendering; on the robot lighting, blur and auto-exposure matter (the gain is normalised
per frame over the footprint, and the thresholds are config).
"""
import json

import cv2
import numpy as np


def spoon_model_points(spoon, n=24):
    """Spoon-frame points on the dish's inside face (with spoon-frame x) and along the top of the neck."""
    pts = []
    for sr in np.linspace(0, .97, n//2):
        for phi in np.linspace(0, 2*np.pi, n, endpoint=False):
            x, y = spoon.xc + spoon.a*sr*np.cos(phi), spoon.b*sr*np.sin(phi)
            pts.append([x, y, spoon.surface_z(x, y)])
    dish = np.array(pts)
    neck = np.array([[x, y, 0.] for x in np.linspace(.005, spoon.s['neck'], 8) for y in (-.004, .004)])
    return dish, neck


class SpoonView:
    """Footprint masks of the spoon in the (unrotated) wrist image."""

    def __init__(self, spoon, T_gripper_camera, camera_matrix, dist, size, tip_band_mm=6., shift_px=(0, 0), erode_px=3):
        self.size = tuple(int(v) for v in size)               # (width, height)
        self.K, self.dist = np.asarray(camera_matrix, float), np.asarray(dist, float)
        T = np.asarray(T_gripper_camera, float)
        self.R_gc, self.t_gc = T[:3, :3], T[:3, 3]
        self.spoon = spoon
        dish, neck = spoon_model_points(spoon)
        W, H = self.size
        shift = np.asarray(shift_px, float)
        tip_x = spoon.tip[0]
        self.dish = self._hull_mask(self.project(dish) + shift, erode_px)
        self.tip_band = self._hull_mask(self.project(dish[dish[:, 0] > tip_x - tip_band_mm/1e3]) + shift, erode_px) & self.dish
        self.neck = self._hull_mask(self.project(neck) + shift, erode_px) & ~self.dish
        self.footprint = self.dish | self.neck
        self.in_view = float(self.dish.sum()) > 50 and float(self.tip_band.sum()) > 20

    @classmethod
    def from_calibration(cls, spoon, hand_eye_path, cfg):
        he = json.loads(open(hand_eye_path).read())
        intr = he['intrinsics']
        size = (intr['image_size']['width'], intr['image_size']['height'])
        return cls(spoon, he['T_gripper_camera'], intr['camera_matrix'], intr['distortion_coefficients'], size,
                   cfg.get('tip_band_mm', 6.), cfg.get('mask_shift_px', (0, 0)), cfg.get('erode_px', 3))

    def project(self, pts_spoon):
        """Spoon-frame points -> pixel coordinates (N, 2); points behind the camera are dropped."""
        sp = self.spoon
        site = sp.mount_offset + np.asarray(pts_spoon) @ sp.R_mount.T
        cam = (site - self.t_gc) @ self.R_gc                    # camera <- gripperframe
        cam = cam[cam[:, 2] > .005]
        if not len(cam):
            return np.zeros((0, 2))
        px, _ = cv2.projectPoints(cam.reshape(-1, 1, 3), np.zeros(3), np.zeros(3), self.K, self.dist)
        return px.reshape(-1, 2)

    def _hull_mask(self, px, erode_px):
        W, H = self.size
        m = np.zeros((H, W), np.uint8)
        if len(px) >= 3:
            hull = cv2.convexHull(np.round(px).astype(np.int32))
            cv2.fillConvexPoly(m, hull, 1)
            if erode_px > 0:
                m = cv2.erode(m, np.ones((2*erode_px+1, 2*erode_px+1), np.uint8))
        return m.astype(bool)

    def overlay(self, frame):
        """BGR picture of the masks over an RGB frame (dish green, tip band red, neck blue)."""
        img = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR).copy()
        for mask, colour in ((self.neck, (255, 0, 0)), (self.dish, (0, 255, 0)), (self.tip_band, (0, 0, 255))):
            cs, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
            cv2.drawContours(img, cs, -1, colour, 2)
        return img


def visible(frame, reference, mask, chroma_tol=.06, brightness_range=(.6, 1.6)):
    """Per-pixel 'still shows the empty spoon' over `mask` (bool array over the mask's pixels). The frame's overall gain
    against the reference is normalised over the mask first (auto-exposure), then a pixel is visible if its chromaticity
    (r, g normalised by the sum) is within chroma_tol and its brightness ratio within brightness_range."""
    f = frame[mask].astype(float) + 1.
    r = reference[mask].astype(float) + 1.
    sf, sr = f.sum(1), r.sum(1)
    gain = np.median(sf/sr)
    ratio = sf/(sr*gain)
    chroma = np.abs(f[:, :2]/sf[:, None] - r[:, :2]/sr[:, None]).max(1)
    return (chroma < chroma_tol) & (ratio > brightness_range[0]) & (ratio < brightness_range[1])


def tip_visibility(frame, reference, view, cfg):
    """Fraction of the tip band that still shows the spoon (1 = nothing in the dish tip)."""
    v = visible(frame, reference, view.tip_band, cfg.get('chroma_tol', .06), cfg.get('brightness_range', (.6, 1.6)))
    return float(v.mean()) if v.size else float('nan')


def dish_coverage(frame, reference, view, cfg):
    """Fraction of the dish footprint covered by something that is not the empty spoon (beans), 0 = empty."""
    v = visible(frame, reference, view.dish, cfg.get('chroma_tol', .06), cfg.get('brightness_range', (.6, 1.6)))
    return float(1. - v.mean()) if v.size else float('nan')


class TouchDetector:
    """Fires when the tip-band visibility stays below `visible_threshold` for `frames_below` consecutive frames."""

    def __init__(self, cfg):
        self.th, self.n = float(cfg.get('visible_threshold', .95)), int(cfg.get('frames_below', 2))
        self.below = 0
        self.history = []

    def __call__(self, vis):
        self.history.append(vis)
        self.below = self.below + 1 if np.isfinite(vis) and vis < self.th else 0
        return self.below >= self.n


class ContactByLag:
    """Fallback touch-off: a capped joint lags its command by more than contact_error_deg for contact_steps steps
    (the capped arm stalls on the floor / in the pile)."""

    def __init__(self, cfg):
        self.th, self.n = float(cfg.get('contact_error_deg', 1.5)), int(cfg.get('contact_steps', 3))
        self.count = 0

    def __call__(self, err_deg):
        self.count = self.count + 1 if err_deg and max(err_deg.values()) > self.th else 0
        return self.count >= self.n


class ErrorJump:
    """Stiff-arm contact: a pitch joint's error (deg, command - measured) moves more than stiff_contact_error_deg off
    its own recent level (median over the window stiff_window_s ago .. stiff_gap_s ago, ~20 ms steps) for
    contact_steps steps. The P-only servos sit a steady ~1 deg short in free air; that offset drifts slowly with the
    motion, a block (contact) makes it grow quickly."""

    def __init__(self, cfg, step_s=.02):
        self.th = float(cfg.get('stiff_contact_error_deg', 1.0))
        self.n = int(cfg.get('contact_steps', 3))
        self.win = max(int(cfg.get('stiff_window_s', 1.0)/step_s), 5)
        self.gap = max(int(cfg.get('stiff_gap_s', .15)/step_s), 1)
        self.joints = tuple(cfg.get('stiff_joints', ('shoulder_lift', 'elbow_flex', 'wrist_flex')))
        self.hist, self.count, self.last = [], 0, ''

    def __call__(self, err_deg):
        if not err_deg:
            return False
        e = np.array([err_deg.get(j, 0.) for j in self.joints], float)
        self.hist.append(e)
        if len(self.hist) < self.win//2 + self.gap:
            return False
        ref = np.median(np.array(self.hist[-(self.win + self.gap):-self.gap]), 0)
        d = np.abs(e) - np.abs(ref)            # only growth: a block makes the arm fall further behind
        self.count = self.count + 1 if d.max() > self.th else 0
        if self.count >= self.n:
            j = int(np.argmax(d))
            self.last = f'{self.joints[j]} {e[j]:+.2f} deg vs {ref[j]:+.2f}'
            return True
        return False


class EmptyStreak:
    """Stop rule: after `n` consecutive near-empty scoops, stop (or ask for help). n = 0 disables it."""

    def __init__(self, n):
        self.n, self.streak, self.history = int(n), 0, []

    def add(self, near_empty):
        """Record one scoop; True when the session should stop / prompt."""
        self.history.append(bool(near_empty))
        self.streak = self.streak + 1 if near_empty else 0
        return self.n > 0 and self.streak >= self.n

    def reset(self):
        self.streak = 0


def touch_surface(mode, tip_z_fire, clearance_fire, bias):
    """What a touch-off measured. pile: the bean surface height (m, world z) = tip z at the stop + bias['pile'].
    floor: how far the real floor is above the modelled one (m) = model spoon-floor clearance at the stop - bias['floor']
    (the believed bowl is then shifted by that)."""
    if mode == 'floor':
        return float(clearance_fire - bias.get('floor', 0.))
    return float(tip_z_fire + bias.get('pile', 0.))
