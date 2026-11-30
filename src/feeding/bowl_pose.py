"""The bowl's pose from the two cameras only (no arm joints): tilt relative to the TABLE plane, low side, rim centre.
METRIC frame: the RealSense colour camera at the origin, its depth corrected and the ZED placed by a 25 mm checkerboard
(config/calibration/two_camera_metric_20261128.json, experiments/board_camera_link.py). The bowl model is the measured
profile at true size; the table is the RealSense's metric depth. No scale / offset tuning (Rohan, Nov 28: no hand-tuned
numbers). Results also come in the bowl arm's frame (directions exact; positions approximate: that calibration is a
few % off metric scale).

Why cameras: the wheel on the bowl spins in the bowl arm's jaws by design (it absorbs grasp misses), so the joints
cannot say how the bowl sits (Rohan, Nov 28).

Per frame pair:
1. table plane from the RealSense's metric depth, or a given/cached plane (ZED-only mode)
2. SAM 2: each image encoded ONCE (both in one batch); decoded twice: the whole bowl (box prompt) and its opening
   (point just inside the rim; the mask that best overlaps the projected inner rim)
3. model: the measured bowl profile (outer wall, inner rim) at pose (rim-top centre c, axis n)
4. fit c, n (5 DOF; scipy least_squares, robust loss): per camera the model silhouette (convex hull of the projected
   surface) vs the bowl mask's hull, and the projected inner rim vs the opening mask's hull, as distances in mm at
   the bowl (precomputed signed distance fields: each evaluation is a vectorised lookup), saturated at cap_mm so the
   wheel / gripper / shadows cannot dominate; a soft term keeps the lowest point on the table.
   Cold start: flat fit of the centre, then tilt freed from 5 starting tilts. Warm start (tracking): one solve.

  from feeding.bowl_pose import BowlPose, Sam2Prompter
  bp = BowlPose(Sam2Prompter.load())
  r = bp.estimate({'realsense': (bgr, depth), 'zed': (bgr, depth)}, prior=xyz)     # or warm=r
"""
import json
import time
from pathlib import Path

import cv2
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

from . import two_camera as tc

ROOT = Path(__file__).resolve().parents[2]
PROFILE = ROOT/'config/bowl_profile_2026-11-21_ruler.json'
METRIC_CAL = ROOT/'config/calibration/two_camera_metric_20261128.json'
TABLE_CAL = ROOT/'config/calibration/table_metric_20261128.json'      # experiments/bowl_pose/table_calib.py


# ------------------------------------------------------------------------------------------------ SAM
class Sam2Prompter:
    """SAM 2 with the image encoded once and several prompts decoded on it."""

    def __init__(self, proc, model, dtype='bfloat16'):
        import torch
        self.torch, self.proc, self.model = torch, proc, model
        self.dtype = getattr(torch, dtype) if isinstance(dtype, str) else dtype

    @classmethod
    def load(cls, name='facebook/sam2.1-hiera-large', dtype='bfloat16'):
        from transformers import Sam2Model, Sam2Processor
        return cls(Sam2Processor.from_pretrained(name), Sam2Model.from_pretrained(name).to('cuda').eval(), dtype)

    def _ctx(self):
        t = self.torch
        return t.autocast('cuda', dtype=self.dtype, enabled=self.dtype != t.float32)

    def embed(self, bgrs):
        """Encode images (one batch). Returns a handle per image for decode()."""
        from PIL import Image
        t = self.torch
        imgs = [Image.fromarray(cv2.cvtColor(b, cv2.COLOR_BGR2RGB)) for b in bgrs]
        pi = self.proc(images=imgs, return_tensors='pt')
        with t.inference_mode(), self._ctx():
            emb = self.model.get_image_embeddings(pi['pixel_values'].to('cuda'))
        t.cuda.synchronize()                                   # (timing: the encoder runs asynchronously)
        return [dict(emb=[e[i:i + 1] for e in emb], size=pi['original_sizes'][i:i + 1]) for i in range(len(bgrs))]

    def decode_many(self, hs, boxes=None, points=None, labels=None):
        """decode() for several images in ONE forward: one box, or a set of points (k, 2) with labels (1 positive,
        0 negative; default all positive), per image. Returns [(masks, scores)]."""
        t = self.torch
        emb = [t.cat([h['emb'][l] for h in hs]) for l in range(len(hs[0]['emb']))]
        size = t.cat([h['size'] for h in hs])
        if boxes is not None:
            p = self.proc(input_boxes=[[list(map(float, b))] for b in boxes], original_sizes=size, return_tensors='pt')
            kw = dict(input_boxes=p['input_boxes'].to('cuda'))
        else:
            pts = [np.atleast_2d(q) for q in points]
            lab = labels or [[1]*len(q) for q in pts]
            p = self.proc(input_points=[[[[float(x), float(y)] for x, y in q]] for q in pts],
                          input_labels=[[list(map(int, l))] for l in lab], original_sizes=size, return_tensors='pt')
            kw = dict(input_points=p['input_points'].to('cuda'), input_labels=p['input_labels'].to('cuda'))
        with t.inference_mode(), self._ctx():
            out = self.model(image_embeddings=emb, multimask_output=True, **kw)
            ms = self.proc.post_process_masks(out.pred_masks.float(), size.to('cuda'))
        sc = out.iou_scores.float().cpu().numpy()
        return [((m[0] > 0).cpu().numpy(), sc[i, 0]) for i, m in enumerate(ms)]

    def decode(self, h, box=None, point=None):
        """Three masks (3, H, W) bool and their scores for a box or a single positive point (pixels)."""
        t = self.torch
        if box is not None:
            p = self.proc(input_boxes=[[list(map(float, box))]], original_sizes=h['size'], return_tensors='pt')
            kw = dict(input_boxes=p['input_boxes'].to('cuda'))
        else:
            p = self.proc(input_points=[[[[float(point[0]), float(point[1])]]]], input_labels=[[[1]]],
                          original_sizes=h['size'], return_tensors='pt')
            kw = dict(input_points=p['input_points'].to('cuda'), input_labels=p['input_labels'].to('cuda'))
        with t.inference_mode(), self._ctx():
            out = self.model(image_embeddings=h['emb'], multimask_output=True, **kw)
            m = self.proc.post_process_masks(out.pred_masks.float(), h['size'].to('cuda'))[0][0] > 0   # upsampled on the GPU
        return m.cpu().numpy(), out.iou_scores[0, 0].float().cpu().numpy()


# ------------------------------------------------------------------------------------------------ 2-D helpers
def hull_of(uv):
    return cv2.convexHull(np.asarray(uv, np.float32)).reshape(-1, 2).astype(float)


def resample(poly, n):
    p = np.vstack([poly, poly[:1]])
    s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]
    t = np.linspace(0, s[-1], n, endpoint=False)
    return np.c_[np.interp(t, s, p[:, 0]), np.interp(t, s, p[:, 1])]


def convex_dist(pts, poly):
    """Distance (px) from points to a CONVEX polygon's boundary, as the largest signed distance to its edge lines (one
    matrix product): exact inside, a lower bound outside near a vertex. Unsigned."""
    a = poly
    e = np.roll(poly, -1, 0) - a
    L = np.linalg.norm(e, axis=1)
    keep = L > 1e-6
    a, e, L = a[keep], e[keep], L[keep]
    nrm = np.c_[e[:, 1], -e[:, 0]]/L[:, None]
    if np.mean(((poly.mean(0) - a)*nrm).sum(1)) > 0:         # make the edge normals point out of the polygon
        nrm = -nrm
    sd = (pts @ nrm.T) - (a*nrm).sum(1)[None]
    return np.abs(sd.max(1))


def clean(mask):
    """SAM mask -> its largest connected piece after a 3x3 opening (stray speckles stretched the convex hull)."""
    m = cv2.morphologyEx(mask.astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    n, lab, st, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
    if n <= 1:
        return mask
    return lab == 1 + int(np.argmax(st[1:, cv2.CC_STAT_AREA]))


class Region:
    """A mask's convex hull with its signed distance field (+ inside, px) on a padded ROI, and boundary samples."""

    def __init__(self, mask, n=120, pad=80):
        ys, xs = np.nonzero(mask)
        self.hull = hull_of(np.c_[xs, ys])
        self.pts = resample(self.hull, n)
        H, W = mask.shape
        self.x0, self.y0 = max(int(xs.min()) - pad, 0), max(int(ys.min()) - pad, 0)
        x1, y1 = min(int(xs.max()) + pad, W), min(int(ys.max()) + pad, H)
        fill = np.zeros((y1 - self.y0, x1 - self.x0), np.uint8)
        cv2.fillPoly(fill, [np.round(self.hull - [self.x0, self.y0]).astype(np.int32)], 1)
        self.sdf = (cv2.distanceTransform(fill, cv2.DIST_L2, 5) - cv2.distanceTransform(1 - fill, cv2.DIST_L2, 5)).astype(float)
        self.area = float(cv2.contourArea(self.hull.astype(np.float32)))

    def lookup(self, uv):
        """Bilinear signed distance at uv; points off the ROI get the edge value minus their distance to the ROI."""
        H, W = self.sdf.shape
        x, y = uv[:, 0] - self.x0, uv[:, 1] - self.y0
        xc, yc = np.clip(x, 0, W - 1.001), np.clip(y, 0, H - 1.001)
        x0, y0 = xc.astype(int), yc.astype(int)
        fx, fy = xc - x0, yc - y0
        s = self.sdf
        v = (s[y0, x0]*(1 - fx)*(1 - fy) + s[y0, x0 + 1]*fx*(1 - fy) + s[y0 + 1, x0]*(1 - fx)*fy
             + s[y0 + 1, x0 + 1]*fx*fy)
        return v - np.hypot(x - xc, y - yc)


# ------------------------------------------------------------------------------------------------ estimator
class BowlPose:
    def __init__(self, sam=None, calib=METRIC_CAL, cap_mm=6., contact_w=.03, profile=PROFILE, quality=True,
                 free_scale=False, table_cal=TABLE_CAL):
        """Everything in the METRIC two-camera frame (calib: RealSense colour camera at the origin, its depth corrected
        and the ZED placed by a 25 mm checkerboard; experiments/board_camera_link.py), the measured bowl profile at
        its true size, the table from the RealSense's metric depth. No scale or offset tuning.
        quality=True (Rohan: quality over speed, ~1 s is fine): 24 profile rings x 48, the 3 best tilt-grid points
        solved (+ the flat pose); False: 10 x 36, one solve."""
        self.quality, self.sam, self.cap, self.contact_w = quality, sam, cap_mm, contact_w
        # free_scale: a DIAGNOSTIC (not for use): also fit the bowl's size; in a true metric frame it should read ~1.00
        self.free_scale, self.scale_prior_w = free_scale, 0.
        j = json.loads(Path(calib).read_text())
        dc = j['depth_correction']
        self.cams = {'realsense': tc.CameraCal(np.eye(4), np.array(j['intrinsics']['realsense']), dc['realsense']['a'],
                                               dc['realsense']['b']),
                     'zed': tc.CameraCal(np.array(j['T_realsense_zed']), np.array(j['intrinsics']['zed']), dc['zed']['a'],
                                         dc['zed']['b'])}
        self.calib = str(calib)
        # the table: a MEASURED plane (normal from the checkerboard's pixels, offset from the RealSense depth near it;
        # table_calib.py) when there is one: the RealSense depth's own plane orientation is off by 2-4 deg away from
        # its calibrated depth range (Nov 28). Otherwise fitted from the depth per frame.
        self.table_cal = None
        if table_cal is not None and Path(table_cal).exists():
            t = json.loads(Path(table_cal).read_text())
            self.table_cal = (np.array(t['normal'], float), float(t['offset']))
        # to report in the bowl arm's frame: its RealSense pose (arm calibration; a few % off metric scale, so arm-frame
        # POSITIONS are approximate; directions are exact)
        self.T_arm_rs = tc.CameraCal.load('realsense').T_base_camera
        scale = 1.
        self.scale = scale
        prof = json.loads(Path(profile).read_text())
        rz = np.array(prof['outer_rh'], float)
        rz = rz[np.linspace(0, len(rz) - 1, 24 if quality else 10).astype(int)]
        ang = np.linspace(0, 2*np.pi, 48 if quality else 36, endpoint=False)
        # local frame: (e1, e2, n) components of the body points and the inner rim (n = axis out of the opening)
        self.body = scale*np.stack([np.outer(rz[:, 0], np.cos(ang)).ravel(), np.outer(rz[:, 0], np.sin(ang)).ravel(),
                                    np.repeat(rz[:, 1], len(ang))], 1)
        r_in = prof['rim_inner_diameter_m']/2
        self.rz_out, self.r_in = np.array(prof['outer_rh'], float), scale*r_in
        self.rim = scale*np.c_[r_in*np.cos(ang), r_in*np.sin(ang), np.zeros(len(ang))]
        self.height = scale*prof['height_m']
        self.table = None                                   # last (n, d), for ZED-only frames

    # -- geometry
    @staticmethod
    def basis(n):
        e1 = np.cross(n, [1., 0, 0]) if abs(n[0]) < .9 else np.cross(n, [0, 1., 0])
        e1 /= np.linalg.norm(e1)
        return np.stack([e1, np.cross(n, e1), n])            # rows e1, e2, n

    def world(self, local, c, n):
        return c + local @ self.basis(n)

    def table_plane(self, depth, cam):
        """The table in this frame from the RealSense's (corrected) depth, normal pointing up (toward the camera).
        Start: the arm frame's table (z = 0.038 m, approx. here), then fits on points within shrinking distances."""
        H, W = depth.shape
        v, u = np.mgrid[:H:3, :W:3]
        dd = depth[::3, ::3]
        ok = dd > 0
        P = cam.point(np.c_[u[ok], v[ok]], dd[ok])
        R, t = self.T_arm_rs[:3, :3], self.T_arm_rs[:3, 3]
        n, d = R.T @ np.array([0, 0, 1.]), float(t[2] + .038)
        for thr in (.08, .03, .01, .005, .003):
            n, d = tc.fit_plane(P[np.abs(P @ n + d) < thr])
            if n @ cam.center + d < 0:                      # the camera on the + side: normal up
                n, d = -n, -d
        return n, float(d)

    def prior_from_arm(self, p_arm, n_t, d_t):
        """A bowl-arm-frame position -> this frame without the arm frame's scale error: its RealSense PIXEL (the arm
        calibration's pixels are right) cast onto the table plane raised by half the bowl's height."""
        rs_arm = tc.CameraCal.load('realsense')
        uv = rs_arm.project(np.asarray(p_arm, float))[0]
        return tc.ray_plane(self.cams['realsense'], uv, n_t, d_t - self.height/2)[0]

    def to_arm(self, X):
        """Metric-frame points -> the bowl arm's frame. The arm calibration (realsense_bowlarm.json, and the spoon arm's
        external_camera.json, the same pose) was solved on the RealSense's RAW depth, this frame on its corrected depth
        (depth_true = a*d + b): undo the correction along each pixel ray first, else positions are off by ~7 cm at 0.8 m
        (Nov 29: rim 60 mm too high in the spoon frame). One robot frame, one depth model for it."""
        X = np.atleast_2d(np.asarray(X, float))
        cam = self.cams['realsense']
        z = X[:, 2:3]
        X_raw = X*((z - cam.depth_b)/cam.depth_a)/z
        return X_raw @ self.T_arm_rs[:3, :3].T + self.T_arm_rs[:3, 3]

    def pose_to_arm(self, c, n):
        """Rim centre and axis in the bowl arm's frame: the rim circle mapped point by point (to_arm), refitted."""
        P = self.to_arm(self.world(self.rim, c, n))
        ca = P.mean(0)
        na = np.linalg.svd(P - ca)[2][2]
        if na @ (self.T_arm_rs[:3, :3] @ n) < 0:
            na = -na
        return ca, na

    # -- main
    def estimate(self, frames, prior_arm=None, warm=None, table=None, overlay_dir=None, tag='bowl', guard_cost=1.3,
                 guard_deg=10., prior=None):
        """estimate_once(); a warm (tracking) result is redone cold when its cost grew by more than guard_cost x the
        warm result's, or the tilt moved more than guard_deg from it (a lost track)."""
        r = self.estimate_once(frames, prior, warm, table, overlay_dir, tag, prior_arm)
        if warm is not None and (r['cost'] > guard_cost*warm['cost'] or abs(r['tilt_deg'] - warm['tilt_deg']) > guard_deg):
            p = prior if prior is not None or prior_arm is not None else warm['rim_centre']
            r2 = self.estimate_once(frames, p, None, table, overlay_dir, tag, prior_arm)
            r2['retracked'] = dict(warm_tilt=r['tilt_deg'], warm_cost=r['cost'], seconds=r['seconds'])
            r2['seconds'] = round(r2['seconds'] + r['seconds'], 3)
            return r2 if r2['cost'] < r['cost'] else dict(r, retracked='kept warm', seconds=r2['seconds'])
        return r

    def estimate_once(self, frames, prior=None, warm=None, table=None, overlay_dir=None, tag='bowl', prior_arm=None):
        """frames: {cam name: (bgr, depth or None)}. prior: bowl centre guess in THIS (metric) frame, or prior_arm in
        the bowl arm's frame; used when not warm.
        warm: a previous result (tracking: one solve from it, prompts from it). Returns a dict (see the end)."""
        t0 = time.time()
        tm = {}
        names = [k for k in ('realsense', 'zed') if k in frames]
        if table is not None:
            n_t, d_t = table
        elif self.table_cal is not None:
            n_t, d_t = self.table_cal
        elif 'realsense' in frames and frames['realsense'][1] is not None:
            n_t, d_t = self.table_plane(frames['realsense'][1], self.cams['realsense'])
        elif self.table is not None:
            n_t, d_t = self.table
        else:
            raise ValueError('no table plane: give table=(n, d) or a RealSense depth frame')
        self.table = (n_t, d_t)
        tm['table'] = time.time() - t0
        R_t = self.basis(n_t)
        if warm is not None:
            c0, nn0 = np.array(warm['rim_centre']), np.array(warm['axis'])
        else:
            p = np.asarray(prior, float) if prior is not None else self.prior_from_arm(prior_arm, n_t, d_t)
            c0, nn0 = p - (p @ n_t + d_t)*n_t + self.height*n_t, n_t.copy()

        t1 = time.time()
        H = self.sam.embed([frames[k][0] for k in names])
        tm['sam_encode'] = time.time() - t1
        t1 = time.time()
        obs, info, boxes, uvs = {}, {}, [], []
        for k in names:
            cam, bgr = self.cams[k], frames[k][0]
            uv = cam.project(self.world(self.body, c0, nn0))[0]
            lo, hi = uv.min(0), uv.max(0)
            pad = .25*(hi - lo)                                     # same box cold or tracking (it shapes the mask)
            boxes.append(np.r_[np.clip(lo - pad, 0, None), np.minimum(hi + pad, bgr.shape[1::-1])])
            uvs.append(uv)
        dec = self.sam.decode_many(H, boxes=boxes)
        for k, h, box, uv, (masks, sc) in zip(names, H, boxes, uvs, dec):
            cam = self.cams[k]
            a_exp = cv2.contourArea(hull_of(uv).astype(np.float32))
            masks = [clean(m) for m in masks]
            j = int(np.argmin([abs(np.log(max(m.sum(), 1)/a_exp)) for m in masks]))
            z = cam.project(c0)[1][0]
            obs[k] = dict(body=Region(masks[j]), mm=z/cam.K[0, 0]*1e3, box=box, mask=masks[j], h=h)
            info[k] = dict(bowl_score=round(float(sc[j]), 3), area_ratio=round(float(masks[j].sum()/a_exp), 3))
        tm['sam_bowl'] = time.time() - t1

        def pose(x):
            n = Rotation.from_rotvec(np.deg2rad(x[3])*R_t[0] + np.deg2rad(x[4])*R_t[1]).as_matrix() @ n_t
            return x0c + x[:3]*1e-3, n

        cap = self.cap
        sat = lambda d: cap*np.tanh(np.abs(d)/cap)                  # saturates at cap_mm: the wheel, gripper, shadows
        # residuals whose squares are |distance|: the cost is the MEAN distance per term (L1, robust), as v0
        l1 = lambda d: (d*d + .25)**.25/np.sqrt(len(d))

        ncall = [0]

        def resid(x):
            ncall[0] += 1
            c, n = pose(x)
            B = self.basis(n)*(1 + x[5]/100)                           # scaled basis: the bowl's size (scale %)
            out = []
            for k in names:
                o, cam = obs[k], self.cams[k]
                P = c + self.body @ B
                Hm = hull_of(cam.project(P)[0])
                s = o['body'].lookup(resample(Hm, 60))*o['mm']           # model outline vs the bowl mask (+ inside)
                r = np.where(s < 0, 2*np.abs(s), sat(s))                 # outside the mask: full (x2); inside: saturated
                d = sat(convex_dist(o['body'].pts, Hm)*o['mm'])            # the mask's outline vs the model's
                out += [l1(r), l1(d)]
                if 'open' in o:
                    rim = cam.project(c + self.rim @ B)[0]
                    s2 = sat(o['open'].lookup(rim)*o['mm'])
                    d2 = sat(convex_dist(o['open'].pts, rim)*o['mm'])
                    out += [l1(s2), l1(d2)]
            h_min = float(((c + self.body @ B) @ n_t + d_t).min())*1e3
            out.append([np.sqrt(self.contact_w)*h_min, np.sqrt(self.scale_prior_w)*x[5]])
            return np.concatenate([np.atleast_1d(v) for v in out])

        def solve(x_init, idx):
            """least_squares over the parameters idx of x = (centre mm x3, tilt deg x2, scale %)."""
            x_init = np.asarray(x_init, float)
            idx = list(idx)

            def f(y):
                x = x_init.copy()
                x[idx] = y
                return resid(x)
            # forward differences with FIXED steps (0.3 mm, 0.2 deg, 0.2 %): scipy's relative default (1e-3 x value)
            # is far below a pixel, so the silhouette did not change and those columns came out zero
            hs = np.array([.3, .3, .3, .2, .2, .2])[idx]

            def jac(y):
                f0 = f(y)
                return np.stack([(f(y + np.eye(len(y))[i]*hs[i]) - f0)/hs[i] for i in range(len(y))], 1)
            r = least_squares(f, x_init[idx], jac=jac, x_scale=np.array([5, 5, 5, 3, 3, 1.])[idx], max_nfev=60,
                              xtol=1e-4, ftol=1e-5)
            x = x_init.copy()
            x[idx] = r.x
            return x, float(np.sum(r.fun**2)), r.nfev

        sc_idx = [5] if self.free_scale else []
        t1 = time.time()
        nfev = 0
        x0c = c0
        # 1) outline only, bowl held flat: the centre (from the prior / the last pose's centre)
        x_start, _, ne = solve(np.zeros(6), [0, 1, 2] + sc_idx)
        nfev += ne
        tm['fit_outline'] = time.time() - t1

        # 2) the opening (the region inside the rim) per camera: SAM with positive points at the rim centre and on
        #    the far inner wall, a negative point on the near OUTER wall (else SAM returns the whole bowl); keep the
        #    mask that best overlaps the projected inner rim and is clearly smaller than the whole bowl
        t1 = time.time()
        c_s, n_s = pose(x_start)
        B = self.basis(n_s)*(1 + x_start[5]/100)
        pts, labs = [], []
        zi = np.argsort(self.rz_out[:, 1])                    # outer wall radius 30 mm below the rim
        r_out = self.scale*float(np.interp(-.03, self.rz_out[zi, 1], self.rz_out[zi, 0]))
        for k in names:
            cam = self.cams[k]
            v = cam.center - c_s
            v = v - (v @ n_s)*n_s
            v /= np.linalg.norm(v)
            P = np.array([c_s - .015*n_s, c_s - .5*self.r_in*v - .025*n_s, c_s + (r_out + .001)*v - .03*n_s])
            pts.append(cam.project(P)[0])
            labs.append([1, 1, 0])
        dec = self.sam.decode_many([obs[k]['h'] for k in names], points=pts, labels=labs)
        for k, (masks, sc) in zip(names, dec):
            cam, o = self.cams[k], obs[k]
            rim = cam.project(c_s + self.rim @ B)[0]
            ref = np.zeros(o['mask'].shape, np.uint8)
            cv2.fillPoly(ref, [np.round(rim).astype(np.int32)], 1)
            ref = ref > 0
            masks = [clean(m) for m in masks]
            body_a = o['mask'].sum()
            iou = [float((m & ref).sum()/max((m | ref).sum(), 1)) if m.sum() < .9*body_a else 0. for m in masks]
            j = int(np.argmax(iou))
            info[k].update(open_iou=round(iou[j], 3), open_score=round(float(sc[j]), 3),
                           open_area_ratio=round(float(masks[j].sum()/max(body_a, 1)), 3))
            if iou[j] > .5:
                o['open'] = Region(masks[j])
                o['open_mask'] = masks[j]
        tm['sam_open'] = time.time() - t1

        # 3) everything: from the best points of a coarse tilt grid (cost only) about the flat-fit centre, plus the
        #    last pose when tracking; the lowest cost wins (so tracking is never worse than a cold start)
        t1 = time.time()
        g = [np.r_[x_start[:3], a, b, x_start[5]] for a in (-24, -12, 0, 12, 24) for b in (-24, -12, 0, 12, 24) if a*a + b*b <= 900]
        g = sorted(g, key=lambda y: float(np.sum(resid(y)**2)))
        starts = g[:3] if self.quality else g[:1]
        if not any(abs(y[3]) + abs(y[4]) < 1e-9 for y in starts):
            starts.append(np.r_[x_start[:3], 0, 0, x_start[5]])          # always the flat-fit pose itself
        if warm is not None:
            v = Rotation.align_vectors([nn0], [n_t])[0].as_rotvec()
            starts.append(np.r_[0, 0, 0, np.degrees(v @ R_t[0]), np.degrees(v @ R_t[1]),
                                (warm.get('bowl_scale', self.scale)/self.scale - 1)*100])
        best = None
        for xs_ in starts:
            x, cst, ne = solve(xs_, [0, 1, 2, 3, 4] + sc_idx)
            nfev += ne
            if best is None or cst < best[1]:
                best = (x, cst)
        x, cst = best
        flat_cost = float(np.sum(resid(np.r_[x[:3], 0, 0, x[5]])**2))
        tm['fit'] = time.time() - t1

        c, n = pose(x)
        tilt = float(np.degrees(np.arccos(np.clip(n @ n_t, -1, 1))))
        c_arm, n_arm = self.pose_to_arm(c, n)
        low = self.T_arm_rs[:3, :3] @ (n - (n @ n_t)*n_t)      # the rim's low side (the opening axis leans TOWARD it; sign fixed Nov 29), arm frame
        az = float(np.degrees(np.arctan2(low[1], low[0]))) if tilt > .5 else None
        S_ = 1 + x[5]/100
        P = c + S_*self.body @ self.basis(n)
        res = dict(tilt_deg=round(tilt, 2), low_side_az_arm_deg=None if az is None else round(az, 1),
                   rim_centre=c.tolist(), axis=n.tolist(), rim_centre_arm=np.round(c_arm, 4).tolist(),
                   axis_arm=n_arm.tolist(), frame='metric (RealSense camera)', calib=self.calib, bowl_scale=round(self.scale*S_, 4), height_mm=round(float(c @ n_t + d_t)*1e3, 1),
                   lowest_point_mm=round(float((P @ n_t + d_t).min())*1e3, 1), cost=round(cst, 3),
                   flat_cost=round(flat_cost, 3), table=[n_t.tolist(), d_t], cams=info, nfev=nfev, warm=warm is not None,
                   times_ms={k: round(v*1e3, 1) for k, v in tm.items()}, n_resid=ncall[0], seconds=round(time.time() - t0, 3))
        if overlay_dir is not None:
            self.overlay(frames, obs, c, n, c0, nn0, Path(overlay_dir), tag, S_)
        return res

    def overlay(self, frames, obs, c, n, c0, n0, out, tag, S_=1.):
        out.mkdir(parents=True, exist_ok=True)
        for k, o in obs.items():
            cam, img = self.cams[k], frames[k][0].copy()
            img[o['mask']] = (.6*img[o['mask']] + .4*np.array([0, 255, 255])).astype(np.uint8)
            if 'open_mask' in o:
                img[o['open_mask']] = (.6*img[o['open_mask']] + .4*np.array([255, 0, 255])).astype(np.uint8)
            B, B0 = self.basis(n)*S_, self.basis(n0)
            for poly, col in ((o['body'].hull, (0, 255, 0)), (hull_of(cam.project(c + self.body @ B)[0]), (0, 0, 255)),
                              (cam.project(c + self.rim @ B)[0], (0, 0, 255)),
                              (hull_of(cam.project(c0 + self.body @ B0)[0]), (255, 0, 0))):
                cv2.polylines(img, [np.round(poly).astype(np.int32)], True, col, 1)
            x0, y0, x1, y1 = o['box'].astype(int)
            crop = img[max(y0 - 20, 0):y1 + 20, max(x0 - 20, 0):x1 + 20]
            cv2.imwrite(str(out/f'{tag}_bowlpose_{k}.jpg'), cv2.resize(crop, None, fx=3, fy=3))
