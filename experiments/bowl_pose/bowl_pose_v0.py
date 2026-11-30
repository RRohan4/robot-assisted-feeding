"""Bowl pose (tilt relative to the TABLE plane, low side, rim centre) from the two cameras only: no arm joints.
Handoff task C, first version. Offline on saved snapshots (perception_server /snap npz: realsense_bgr/depth, zed_bgr).

  python bowl_pose.py SNAP.npz [SNAP2.npz ...] [--prior x,y,z] [--no-contact]

1. Table plane: RealSense depth points near the dominant plane (as perception_server.table_plane), bowl-arm frame.
2. Bowl mask per camera: SAM 2 with a BOX prompt around the bowl's prior position (the bowl, beans included).
3. Model: the measured bowl profile (config/bowl_profile_2026-11-21_ruler.json, outer wall) as a surface of
   revolution at pose (rim-top centre c, axis n). Its silhouette in each camera = convex hull of the projected surface.
4. Fit c, n so both silhouettes match both masks' convex hulls (symmetric contour distance, in mm at the bowl), from
   several starting tilts; optional soft contact: the bowl's lowest point on the table.
Reports tilt = angle(n, table normal), the low-side azimuth, residuals, and writes overlays next to the npz."""
import argparse, json, sys, time
from pathlib import Path
import cv2
import numpy as np
from scipy.optimize import minimize
from scipy.spatial.transform import Rotation

ROOT = Path.home()/'feeding'
sys.path[:0] = [str(ROOT/'src')]
from feeding import two_camera as tc

ap = argparse.ArgumentParser()
ap.add_argument('npz', nargs='+')
ap.add_argument('--prior', default=None, help='bowl centre prior x,y,z (arm frame, m); default /tmp/wheel_arm.json bowl_tri')
ap.add_argument('--no-contact', action='store_true', help='no soft "lowest point on the table" term')
ap.add_argument('--cams', default='realsense,zed')
ap.add_argument('--no-opening', action='store_true', help='outline only (no SAM mask of the bowl opening)')
ap.add_argument('--out', default=None)
ap.add_argument('--rs-scale', type=float, default=.94, help='RealSense depth scale about the camera (as wheel_tilt.wheel_geometry): '
                'fixes the table OFFSET in the arm frame; the normal is unaffected')
ap.add_argument('--bowl-scale', type=float, default=1.061, help='arm frame vs metric: 1.058 / 1.064 on two flat frames, Nov 28')
ap.add_argument('--fit-scale', action='store_true', help='FLAT bowl only: fit the bowl scale (tilt held at 0) and print it')
ap.add_argument('--cap-mm', type=float, default=6., help='observed outline points farther than this from the model count this '
                'much (the wheel, shadows, beans spilling over)')
a = ap.parse_args()

# the ARM-calibrated camera pair (realsense/zed_bowlarm.json): their pixels agree with each other. (The metric pair,
# two_camera_metric.json, puts the ZED 3.6 cm / 1.8 deg elsewhere: stale for the ZED.) This frame is a few % off
# metric scale, so the metric bowl model gets a scale factor (--bowl-scale; --fit-scale fits it on a FLAT bowl).
CAMS = dict(zip(('realsense', 'zed'), tc.load()))
use = a.cams.split(',')
prof = json.loads((ROOT/'config/bowl_profile_2026-11-21_ruler.json').read_text())
RZ = np.array(prof['outer_rh'], float)            # (r, z): z from the rim top (0) down to the base (-0.064)
RZ = RZ[np.linspace(0, len(RZ) - 1, 40).astype(int)]
R_IN = prof['rim_inner_diameter_m']/2                # the opening: the inner rim circle at the rim top
ANG = np.linspace(0, 2*np.pi, 90, endpoint=False)
prior = (np.array([float(v) for v in a.prior.split(',')]) if a.prior else
         np.array(json.loads(Path('/tmp/wheel_arm.json').read_text())['bowl_tri'], float))


def basis(n):
    e1 = np.cross(n, [1., 0, 0]) if abs(n[0]) < .9 else np.cross(n, [0, 1., 0])
    e1 /= np.linalg.norm(e1)
    return e1, np.cross(n, e1)


S = a.bowl_scale


def rim_pts(c, n):
    e1, e2 = basis(n)
    return c + S*R_IN*(np.cos(ANG)[:, None]*e1 + np.sin(ANG)[:, None]*e2)


def model_pts(c, n):
    e1, e2 = basis(n)
    r, z = S*RZ[:, 0][:, None], S*RZ[:, 1][:, None]
    return (c + (r*np.cos(ANG))[..., None]*e1 + (r*np.sin(ANG))[..., None]*e2 + z[..., None]*n).reshape(-1, 3)


def table_plane(depth, cam):
    """The table (arm frame, normal up) from the RealSense depth, offset corrected by --rs-scale."""
    H, W = depth.shape; v, u = np.mgrid[:H, :W]; ok = depth > 0
    P = cam.point(np.c_[u[ok], v[ok]], depth[ok])[::5]; n, d = np.array([0, 0, 1.]), .038
    for thr in (.03, .01, .005, .003):
        n, d = tc.fit_plane(P[np.abs(P @ n + d) < thr])
    return n, -n @ cam.center*(1 - a.rs_scale) + a.rs_scale*d


_sam = None
def sam_box(bgr, box=None, point=None):
    global _sam
    import torch
    from PIL import Image
    from transformers import Sam2Model, Sam2Processor
    if _sam is None:
        _sam = (Sam2Processor.from_pretrained('facebook/sam2.1-hiera-large'),
                Sam2Model.from_pretrained('facebook/sam2.1-hiera-large').to('cuda').eval())
    proc, sam = _sam
    img = Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
    kw = (dict(input_boxes=[[list(map(float, box))]]) if box is not None else
          dict(input_points=[[[[float(point[0]), float(point[1])]]]], input_labels=[[[1]]]))
    inp = proc(images=img, return_tensors='pt', **kw).to('cuda')
    with torch.inference_mode():
        out = sam(**inp, multimask_output=True)
    m = proc.post_process_masks(out.pred_masks.cpu(), inp['original_sizes'])[0].numpy()[0] > 0
    sc = out.iou_scores[0, 0].float().cpu().numpy()
    return m, sc


def nm(f, x0, steps, **kw):
    """Nelder-Mead with a real initial simplex (scipy's default steps are 0.00025 for zero entries: stuck at 0)."""
    x0 = np.asarray(x0, float)
    simplex = np.vstack([x0] + [x0 + np.eye(len(x0))[i]*steps[i] for i in range(len(x0))])
    return minimize(f, x0, method='Nelder-Mead', options=dict(initial_simplex=simplex, **kw))


def resample(poly, n=200):
    p = np.vstack([poly, poly[:1]]).astype(float)
    s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]
    t = np.linspace(0, s[-1], n, endpoint=False)
    return np.c_[np.interp(t, s, p[:, 0]), np.interp(t, s, p[:, 1])]


def hull_of(uv):
    return cv2.convexHull(np.asarray(uv, np.float32)).reshape(-1, 2)


def poly_dist(poly, pts):
    c = poly.reshape(-1, 1, 2).astype(np.float32)
    return np.array([cv2.pointPolygonTest(c, (float(x), float(y)), True) for x, y in pts])


def run(path):
    global S
    t0 = time.time()
    z = np.load(path)
    n_tab, d_tab = table_plane(z['realsense_depth'], CAMS['realsense'])
    # prior pose: flat, rim top 65 mm above the table over the prior centre
    c0 = prior - (prior @ n_tab + d_tab)*n_tab + .065*S*n_tab
    obs, info = {}, {}
    for name in use:
        cam, bgr = CAMS[name], z[f'{name}_bgr']
        uv = cam.project(model_pts(c0, n_tab))[0]
        lo, hi = uv.min(0), uv.max(0); pad = .2*(hi - lo)
        box = np.r_[np.clip(lo - pad, 0, None), np.minimum(hi + pad, bgr.shape[1::-1])]
        masks, sc = sam_box(bgr, box)
        # SAM's three masks: keep the one whose area is closest to the prior silhouette's
        area_exp = cv2.contourArea(hull_of(uv))
        k = int(np.argmin([abs(np.log(max(m.sum(), 1)/area_exp)) for m in masks]))
        m = masks[k]
        ys, xs = np.nonzero(m)
        H = hull_of(np.c_[xs, ys])
        zc = cam.project(c0)[1][0]
        obs[name] = dict(mask=m, hull=H, pts=resample(H), mm_per_px=zc/cam.K[0, 0]*1e3, box=box)
        info[name] = dict(sam_score=float(sc[k]), area_ratio=float(m.sum()/area_exp), mm_per_px=obs[name]['mm_per_px'])

    e1, e2 = basis(n_tab)
    def pose(x):
        n = Rotation.from_rotvec(np.deg2rad(x[3])*e1 + np.deg2rad(x[4])*e2).as_matrix() @ n_tab
        return c0 + x[:3]*1e-3, n

    def cost(x, detail=False):
        c, n = pose(x)
        P = model_pts(c, n)
        per = {}
        for name in use:
            o = obs[name]
            Hm = hull_of(CAMS[name].project(P)[0])
            k = o['mm_per_px']
            d1 = np.minimum(np.abs(poly_dist(Hm, o['pts']))*k, a.cap_mm)   # observed outline -> model (capped: wheel, shadow)
            d2 = poly_dist(o['hull'], resample(Hm))*k                        # model outline: + inside the observed hull
            d2 = np.where(d2 < 0, -d2*2., np.minimum(d2, a.cap_mm))           # outside the mask: full (x2), inside: capped
            per[name] = float(np.mean(np.r_[d1, d2]))
            if o.get('open') is not None:                 # the opening (inner rim ellipse) vs SAM's opening mask
                Rm = hull_of(CAMS[name].project(rim_pts(c, n))[0])
                e1_ = np.minimum(np.abs(poly_dist(Rm, o['open_pts']))*k, a.cap_mm)
                e2_ = np.minimum(np.abs(poly_dist(o['open'], resample(Rm)))*k, a.cap_mm)
                per[name + '_open'] = float(np.mean(np.r_[e1_, e2_]))
        h_min = float((P @ n_tab + d_tab).min())*1e3
        f = sum(per.values()) + (0. if a.no_contact else .3*h_min**2/10.)
        return (f, per, h_min) if detail else f

    if a.fit_scale:                                   # flat bowl: centre + scale, tilt 0
        def cs(x):
            global S
            S = x[3]
            return cost(np.r_[x[:3], 0, 0])
        best_s = min((nm(cs, np.r_[dx, dy, 0, s0], [5, 5, 5, .02], xatol=1e-3, fatol=1e-4, maxiter=800)
                      for dx, dy in [(0, 0), (20, 0), (-20, 0), (0, 20), (0, -20)] for s0 in (1., 1.05)), key=lambda r: r.fun)
        S = float(best_s.x[3])
        print(f'[fit-scale] bowl scale {S:.4f} (cost {best_s.fun:.2f})', flush=True)
    # 1) flat, centre only (from a few offsets), 2) everything, from that centre and several starting tilts
    def fit_flat(starts):
        flat = None
        for dx, dy in starts:
            r = nm(lambda x: cost(np.r_[x, 0, 0]), np.r_[dx, dy, 0], [5, 5, 5], xatol=.1, fatol=1e-3, maxiter=400)
            if flat is None or r.fun < flat.fun:
                flat = r
        return flat
    flat = fit_flat([(0, 0), (30, 0), (-30, 0), (0, 30), (0, -30)])
    if not a.no_opening:
        # the opening: SAM from a point just inside the rim centre (flat-fit pose); keep the mask that best matches the
        # projected inner rim (IoU); the beans or the whole bowl lose
        c_f, n_f = pose(np.r_[flat.x, 0, 0])
        for name in use:
            cam, bgr, o = CAMS[name], z[f'{name}_bgr'], obs[name]
            Rm = hull_of(cam.project(rim_pts(c_f, n_f))[0])
            ref = np.zeros(bgr.shape[:2], np.uint8); cv2.fillPoly(ref, [np.round(Rm).astype(np.int32)], 1); ref = ref > 0
            masks, sc = sam_box(bgr, point=cam.project(c_f - .015*S*n_f)[0][0])
            iou = [float((m & ref).sum()/max((m | ref).sum(), 1)) for m in masks]
            k = int(np.argmax(iou))
            info[name].update(open_iou_flat=round(iou[k], 3), open_score=float(sc[k]))
            if iou[k] > .5:
                ys, xs = np.nonzero(masks[k]); Ho = hull_of(np.c_[xs, ys])
                o.update(open=Ho, open_pts=resample(Ho), open_mask=masks[k])
        flat = fit_flat([tuple(flat.x[:2]), (0, 0)])
    best = None
    for t1, t2 in [(0, 0), (10, 0), (-10, 0), (0, 10), (0, -10), (20, 0), (-20, 0), (0, 20), (0, -20)]:
        r = nm(cost, np.r_[flat.x, t1, t2], [3, 3, 3, 3, 3], xatol=.05, fatol=1e-3, maxiter=800)
        if best is None or r.fun < best.fun:
            best = r
    flat_f = cost(np.r_[flat.x, 0, 0], True)
    f, per, h_min = cost(best.x, True)
    c, n = pose(best.x)
    tilt = float(np.degrees(np.arccos(np.clip(n @ n_tab, -1, 1))))
    low = -(n - (n @ n_tab)*n_tab)                     # the rim's low side (opposite the axis' lean), arm frame
    az = float(np.degrees(np.arctan2(low[1], low[0]))) if tilt > .5 else None
    res = dict(npz=Path(path).name, tilt_deg=round(tilt, 2), low_side_az_arm_deg=None if az is None else round(az, 1),
               rim_centre_arm=np.round(c, 4).tolist(), bowl_scale=round(S, 4), height_mm=round(float(c @ n_tab + d_tab)*1e3, 1),
               lowest_point_mm=round(h_min, 1), residual_mm={k: round(v, 2) for k, v in per.items()},
               flat_fit=dict(cost=round(flat_f[0], 2), residual_mm={k: round(v, 2) for k, v in flat_f[1].items()}, lowest_point_mm=round(flat_f[2], 1)),
               cost=round(f, 2),
               table_normal_arm=np.round(n_tab, 4).tolist(), cams=info, seconds=round(time.time() - t0, 2))
    # overlays: observed hull (green), fitted model hull (red), prior (blue)
    out = Path(a.out) if a.out else Path(path).parent
    for name in use:
        img = z[f'{name}_bgr'].copy(); o = obs[name]
        img[o['mask']] = (.6*img[o['mask']] + .4*np.array([0, 255, 255])).astype(np.uint8)
        if o.get('open_mask') is not None:
            img[o['open_mask']] = (.6*img[o['open_mask']] + .4*np.array([255, 0, 255])).astype(np.uint8)
            cv2.polylines(img, [np.round(hull_of(CAMS[name].project(rim_pts(c, n))[0])).astype(np.int32)], True, (0, 0, 255), 1)
        for poly, col in ((o['hull'], (0, 255, 0)), (hull_of(CAMS[name].project(model_pts(c, n))[0]), (0, 0, 255)),
                          (hull_of(CAMS[name].project(model_pts(c0, n_tab))[0]), (255, 0, 0))):
            cv2.polylines(img, [np.round(poly).astype(np.int32)], True, col, 1)
        x0, y0, x1, y1 = o['box'].astype(int)
        crop = img[max(y0 - 20, 0):y1 + 20, max(x0 - 20, 0):x1 + 20]
        cv2.imwrite(str(out/f'{Path(path).stem}_bowlpose_{name}.jpg'), cv2.resize(crop, None, fx=3, fy=3))
    return res


for p in a.npz:
    try:
        print(json.dumps(run(p)), flush=True)
    except Exception as e:
        print(json.dumps(dict(npz=Path(p).name, error=repr(e))), flush=True)
