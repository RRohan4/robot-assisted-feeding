"""Long-running perception server for the wheel grip (Macchiato): RealSense + ZED stay open, SAM 2 stays on the GPU.
Everything is in the BOWL-ARM frame (config/calibration/{realsense,zed}_bowlarm.json).

  scripts/zed_sdk/zed_env.sh .venv/bin/python scripts/scratch_wheel/perception_server.py     (in tmux)
  curl -s 'localhost:8765/wheel'                 find the wheel near its last position (or ?near=x,y,z, arm frame m)
  curl -s 'localhost:8765/snap?tag=T&q=...'      save both images (+ fingertip overlay for raw joint q, rad)
  curl -s 'localhost:8765/ping'
  curl -s 'localhost:8765/bowl?track=1'          bowl tilt vs the table from the cameras only (feeding.bowl_pose):
                                                 track=1 warm-starts from the last result; prior=x,y,z (arm frame, m)
                                                 for a cold start (default: /tmp/wheel_arm.json bowl_tri, else the last
                                                 result); reset=1 forgets the last result; overlay=TAG writes
                                                 outputs/cfg_probe/TAG_bowlpose_*.jpg

/wheel: SAM is prompted with a grid of points around the last wheel position in BOTH cameras (one batched call per
camera). A RealSense mask and a ZED mask are the wheel when their centroids triangulate to the same point (ray gap
< 6 mm) and both are the size of a 48 mm disc at that range. Then: axle = the disc normal whose projections best
overlap both masks (grid + refine, on crops), bowl = SAM from a point 10 cm along the axle on each side (the side
with a bowl-sized mask). Writes /tmp/wheel_arm.json (grip_arm.py --use-fit) and outputs/cfg_probe/live_wheel_*.jpg.
"""
import json, sys, time, traceback, warnings
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from urllib.parse import urlparse, parse_qs
import cv2, numpy as np, torch
ROOT = Path(__import__('os').environ.get('FEEDING_ROOT', Path.home()/'feeding')); sys.path[:0] = [str(ROOT/s) for s in ('src', 'experiments')]
from feeding.zed_camera import use_sdk_env; use_sdk_env()
from feeding import bowl_arm as BA, two_camera as tc
import dual_camera_calib as D
from PIL import Image
from transformers import Sam2Model, Sam2Processor
from scipy.optimize import minimize

PORT, WHEEL_R = 8765, .024
OUT = ROOT/'outputs/cfg_probe'; STATE = Path('/tmp/wheel_arm.json')
CAL = {'realsense': None, 'zed': None}


def log(*a):
    print(time.strftime('%H:%M:%S'), *a, flush=True)


t0 = time.time()
ZED_ONLY = '--zed-only' in sys.argv          # the RealSense is in use elsewhere (scoop_real.py): snaps are ZED only
RS, ZED = (None if ZED_ONLY else D.RealSense(frames=3)), D.Zed('NEURAL', 'HD720', frames=2)
CAL['realsense'], CAL['zed'] = tc.load()
proc = Sam2Processor.from_pretrained('facebook/sam2.1-hiera-large')
sam = Sam2Model.from_pretrained('facebook/sam2.1-hiera-large').to('cuda').eval()
OFF = np.array(json.loads((BA.CALIBRATION_DIR/'realsense_bowlarm.json').read_text())['bowl_arm_joint_offsets_deg'])
KIN = BA.arm_kinematics(None, table=False)
from feeding.bowl_pose import BowlPose, Sam2Prompter
BOWL = BowlPose(Sam2Prompter(proc, sam, 'float32'))   # shares the loaded SAM; fp32; metric frame (two_camera_metric_20261128)
BOWL_LAST = {}
log(f'cameras + SAM ready in {time.time() - t0:.1f} s')


def grab():
    """(bgr, depth) per camera, captured back to back."""
    return {'zed': ZED.capture()} if RS is None else {'realsense': RS.capture(), 'zed': ZED.capture()}


def table_plane(depth):
    cam = CAL['realsense']; H, W = depth.shape; v, u = np.mgrid[:H, :W]; ok = depth > 0
    P = cam.point(np.c_[u[ok], v[ok]], depth[ok])[::7]; n, d = np.array([0, 0, 1.]), .038
    for thr in (.03, .01, .005, .003):
        n, d = tc.fit_plane(P[np.abs(P @ n + d) < thr])
    return n, d


def sam_points(bgr, pts, best_only=False):
    """SAM masks for N single-point prompts, one encoder pass. Returns masks (N, K, H, W) bool, scores (N, K);
    best_only: K = 1, the top-scoring of SAM's three masks per prompt (only those are upsampled: fast)."""
    img = Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
    pts = [[[float(x), float(y)]] for x, y in pts]
    inp = proc(images=img, input_points=[pts], input_labels=[[[1]]*len(pts)], return_tensors='pt').to('cuda')
    with torch.inference_mode():
        out = sam(**inp, multimask_output=True)
    pm, sc = out.pred_masks.cpu(), out.iou_scores[0].float().cpu().numpy()
    if best_only:
        k = sc.argmax(1)
        pm = pm[:, np.arange(len(k)), k][:, :, None]
        sc = sc[np.arange(len(k)), k][:, None]
    m = proc.post_process_masks(pm, inp['original_sizes'])[0].numpy() > 0
    return m, sc


def disc_px_area(cam, X):
    """Expected image area (px) of a face-on 48 mm disc at X (upper bound; oblique views are smaller)."""
    z = cam.project(X)[1][0]
    return np.pi*(cam.K[0, 0]*WHEEL_R/z)**2


def candidates(name, bgr, prior, up):
    """Distinct wheel-sized masks from a grid of prompts around the prior (arm frame)."""
    cam = CAL[name]
    e1 = np.cross(up, [0, 1., 0]); e1 /= np.linalg.norm(e1); e2 = np.cross(up, e1)
    g = np.arange(-.14, .1401, .04)
    P = np.array([prior + x*e1 + y*e2 for x in g for y in g])
    uv = cam.project(P)[0]
    H, W = bgr.shape[:2]
    keep = (uv[:, 0] > 2) & (uv[:, 0] < W - 2) & (uv[:, 1] > 2) & (uv[:, 1] < H - 2)
    uv, P = uv[keep], P[keep]
    masks, scores = sam_points(bgr, uv, best_only=True)
    out = []
    for i in range(len(uv)):
        m = masks[i, 0]; a = int(m.sum()); a_exp = disc_px_area(cam, P[i])
        if not (.15*a_exp < a < 1.6*a_exp) or scores[i, 0] < .5:
            continue
        ys, xs = np.nonzero(m)
        hull = cv2.convexHull(np.c_[xs, ys].astype(np.int32)); solid = a/max(cv2.contourArea(hull), 1)
        if solid < .8:
            continue
        c = np.array([xs.mean(), ys.mean()])
        if any(np.linalg.norm(c - o['c']) < 4 for o in out):
            continue
        out.append(dict(mask=m, area=a, c=c, score=float(scores[i, 0])))
    return out


def fit_axle(masks, c0, up):
    """Disc normal (+ small centre shift) whose projections best overlap the two masks (IoU on crops)."""
    e1 = np.cross(up, [1., 0, 0]); e1 /= np.linalg.norm(e1); e2 = np.cross(up, e1)
    t = np.linspace(0, 2*np.pi, 48, endpoint=False)
    crops = {}
    for name, m in masks.items():
        ys, xs = np.nonzero(m); pad = 20
        x0, y0 = max(xs.min() - pad, 0), max(ys.min() - pad, 0)
        crops[name] = (m[y0:ys.max() + pad, x0:xs.max() + pad], np.array([x0, y0]))

    def nrm(az, el):
        return np.cos(el)*(np.cos(az)*e1 + np.sin(az)*e2) + np.sin(el)*up

    def cost(x):
        az, el, dx, dy, dz = x
        n = nrm(az, el); c = c0 + [dx, dy, dz]
        b1 = np.cross(n, up if abs(n @ up) < .9 else e1); b1 /= np.linalg.norm(b1); b2 = np.cross(n, b1)
        P = c + WHEEL_R*(np.cos(t)[:, None]*b1 + np.sin(t)[:, None]*b2)
        s = 0
        for name, (M, o) in crops.items():
            D_ = np.zeros(M.shape, np.uint8)
            cv2.fillPoly(D_, [np.round(CAL[name].project(P)[0] - o).astype(np.int32)], 1)
            D_ = D_.astype(bool); s += (M & D_).sum()/max((M | D_).sum(), 1)
        return -s/2
    grid = [(cost([az, el, 0, 0, 0]), az, el) for az in np.deg2rad(np.arange(0, 180, 6)) for el in np.deg2rad([-20, -10, 0, 10, 20])]
    _, az, el = min(grid)
    r = minimize(cost, [az, el, 0, 0, 0], method='Nelder-Mead', options=dict(maxiter=300, xatol=1e-4, fatol=1e-4))
    az, el, dx, dy, dz = r.x
    return nrm(az, el), c0 + [dx, dy, dz], -r.fun


def hor_(v, n):
    return v - (v @ n)*n


def find_wheel(prior=None):
    t_start = time.time()
    fr = grab(); log(f'  grab {time.time() - t_start:.1f} s')
    n, d = table_plane(fr['realsense'][1]); log(f'  table {time.time() - t_start:.1f} s')
    st = json.loads(STATE.read_text()) if STATE.exists() else {}
    if prior is None:
        prior = np.array(st.get('centre_fit') or st.get('centre_tri') or [.17, -.12, .08])
    prior = np.asarray(prior, float)
    cand = {name: candidates(name, fr[name][0], prior, n) for name in ('realsense', 'zed')}
    log(f'  candidates rs {len(cand["realsense"])} zed {len(cand["zed"])}: {time.time() - t_start:.1f} s')
    rs, zed = CAL['realsense'], CAL['zed']
    pairs = []
    for a in cand['realsense']:
        for b in cand['zed']:
            X, gap = tc.triangulate(rs, a['c'], zed, b['c']); X, gap = X[0], gap[0]
            h = X @ n + d
            log(f'    pair rs {np.round(a["c"]).tolist()} ({a["area"]} px, exp {disc_px_area(rs, X):.0f}) zed {np.round(b["c"]).tolist()} '
                f'({b["area"]} px, exp {disc_px_area(zed, X):.0f}): gap {gap*1e3:.1f} mm, {h*1e3:.0f} mm up, {np.linalg.norm(X - prior)*1e3:.0f} mm from prior')
            if gap > .015:
                continue
            ok = all(.15*disc_px_area(CAL[k], X) < m['area'] < 1.6*disc_px_area(CAL[k], X) for k, m in (('realsense', a), ('zed', b)))
            if ok and -.02 < h < .25:
                pairs.append((np.linalg.norm(X - prior) + 2*gap, X, gap, a, b))
    for name in ('realsense', 'zed'):
        img = fr[name][0].copy()
        for o in cand[name]:
            cnt, _ = cv2.findContours(o['mask'].astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
            cv2.drawContours(img, cnt, -1, (0, 255, 0), 1)
        cv2.circle(img, tuple(CAL[name].project(prior)[0][0].astype(int)), 5, (255, 0, 255), 2)
        cv2.imwrite(str(OUT/f'live_cand_{name}.jpg'), img)
    if not pairs:
        raise RuntimeError(f'no wheel: {len(cand["realsense"])} RealSense and {len(cand["zed"])} ZED wheel-sized masks, '
                           f'none matching in 3D within 15 cm of {np.round(prior, 3).tolist()}')
    _, X, gap, a, b = min(pairs, key=lambda p: p[0])
    masks = {'realsense': a['mask'], 'zed': b['mask']}
    axle, c, iou = fit_axle(masks, X, n); log(f'  axle {time.time() - t_start:.1f} s')
    axle_h = axle - (axle @ n)*n; axle_h /= np.linalg.norm(axle_h)
    # bowl: on one side of the wheel along the axle
    bowl, side_info = None, []
    for s in (1, -1):
        Pb = c + s*.10*axle_h - .02*n
        mb = {}
        for name in ('realsense', 'zed'):
            m, sc = sam_points(fr[name][0], CAL[name].project(Pb)[0])
            a_exp = disc_px_area(CAL[name], Pb)*(.08/WHEEL_R)**2            # a ~16 cm bowl at that range
            fit = [k for k in np.argsort(-sc[0]) if .25*a_exp < m[0, k].sum() < 2.5*a_exp]
            mb[name] = m[0, fit[0]] if fit else np.zeros_like(m[0, 0])
        cb = [np.array(np.nonzero(mb[k])[::-1]).mean(1) if mb[k].any() else np.zeros(2) for k in ('realsense', 'zed')]
        B, bg = tc.triangulate(rs, cb[0], zed, cb[1])
        area_ok = all(mb[k].any() for k in mb) and bg[0] < .03 and np.linalg.norm(hor_(B[0] - c, n)) < .16
        log(f'  bowl side {s:+d}: areas {[int(mb[k].sum()) for k in mb]}, gap {bg[0]*1e3:.0f} mm, '
            f'{np.linalg.norm(hor_(B[0] - c, n))*1e3:.0f} mm from the wheel -> {"bowl" if area_ok else "no"}')
        side_info.append((area_ok, s, B[0], float(bg[0]), mb))
    good = [x for x in side_info if x[0]]
    pick = min(good or side_info, key=lambda x: x[3])
    _, s, bowl, bgap, mbowl = pick
    # Which side of the wheel is the bowl? Depth says it without any mask (a bowl full of beans has no bowl-sized
    # mask): the bowl side stands up off the table, the other side is table. Then the bowl centre follows from the
    # wheel (rigid: glued to the rim), not from a mask's centroid.
    side_by, hgt = ('mask' if good else 'guess'), {}
    try:
        dep = fr['realsense'][1]; Hh, Ww = dep.shape
        e1 = np.cross(n, axle_h); e1 /= np.linalg.norm(e1)
        for s_ in (1, -1):
            P0 = c + s_*.10*axle_h; P0 = P0 - (P0 @ n + d)*n
            G = np.array([P0 + a_*axle_h + b_*e1 for a_ in np.linspace(-.04, .04, 7) for b_ in np.linspace(-.04, .04, 7)])
            uv = np.round(rs.project(G)[0]).astype(int)
            ok_ = (uv[:, 0] >= 0) & (uv[:, 0] < Ww) & (uv[:, 1] >= 0) & (uv[:, 1] < Hh)
            uv = uv[ok_]; z_ = dep[uv[:, 1], uv[:, 0]]; uv, z_ = uv[z_ > 0], z_[z_ > 0]
            hgt[s_] = float(np.median(rs.point(uv, z_) @ n + d)) if len(z_) > 8 else float('nan')
        if np.isfinite(hgt[1]) and np.isfinite(hgt[-1]) and abs(hgt[1] - hgt[-1]) > .012:
            s_dep = 1 if hgt[1] > hgt[-1] else -1
            if good and s_dep != s:          # a found bowl mask wins: depth saw something else standing up (Nov 29 20:24: the
                log(f'  bowl side from depth: {s_dep:+d} (heights {hgt[1]*1e3:.0f} / {hgt[-1]*1e3:.0f} mm) disagrees with the bowl mask {s:+d}: keeping the mask')
            elif not good:                   # bowl arm stopped in the air / tape measure behind the wheel flipped the side)
                log(f'  bowl side from depth: {s_dep:+d} (heights {hgt[1]*1e3:.0f} / {hgt[-1]*1e3:.0f} mm); no bowl mask')
                s = s_dep
                bowl = c + s*.105*axle_h; bowl = bowl - (bowl @ n + d)*n + .06*n; bgap = 0.
                side_by, good = 'depth', [True]
    except Exception as e:                                # never lose the wheel over this check
        log(f'  depth side check failed: {type(e).__name__}: {e}')
    if not good:
        log('warning: no bowl-sized mask on either side of the wheel; guessing the side with the better match')
    bowl_geo = c + s*.105*axle_h; bowl_geo = bowl_geo - (bowl_geo @ n + d)*n + .06*n
    axle_out = -s*axle_h                                # horizontal axle, pointing from the bowl out through the wheel
    top = c + WHEEL_R*n
    res = dict(frame='bowl arm base', table_normal=n.tolist(), table_offset=float(d), centre_tri=c.tolist(), centre_fit=c.tolist(),
               top_tri=top.tolist(), top=top.tolist(), axle_fit=axle.tolist(), axle=axle_out.tolist(), axle_iou=float(iou),
               tri_gap=float(gap), bowl_tri=bowl.tolist(), bowl_gap=float(bgap), bowl_found=bool(good), bowl_geo=bowl_geo.tolist(), side_by=side_by,
               side_heights_mm=[round(hgt.get(1, float('nan'))*1e3), round(hgt.get(-1, float('nan'))*1e3)],
               wheel_height_mm=float((c @ n + d)*1e3), src='perception_server', time=time.strftime('%H:%M:%S'),
               seconds=round(time.time() - t_start, 2))
    STATE.write_text(json.dumps(res, indent=1))
    for name in ('realsense', 'zed'):
        img = fr[name][0].copy(); cam = CAL[name]
        for m, col in ((mbowl[name], (255, 255, 0)), (masks[name], (0, 255, 0))):
            cnt, _ = cv2.findContours(m.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
            cv2.drawContours(img, cnt, -1, col, 1)
        a0, a1 = cam.project(np.array([c, c + .05*axle_out]))[0].astype(int)
        cv2.arrowedLine(img, tuple(a0), tuple(a1), (0, 0, 255), 2)
        cv2.circle(img, tuple(cam.project(top)[0][0].astype(int)), 3, (0, 255, 255), -1)
        cv2.imwrite(str(OUT/f'live_wheel_{name}.jpg'), img)
        k = a0; h = 70 if name == 'realsense' else 90
        cv2.imwrite(str(OUT/f'live_wheel_{name}_crop.jpg'),
                    cv2.resize(img[max(k[1]-h, 0):k[1]+h, max(k[0]-h, 0):k[0]+h], None, fx=3, fy=3, interpolation=cv2.INTER_CUBIC))
    log(f'wheel at {np.round(c, 3).tolist()} ({res["wheel_height_mm"]:.0f} mm up), axle {np.round(axle_out, 2).tolist()}, '
        f'disc IoU {iou:.2f}, bowl {"found" if good else "GUESSED"}; {res["seconds"]} s')
    return res


def bowl(qs):
    """Camera-only bowl pose (tilt vs the table, low side, rim centre); warm-started from the last call with track=1."""
    if qs.get('reset'):
        BOWL_LAST.clear()
    t_ = time.time()
    fr = grab()
    t_grab = time.time() - t_
    warm = BOWL_LAST.get('r') if qs.get('track') else None
    prior, prior_arm = None, None
    if 'prior' in qs:                                         # arm frame
        prior_arm = [float(x) for x in qs['prior'].split(',')]
    elif BOWL_LAST.get('r'):
        prior = BOWL_LAST['r']['rim_centre']                  # the estimator's (metric) frame
    else:
        prior_arm = json.loads(STATE.read_text())['bowl_tri']
    r = BOWL.estimate(fr, prior_arm=prior_arm, prior=prior, warm=warm, overlay_dir=OUT if qs.get('overlay') else None,
                      tag=qs.get('overlay', 'bowl'))
    BOWL_LAST['r'] = r
    r = dict(r, grab_s=round(t_grab, 3))
    log(f"[bowl] tilt {r['tilt_deg']:.1f} deg, low side {r['low_side_az_arm_deg']} deg (arm frame), rim "
        f"{r['height_mm']:.0f} mm up; {'warm' if r['warm'] else 'cold'} {r['seconds']*1e3:.0f} ms + grab {t_grab*1e3:.0f} ms")
    return r


def snap(tag, q=None):
    fr = grab()
    np.savez(OUT/f'{tag}.npz', q=np.zeros(6) if q is None else np.asarray(q), **{f'{k}_bgr': v[0] for k, v in fr.items()},
             **{f'{k}_depth': v[1] for k, v in fr.items()})
    for name, (bgr, _) in fr.items():
        img = bgr.copy(); cam = CAL[name]; c = None
        if q is not None:
            qq = np.asarray(q, float).copy(); qq[:5] += np.deg2rad(OFF); KIN._update(qq)
            pts = []
            for j, col in (('fixed', (0, 255, 0)), ('moving', (255, 0, 255))):
                P = np.array([KIN._data.geom_xpos[KIN.model.geom(f'{j}_jaw_sph_tip{i}').id] for i in (1, 2, 3)])
                for uv in cam.project(P)[0]:
                    cv2.circle(img, tuple(int(x) for x in uv), 3, col, -1); pts.append(uv)
            c = np.mean(pts, 0).astype(int)
        cv2.imwrite(str(OUT/f'{tag}_{name}.jpg'), img)
        if c is None and STATE.exists():
            c = cam.project(np.array(json.loads(STATE.read_text())['centre_tri']))[0][0].astype(int)
        if c is not None:
            h = 90 if name == 'realsense' else 120
            cv2.imwrite(str(OUT/f'{tag}_{name}_crop.jpg'),
                        cv2.resize(img[max(c[1]-h, 0):c[1]+h, max(c[0]-h, 0):c[0]+h], None, fx=3, fy=3, interpolation=cv2.INTER_CUBIC))
    return dict(saved=tag)


PROFILE = json.loads((ROOT/json.loads((ROOT/'config/scoop_real.json').read_text())['bowl_profile']).read_text())


def _tag_mask(bgr):
    """AprilTag (36h11) pixels grown by half a side (the tag in the bowl reads as texture to SAM): as real_trace.tag_mask."""
    A = cv2.aruco
    g = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    det = A.ArucoDetector(A.getPredefinedDictionary(A.DICT_APRILTAG_36h11), A.DetectorParameters())
    M = np.zeros(g.shape, np.uint8)
    for s in (1, 2):
        cs, ids, _ = det.detectMarkers(cv2.resize(g, None, fx=s, fy=s, interpolation=cv2.INTER_CUBIC) if s > 1 else g)
        for cc in cs:
            q = cc[0]/s; ctr = q.mean(0)
            cv2.fillPoly(M, [np.round(ctr + (q - ctr)*2.).astype(np.int32)], 1)
    return M.astype(bool)


def _axis_dir(P, up):
    """Principal direction (unit, in the table plane) and elongation sqrt(l1/l2) of points P."""
    Q = P - P.mean(0); Q = Q - np.outer(Q @ up, up)
    w, V = np.linalg.eigh(Q.T @ Q/len(Q))
    return V[:, -1], float(np.sqrt(w[-1]/max(w[-2], 1e-12)))


def strip(qs):
    """The bean strip (Rohan Nov 30: drag ALONG it, place the bowl so it lies on the spoon's drag line). Bowl-arm frame;
    uses the last /bowl pose (call /bowl first).
    predicted: the tilted bowl's inner surface (profile, camera rim centre + axis) sampled on a (radius, angle) grid;
    the lowest point and the band within `depth` m above it (the beans fill the trough along the low wall; at a tilt
    it lies along the rim's tangent there). Rough by design: the camera measurement wins.
    measured: SAM on a fresh RealSense frame, prompted on a grid inside the rim's image; the most textured pile-sized
    mask (one blob, inside the rim and below its plane: the same rule as real_trace.pile); its 3-D points' principal
    axis in the table plane."""
    r = BOWL_LAST.get('r')
    if r is None:
        raise ValueError('no bowl pose: call /bowl first')
    Rr = BOWL.T_arm_rs[:3, :3]
    up = Rr @ np.asarray(r['table'][0], float); up /= np.linalg.norm(up); up *= np.sign(up[2]) if up[2] else 1.
    c = np.asarray(r['rim_centre_arm'], float); n = np.asarray(r['axis_arm'], float); n /= np.linalg.norm(n)
    n *= np.sign(n @ up)                                      # out of the opening
    n_now = n
    if qs.get('pool_tilt'):                                   # the beans pooled at a higher tilt (45 cmd, then lowered): same low side, that tilt
        lo_ = n - (n @ up)*up
        if np.linalg.norm(lo_) > 1e-3:
            th_ = np.radians(float(qs['pool_tilt'])); n = np.cos(th_)*up + np.sin(th_)*lo_/np.linalg.norm(lo_)
    e1 = np.cross(n, [1., 0, 0] if abs(n[0]) < .9 else [0, 1., 0]); e1 /= np.linalg.norm(e1); e2 = np.cross(n, e1)
    rh = np.array(PROFILE['inner_rh'], float); rh = rh[np.argsort(rh[:, 0])]
    scale = float(r.get('bowl_scale', 1.)) if qs.get('scale') else 1.
    rho = np.linspace(0, rh[-1, 0], 80); h = np.interp(rho, rh[:, 0], rh[:, 1])
    phi = np.radians(np.arange(0, 360, 2.))
    RHO, PHI = np.meshgrid(rho, phi); Hh = np.meshgrid(h, phi)[0]
    X = c + scale*(RHO[..., None]*(np.cos(PHI)[..., None]*e1 + np.sin(PHI)[..., None]*e2) + Hh[..., None]*n)
    z = X @ up; X, z = X.reshape(-1, 3), z.ravel()
    depth = float(qs.get('depth', .008))                       # ~ one bean layer
    band = X[z < z.min() + depth]
    p_dir, p_ratio = _axis_dir(band, up)
    low = n - (n @ up)*up
    pred = dict(lowest=np.round(X[np.argmin(z)], 4).tolist(), centre=np.round(band.mean(0), 4).tolist(),
                dir=np.round(p_dir, 4).tolist(), ratio=round(p_ratio, 2), depth_m=depth,
                low_side=np.round(low/max(np.linalg.norm(low), 1e-9), 4).tolist())
    pred['tilt_deg'] = round(float(np.degrees(np.arccos(np.clip(n @ up, -1, 1)))), 1)
    out = dict(predicted=pred, tilt_deg=r['tilt_deg'])
    # ---- measured
    if RS is None:
        out['measured'] = None; out['why'] = 'RealSense released'; return out
    t_ = time.time()
    bgr, D_ = RS.capture()
    cam = CAL['realsense']; H_, W_ = D_.shape
    th = np.linspace(0, 2*np.pi, 72, endpoint=False)
    rim_r = float(PROFILE['rim_inner_diameter_m'])/2*scale
    n = n_now; e1 = np.cross(n, [1., 0, 0] if abs(n[0]) < .9 else [0, 1., 0]); e1 /= np.linalg.norm(e1); e2 = np.cross(n, e1)
    ring = cam.project(c + rim_r*(np.cos(th)[:, None]*e1 + np.sin(th)[:, None]*e2))[0].astype(np.int32)
    E = np.zeros((H_, W_), np.uint8); cv2.fillPoly(E, [ring], 1); E = E.astype(bool)
    gv, gu = np.mgrid[0:H_:12, 0:W_:12]; sel = E[gv, gu]
    g_ = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY).astype(float)
    grad = np.hypot(cv2.Sobel(g_, cv2.CV_64F, 1, 0), cv2.Sobel(g_, cv2.CV_64F, 0, 1))
    TAG = _tag_mask(bgr)
    MS, _ = sam_points(bgr, np.c_[gu[sel], gv[sel]])
    best, best_h = None, 40.                                   # below 40 = bare bowl (11-24), beans 58-75 (Nov 29)
    for ms_ in MS:
        for m_ in ms_:
            if not 150 < m_.sum() < 6000 or (m_ & TAG).sum() > .2*m_.sum():
                continue
            v3, u3 = np.nonzero(m_ & (D_ > 0))
            if len(v3) < 100:
                continue
            L3 = cam.point(np.c_[u3, v3], D_[v3, u3]) - c
            L3 = np.c_[L3 @ e1, L3 @ e2, L3 @ n]
            if np.mean(np.hypot(L3[:, 0], L3[:, 1]) < rim_r - .005) < .9 or np.mean(L3[:, 2] < -.005) < .9:
                continue
            k_, _, st_, _ = cv2.connectedComponentsWithStats(m_.astype(np.uint8))
            if st_[1:, cv2.CC_STAT_AREA].max() < .9*m_.sum():
                continue
            h_ = float(grad[cv2.erode(m_.astype(np.uint8), np.ones((5, 5))) > 0].mean())
            if h_ > best_h:
                best, best_h = m_, h_
    if best is None:
        out['measured'] = None; out['why'] = 'no pile-sized textured SAM mask inside the rim'
    else:
        vv, uu = np.nonzero(best & (D_ > 0))
        P = cam.point(np.c_[uu, vv], D_[vv, uu])
        m_dir, m_ratio = _axis_dir(P, up)
        ang = float(np.degrees(np.arccos(min(1., abs(m_dir @ p_dir)))))
        out['measured'] = dict(centre=np.round(np.median(P, 0), 4).tolist(), dir=np.round(m_dir, 4).tolist(),
                               ratio=round(m_ratio, 2), px=int(best.sum()), texture=round(best_h, 1),
                               vs_predicted_deg=round(ang, 1),
                               vs_predicted_mm=round(float(np.linalg.norm(np.median(P, 0) - band.mean(0))*1e3), 1))
        img = bgr.copy(); img[best] = (.5*img[best] + .5*np.array([255, 255, 0])).astype(np.uint8)
        cv2.polylines(img, [ring], True, (255, 255, 255), 1)
        for C_, d_, col in ((np.median(P, 0), m_dir, (0, 255, 255)), (band.mean(0), p_dir, (255, 0, 255))):
            a_, b_ = cam.project(np.array([C_ - .05*d_, C_ + .05*d_]))[0].astype(int)
            cv2.line(img, tuple(a_), tuple(b_), col, 2)
        cv2.imwrite(str(OUT/f'strip_{qs.get("tag", "live")}.jpg'), img)
    out['seconds'] = round(time.time() - t_, 2)
    log(f"[strip] predicted dir {pred['dir']} ratio {pred['ratio']}; measured "
        f"{'none' if out['measured'] is None else (out['measured']['dir'], out['measured']['ratio'], out['measured']['vs_predicted_deg'])}")
    return out


def rs_switch(on):
    """Release (on=0) / re-take (on=1) the RealSense without restarting: scoop_real.py opens it itself."""
    global RS
    if not on and RS is not None:
        RS.close(); RS = None
    elif on and RS is None:
        RS = D.RealSense(frames=3)
    return dict(realsense=RS is not None)


def segment(qs):
    """SAM (already on the GPU) at one point prompt of an image on disk (npz with 'rgb'): the three masks -> npy.
    pts=u,v;u,v;...: many prompts in one encoder pass -> masks (N, 3, H, W), bit-packed along W (np.unpackbits)."""
    z = np.load(qs['npz'])
    bgr = cv2.cvtColor(z['rgb'], cv2.COLOR_RGB2BGR)
    if 'pts' in qs:
        masks, scores = sam_points(bgr, np.array([[float(x) for x in p.split(',')] for p in qs['pts'].split(';')]))
        out = qs['npz'][:-4] + '_sam.npy'
        np.save(out, np.packbits(np.asarray(masks).astype(bool), axis=-1))
        return dict(masks=out, scores=np.round(np.asarray(scores), 3).tolist())
    masks, scores = sam_points(bgr, np.array([[float(qs['u']), float(qs['v'])]]))
    m = np.asarray(masks[0]).astype(bool); out = qs['npz'][:-4] + '_sam.npy'
    np.save(out, m)
    return dict(masks=out, scores=[float(x) for x in np.asarray(scores[0])], areas=[int(x) for x in m.sum((1, 2))])


class H(BaseHTTPRequestHandler):
    def do_GET(self):
        u = urlparse(self.path); qs = {k: v[0] for k, v in parse_qs(u.query).items()}
        try:
            if u.path == '/ping':
                res = dict(ok=True)
            elif u.path == '/wheel':
                res = find_wheel([float(x) for x in qs['near'].split(',')] if 'near' in qs else None)
            elif u.path == '/bowl':
                res = bowl(qs)
            elif u.path == '/rs':
                res = rs_switch(qs.get('on', '1') not in ('0', 'off', 'false'))
            elif u.path == '/strip':
                res = strip(qs)
            elif u.path == '/segment':
                res = segment(qs)
            elif u.path == '/snap':
                res = snap(qs.get('tag', 'snap'), [float(x) for x in qs['q'].split(',')] if 'q' in qs else None)
            else:
                raise ValueError(f'unknown path {u.path}')
            code = 200
        except Exception as e:
            traceback.print_exc(); res, code = dict(error=repr(e)), 500
        body = json.dumps(res).encode()
        self.send_response(code); self.send_header('Content-Type', 'application/json'); self.end_headers(); self.wfile.write(body)

    def log_message(self, *a):
        pass


if __name__ == '__main__':
    warnings.filterwarnings('ignore')
    log(f'serving on 127.0.0.1:{PORT}')
    try:
        HTTPServer(('127.0.0.1', PORT), H).serve_forever()
    finally:
        RS is not None and RS.close(); ZED.close()
