"""Live placement guide (web page): put the bowl where the grab is known to plan.

    python scripts/scratch_wheel/guide_live.py --set-ref     # the bowl is at a GOOD spot now: remember it (both camera frames + the wheel)
    python scripts/scratch_wheel/guide_live.py [--port 8771] # live view

How it shows the spot: a GHOST. The reference frames (taken with the bowl at the good spot) are tinted magenta and
blended over the live frames from the same fixed cameras. Two bowls = not there yet; one crisp bowl = in place. Nothing
is estimated for that, so nothing can be drawn in the wrong place. About one frame a second.

Numbers on top (every few frames): the wheel's distance and turn from the reference wheel, from the perception
server's wheel finder (the wheel is a rigid disc and is located well; the bowl's own outline is not used).
Stop it (tmux kill-session -t guide) before a run: the run uses the same cameras."""
import argparse, json, sys, time, urllib.request
from pathlib import Path
import cv2, numpy as np
ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT/'src'), str(ROOT/'experiments/few_beans')]
from feeding import bowl_arm as BA, two_camera as tc
import live as live_mod

ap = argparse.ArgumentParser()
ap.add_argument('--port', type=int, default=8771)
ap.add_argument('--set-ref', action='store_true')
ap.add_argument('--tol-cm', type=float, default=1.5); ap.add_argument('--tol-deg', type=float, default=10.)
a = ap.parse_args()
OUT = ROOT/'outputs/cfg_probe'; REF_NPZ, REF_JS = OUT/'guide_ref.npz', OUT/'guide_ref.json'
STATE = Path('/tmp/wheel_arm.json')
CAMS = dict(zip(('realsense', 'zed'), tc.load()))
Tsb = np.array(json.loads((BA.CALIBRATION_DIR/'bowl_arm_base.json').read_text())['T_spoonbase_bowlbase'])


def get(path, timeout=60):
    with urllib.request.urlopen('http://127.0.0.1:8765' + path, timeout=timeout) as r:
        return json.loads(r.read())


def snap():
    get('/snap?tag=guide')
    Z = np.load(OUT/'guide.npz')
    return {k: Z[f'{k}_bgr'].copy() for k in CAMS}


def find_wheel(nears=()):
    """The wheel (bowl-arm frame) or None. Rejects things that are not the wheel (too low, poor disc fit); when lost,
    looks again around the given spots."""
    for near in (None, *nears):
        try:
            get('/wheel' + ('' if near is None else '?near=' + ','.join(f'{v:.4f}' for v in near)))
            W = json.loads(STATE.read_text())
        except Exception:
            continue
        if W.get('axle_iou', 0) >= .55 and W.get('wheel_height_mm', 0) >= 70:
            return W
    return None


if a.set_ref:
    W = find_wheel()
    if W is None:
        sys.exit('no wheel found: reference NOT set')
    fr = snap()
    np.savez_compressed(REF_NPZ, **{f'{k}_bgr': v for k, v in fr.items()})
    REF_JS.write_text(json.dumps(dict(wheel=W, time=time.strftime('%F %T')), indent=1))
    print(f"reference set: wheel at {np.round(W['centre_fit'], 3).tolist()} (bowl-arm frame), disc IoU {W['axle_iou']:.2f}, {W['wheel_height_mm']:.0f} mm up")
    sys.exit()

if not REF_NPZ.exists():
    sys.exit('no reference yet: put the bowl at a good spot and run with --set-ref')
RZ = np.load(REF_NPZ); REF = {k: RZ[f'{k}_bgr'] for k in CAMS}
RW = json.loads(REF_JS.read_text())['wheel']
n = np.array(RW['table_normal']); n = n if n[2] > 0 else -n
hor = lambda v: v - (v @ n)*n
c_ref, u_ref = np.array(RW['centre_fit']), hor(np.array(RW['axle'])); u_ref /= np.linalg.norm(u_ref)
# view box per camera: around the reference bowl (wheel, and the bowl one rim radius in from it), fixed
BOX = {}
for k, cam in CAMS.items():
    ctr = c_ref - .083*u_ref
    pts = np.array([ctr + dx*np.array([1., 0, 0]) + dy*np.array([0, 1., 0]) + dz*n for dx in (-.2, .2) for dy in (-.2, .2) for dz in (-.05, .1)])
    uv = cam.project(pts)[0]
    H, Wd = REF[k].shape[:2]
    x0, y0 = np.maximum(uv.min(0).astype(int), 0); x1, y1 = np.minimum(uv.max(0).astype(int), [Wd, H])
    BOX[k] = (x0, y0, x1, y1)
live_mod.PAGE = live_mod.PAGE.replace(b'few-bean sim (live)', b'bowl placement (live)').replace(b'sim not running (waiting)', b'guide not running')
live = live_mod.LiveStream(a.port, quality=85)
k_it, text, ok, W_now, t_w = 0, 'looking for the wheel...', False, None, 0.
while True:
    t0 = time.time()
    try:
        fr = snap()
    except Exception as e:
        live.status(f'camera server not answering ({type(e).__name__})'); time.sleep(2); continue
    if k_it % 4 == 0:                                     # the numbers, every few frames (the wheel finder takes ~3 s)
        W_now = find_wheel([c_ref] + ([np.array(W_now['centre_fit'])] if W_now else []))
        if W_now is None:
            text, ok = 'wheel not found (hand in the way?) - use the ghost: line the bowl up with the magenta one', False
        else:
            c = np.array(W_now['centre_fit']); u = hor(np.array(W_now['axle'])); u /= np.linalg.norm(u)
            d = (Tsb[:3, :3] @ (c_ref - c))[:2]*100
            turn = float(np.degrees(np.arctan2(np.cross(u, u_ref) @ n, u @ u_ref)))
            ok = abs(d[0]) <= a.tol_cm and abs(d[1]) <= a.tol_cm and abs(turn) <= a.tol_deg
            mv = []
            if abs(d[0]) >= .5: mv.append(f'{abs(d[0]):.1f} cm {"AWAY from" if d[0] > 0 else "TOWARD"} the spoon arm')
            if abs(d[1]) >= .5: mv.append(f'{abs(d[1]):.1f} cm to the {"LEFT" if d[1] > 0 else "RIGHT"} (from behind the spoon arm)')
            if abs(turn) >= 3: mv.append(f'turn {abs(turn):.0f} deg {"COUNTERCLOCKWISE" if turn > 0 else "CLOCKWISE"} (from above)')
            text = (f'IN PLACE (wheel within {a.tol_cm:g} cm / {a.tol_deg:g} deg of the reference): press ENTER in the run window' if ok
                    else 'MOVE  ' + ' | '.join(mv))
        t_w = time.time()
    tiles = []
    for k, cam in CAMS.items():
        ghost = REF[k].astype(np.float32); ghost[..., 1] *= .25                 # the reference, tinted magenta
        img = cv2.addWeighted(fr[k].astype(np.float32), .6, ghost, .4, 0).astype(np.uint8)
        P = lambda X: tuple(cam.project(np.atleast_2d(X))[0][0].astype(int))
        cv2.circle(img, P(c_ref), 11, (255, 0, 255), 2)
        if W_now is not None:
            cv2.circle(img, P(np.array(W_now['centre_fit'])), 7, (0, 255, 0), 2)
        x0, y0, x1, y1 = BOX[k]
        crop = img[y0:y1, x0:x1]
        crop = cv2.resize(crop, (int(crop.shape[1]*560/crop.shape[0]), 560))
        cv2.putText(crop, k, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, .9, (255, 255, 255), 2)
        tiles.append(crop)
    body = np.hstack(tiles)
    bar = np.full((70, body.shape[1], 3), (40, 140, 40) if ok else (40, 40, 190), np.uint8)
    cv2.putText(bar, text[:140], (10, 30), cv2.FONT_HERSHEY_SIMPLEX, .65, (255, 255, 255), 2, cv2.LINE_AA)
    cv2.putText(bar, 'MAGENTA GHOST = the bowl at the good spot.  Slide / turn the real bowl until there is ONE crisp bowl.  Small circles: wheel now (green), wheel reference (magenta)',
                (10, 58), cv2.FONT_HERSHEY_SIMPLEX, .45, (255, 255, 255), 1, cv2.LINE_AA)
    live.push(cv2.cvtColor(np.vstack([bar, body]), cv2.COLOR_BGR2RGB))
    k_it += 1
    live.status(f'{text}    (frame {k_it}, {time.time() - t0:.1f} s; numbers {time.time() - t_w:.0f} s old)')
    if k_it % 4 == 1:
        print(time.strftime('%T'), text, flush=True)
