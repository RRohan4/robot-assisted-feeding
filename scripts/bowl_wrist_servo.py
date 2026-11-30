#!/usr/bin/env python3
"""Bowl-arm grip by wrist-camera visual servoing (no base calibration needed: only small RELATIVE moves in the bowl
arm's own frame, steered by what the wrist camera sees).

  --trials N  : repeatability test on whatever is in view (random offsets, servo back, encoder error).
  --limp      : arm joints torque off (hold the arm!) to place the claw on the rim by hand, then --teach.
  --teach DIR : the claw is AT the grasp pose; rise --hover (4 cm) and save that view (+ claw orientation).
  --grip DIR  : servo to the taught hover view, straight down, clamp (--no-clamp: stop open), jaw check.
  --probe   : (moves) jaw close/open once + small up / x / y moves and back, saving a wrist frame after each, so we
              can see which jaw moves in the image and how the red rim shifts per cm of motion.
Frames + a json log go to outputs/bowl_servo/<time>/.
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
for p in (ROOT/'src', ROOT/'experiments', ROOT/'lerobot'/'src'):
    sys.path.insert(0, str(p))

from feeding import bowl_arm as BA  # noqa: E402


class WristCam:
    def __init__(self, dev=BA.WRIST_CAM):
        import cv2
        self.cv2 = cv2
        self.cap = cv2.VideoCapture(dev, cv2.CAP_V4L2)
        if not self.cap.isOpened():
            raise RuntimeError(f'cannot open wrist camera {dev}')
        for _ in range(60):                               # auto-exposure settles over ~30 frames after opening
            self.cap.read()

    def frame(self, flush=6):
        for _ in range(flush):
            self.cap.read()
        ok, f = self.cap.read()
        if not ok:
            raise RuntimeError('wrist camera returned no frame')
        return f

    def close(self):
        self.cap.release()


def red_mask(img):
    """Bowl red (saturated, bright, hue near 0): excludes the darker brown beans and the orange jaw."""
    cv2 = __import__('cv2')
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    h, s, v = hsv[..., 0].astype(int), hsv[..., 1].astype(int), hsv[..., 2].astype(int)
    return ((h <= 6) | (h >= 172)) & (s > 120) & (v > 150)


class Mover:
    """Small relative gripper moves. The P-only servos sag under gravity (a move lands ~70-80 % of the way), so after
    each move an integral term pushes the arm goals until the encoders reach the target joints."""

    def __init__(self, io, speed=.12, ki=.5, i_max_deg=6., i_time=1.5, i_tol_deg=.3):
        self.io, self.speed = io, speed
        self.kin = BA.arm_kinematics(None)
        self.lim = io.jm.limits(self.kin.joint_limits_rad)
        self.ki, self.i_max, self.i_time, self.i_tol = ki, np.deg2rad(i_max_deg), i_time, np.deg2rad(i_tol_deg)
        self.target = io.jm.raw_to_q(io.last)            # where the arm SHOULD be (plans start here, not at the sag)
        self.I = np.zeros(5)
        self.R = self.kin.T_base_gripper(self.target)[:3, :3]   # claw orientation to hold

    def tip(self):
        return BA.tip_position(self.kin, self.io.q())

    def settle(self):
        """Integral loop: goal = target + I, I += ki * (target - measured) * dt, until within i_tol."""
        dt, end = self.io.dt, time.monotonic() + self.i_time
        while time.monotonic() < end:
            e = self.target[:5] - self.io.q()[:5]
            if np.abs(e).max() < self.i_tol:
                break
            self.I = np.clip(self.I + self.ki*e*dt*10, -self.i_max, self.i_max)
            self.io.command(self.io.jm.q_to_raw(np.r_[self.goal(self.target[:5]), self.target[5]]), joints=range(5))
            time.sleep(dt)

    def goal(self, q5):
        """Commanded joints = target + integral, kept inside the motor ranges."""
        lo, hi = self.lim[:5, 0] + 1e-3, self.lim[:5, 1] - 1e-3
        return np.clip(np.asarray(q5) + self.I, lo, hi)

    def move(self, delta, max_rot_deg=15.):
        """Gripper translation by delta (m, bowl-arm frame) in a straight line, jaw kept, claw orientation held at
        self.R (the orientation when the Mover was made, so it can't drift over many moves). Near a joint limit (the
        wrist) the orientation is held only softly and the claw may pitch a few degrees instead of refusing."""
        q = self.target
        p0 = self.kin.T_base_gripper(q)[:3, 3]
        n = max(2, int(np.ceil(np.linalg.norm(delta)/.004)))
        for rot_weight in (1., .1):
            path, qq, pe, ae = [], q[:5], 0., 0.
            for f in np.linspace(0, 1, n + 1)[1:]:
                qq, e, r = BA.ik_pose(self.kin, qq, p0 + f*np.asarray(delta), self.R, self.lim, q[5], rot_weight)
                path.append(qq)
                pe, ae = max(pe, e), max(ae, r)
            if pe <= .001:
                break
        path = np.array(path)
        if pe > .002 or ae > max_rot_deg:
            raise ValueError(f'move {np.round(delta, 3).tolist()} not reachable (err {pe*1e3:.1f} mm, {ae:.1f} deg)')
        self.io.follow(np.array([self.goal(p) for p in path]), self.speed, q[5], tracking_tol=.15)  # keep the sag offset
        self.target = np.r_[path[-1], q[5]]
        self.settle()
        return self.io.q()


class Matcher:
    """Image error between the live wrist frame and a reference frame: SIFT matches (ratio test) -> similarity
    transform live -> ref (RANSAC). Error = [shift of the image centre x, y (px), 100*log(scale)]. The jaw (fixed in
    the image) is masked out so it can't anchor the match. Needs a non-repeating scene (a checkerboard aliases)."""

    def __init__(self, ref):
        import cv2
        self.cv2, self.sift = cv2, cv2.SIFT_create(1500)
        self.mask = np.full(ref.shape[:2], 255, np.uint8)
        self.mask[370:, 220:420] = 0                      # jaw tip
        self.kr, self.dr = self.sift.detectAndCompute(cv2.cvtColor(ref, cv2.COLOR_BGR2GRAY), self.mask)
        self.bf = cv2.BFMatcher()

    def error(self, img):
        cv2 = self.cv2
        k, d = self.sift.detectAndCompute(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), self.mask)
        if d is None or len(k) < 2:
            return None, 0
        m = [x[0] for x in self.bf.knnMatch(d, self.dr, k=2) if len(x) == 2 and x[0].distance < .75*x[1].distance]
        if len(m) < 12:
            return None, len(m)
        p = np.float32([k[x.queryIdx].pt for x in m])
        r = np.float32([self.kr[x.trainIdx].pt for x in m])
        A, inl = cv2.estimateAffinePartial2D(p, r, method=cv2.RANSAC, ransacReprojThreshold=3)
        if A is None or inl.sum() < 10:
            return None, int(0 if inl is None else inl.sum())
        c = A @ [320, 240, 1] - [320, 240]
        s = np.sqrt(abs(np.linalg.det(A[:, :2])))
        return np.r_[c, 100*np.log(s)], int(inl.sum())


def servo(a, io, cam, out, ref, m=None, J=None):
    """Move (translation only, arm frame) until the live frame matches `ref`. Jacobian (image error per m of arm
    motion) given, else from three small probe moves; refined with Broyden updates as it goes.
    Returns (final error, J, converged)."""
    m, M = m or Mover(io), Matcher(ref)
    log = []
    e, n = M.error(cam.frame())
    if e is None:
        raise RuntimeError(f'reference not found in the live image ({n} matches)')
    print(f'[servo] start error {e.round(1)} ({n} inliers)', flush=True)
    probe_J = J is None
    J = np.zeros((3, 3)) if J is None else np.array(J, float)
    for i in range(3 if probe_J else 0):
        d = np.zeros(3)
        d[i] = a.step if i < 2 else a.step_z
        m.move(d)
        e1, _ = M.error(cam.frame())
        m.move(-d)
        e0, _ = M.error(cam.frame())
        if e1 is None or e0 is None:
            raise RuntimeError('lost the reference during the Jacobian probe')
        J[:, i] = (e1 - e0)/d[i]
        e = e0
    print('[servo] image error per cm of arm motion (cols x, y, z):\n', (J/100).round(1), flush=True)
    done = False
    for it in range(a.iters):
        if abs(e[0]) < a.tol_px and abs(e[1]) < a.tol_px and abs(e[2]) < a.tol_scale:
            print(f'[servo] converged after {it} steps: error {e.round(1)}', flush=True)
            done = True
            break
        d = -a.gain*np.linalg.lstsq(J, e, rcond=None)[0]
        nd = np.linalg.norm(d)
        if nd > a.max_step:
            d *= a.max_step/nd
        m.move(d)
        f = cam.frame()
        e_new, n = M.error(f)
        cam.cv2.imwrite(str(out/f'servo_{it:02d}.jpg'), f)
        if e_new is None:
            raise RuntimeError(f'lost the reference ({n} matches)')
        de = e_new - e
        J += np.outer(de - J @ d, d)/(d @ d)            # Broyden: the arm moves less than commanded (sag)
        e = e_new
        log.append(dict(step=d.round(4).tolist(), error=e.round(2).tolist(), inliers=n, tip=m.tip().round(4).tolist()))
        print(f'[servo] {it}: moved {np.round(d*1e3, 1)} mm -> error {e.round(1)} ({n} inliers)', flush=True)
    else:
        done = bool(abs(e[0]) < a.tol_px and abs(e[1]) < a.tol_px and abs(e[2]) < a.tol_scale)
        print(f'[servo] {"converged" if done else "not converged"}: error {e.round(1)}', flush=True)
    with open(out/'servo.json', 'a') as f:
        f.write(json.dumps(log) + '\n')
    return e, J, done


def teach(a, io, cam, m):
    """The claw is AT the grasp pose (jaw open, straddling the rim). Rise a.hover straight up and save that wrist
    view as the reference: a grip = servo back to this view, then straight down a.hover."""
    d = Path(a.teach)
    d.mkdir(parents=True, exist_ok=True)
    grasp_tip = m.tip()
    R_grasp = m.kin.T_base_gripper(m.target)[:3, :3]
    cam.cv2.imwrite(str(d/'grasp.jpg'), cam.frame())
    m.move(np.array([0, 0, a.hover]))
    cam.cv2.imwrite(str(d/'hover.jpg'), cam.frame())
    (d/'teach.json').write_text(json.dumps(dict(hover=a.hover, grasp_tip=grasp_tip.round(4).tolist(),
                                                hover_tip=m.tip().round(4).tolist(), R_grasp=R_grasp.tolist(),
                                                R_hover=m.kin.T_base_gripper(m.target)[:3, :3].tolist(),
                                                time=time.strftime('%c')), indent=1))
    print(f'[teach] saved {d}/hover.jpg ({a.hover*100:.0f} cm above the grasp pose)')


def grip(a, io, cam, out, m):
    """Servo to the taught hover view, go straight down the taught height, clamp, check the jaw."""
    d = Path(a.grip)
    t = json.loads((d/'teach.json').read_text())
    ref = cam.cv2.imread(str(d/'hover.jpg'))
    J0 = np.load(d/'J.npy') if (d/'J.npy').exists() else None
    m.R = np.array(t['R_hover'])                     # the taught claw orientation (the view depends on it)
    m.move(np.zeros(3))
    e, J, ok = servo(a, io, cam, out, ref, m, J0)
    np.save(d/'J.npy', J)
    if not ok:
        raise RuntimeError('did not line up with the taught view: not going down')
    print(f'[grip] lined up (tip {m.tip().round(4).tolist()}); down {t["hover"]*100:.1f} cm', flush=True)
    m.R = np.array(t['R_grasp'])
    m.move(np.array([0, 0, -t['hover']]))
    cam.cv2.imwrite(str(out/'at_grasp.jpg'), cam.frame())
    print(f'[grip] at grasp pose (tip {m.tip().round(4).tolist()}, taught {t["grasp_tip"]})', flush=True)
    if a.no_clamp:
        return
    jaw = io.jaw_to(0, torque_limit=a.clamp_torque, seconds=1.5)
    print(f'[grip] jaw stopped at {jaw:.1f} %', flush=True)
    if jaw < a.min_clamp_pct:
        raise RuntimeError(f'jaw closed to {jaw:.1f} % (< {a.min_clamp_pct}): missed the wall')
    print('[grip] clamped on the wall', flush=True)


def trials(a, io, cam, out, m):
    """Repeatability: save a reference here, then n times: random offset (a.offset m, arm frame), servo back.
    Prints the encoder tip error vs the reference pose for each."""
    ref = cam.frame()
    cam.cv2.imwrite(str(out/'ref.jpg'), ref)
    tip0 = m.tip()
    rng = np.random.default_rng(0)
    J, res = None, []
    for k in range(a.trials):
        v = rng.normal(size=3)
        v[2] = abs(v[2])                                      # offsets never go lower than the reference
        off = a.offset*v/np.linalg.norm(v)
        m.move(off)
        e, J, ok = servo(a, io, cam, out, ref, m, J)
        err = (m.tip() - tip0)*1e3
        res.append(dict(offset_mm=(off*1e3).round(1).tolist(), converged=ok, tip_err_mm=err.round(1).tolist()))
        print(f'[trial {k}] offset {np.round(off*1e3, 1)} mm -> converged {ok}, tip error {err.round(1)} mm '
              f'(|{np.linalg.norm(err):.1f}| mm)', flush=True)
    (out/'trials.json').write_text(json.dumps(res, indent=1))


def probe(a, io, cam, out):
    m = Mover(io)
    log = []

    def shot(name):
        f = cam.frame()
        cam.cv2.imwrite(str(out/f'{name}.jpg'), f)
        mk = red_mask(f)
        ys, xs = np.nonzero(mk)
        rec = dict(name=name, tip=m.tip().round(4).tolist(), jaw_pct=float(io.lerobot()[5]),
                   red_px=int(mk.sum()), red_centroid=[float(xs.mean()), float(ys.mean())] if len(xs) else None)
        log.append(rec)
        print(rec, flush=True)

    shot('start')
    jaw0 = float(io.lerobot()[5])
    io.jaw_to(max(jaw0 - 25, 5), seconds=.8)
    shot('jaw_closed_more')
    io.jaw_to(jaw0, seconds=.8)
    shot('jaw_back')
    for name, d in (('up', [0, 0, a.step_z]), ('x', [a.step, 0, 0]), ('y', [0, a.step, 0]), ('-y', [0, -a.step, 0])):
        m.move(np.array(d))
        shot(name)
        m.move(-np.array(d))
    shot('end')
    (out/'probe.json').write_text(json.dumps(log, indent=1))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--probe', action='store_true')
    ap.add_argument('--yes', action='store_true')
    ap.add_argument('--move', type=float, nargs=3, default=None, help='one relative gripper move dx dy dz (m, arm frame)')
    ap.add_argument('--save-ref', default=None, help='save the current wrist frame as a servo reference (path)')
    ap.add_argument('--servo-to', default=None, help='servo until the wrist frame matches this reference image')
    ap.add_argument('--trials', type=int, default=0, help='repeatability test: n random offsets from here, servo back')
    ap.add_argument('--offset', type=float, default=.02, help='--trials offset size (m)')
    ap.add_argument('--limp', action='store_true', help='torque OFF on the 5 arm joints (HOLD THE ARM) to place it by hand')
    ap.add_argument('--teach', default=None, help='DIR: claw is at the grasp pose; rise --hover and save the view')
    ap.add_argument('--hover', type=float, default=.04)
    ap.add_argument('--grip', default=None, help='DIR from --teach: servo to the hover view, go down, clamp')
    ap.add_argument('--no-clamp', action='store_true', help='--grip: stop at the grasp pose, jaw stays open')
    ap.add_argument('--clamp-torque', type=int, default=600)
    ap.add_argument('--min-clamp-pct', type=float, default=2.5)
    ap.add_argument('--gain', type=float, default=.6)
    ap.add_argument('--max-step', type=float, default=.01)
    ap.add_argument('--iters', type=int, default=25)
    ap.add_argument('--tol-px', type=float, default=2.)
    ap.add_argument('--tol-scale', type=float, default=.3, help='100*log scale; ~0.4 = 1 mm of height at ~10 cm')
    ap.add_argument('--step', type=float, default=.015)
    ap.add_argument('--step-z', type=float, default=.02)
    a = ap.parse_args()
    if not a.yes:
        raise SystemExit('this moves the bowl arm: add --yes')
    out = ROOT/'outputs/bowl_servo'/time.strftime('%Y%m%dT%H%M%S')
    out.mkdir(parents=True, exist_ok=True)
    base = BA.load_base()
    jm = BA.JointMap(offsets_deg=base['offsets_deg'])
    io = BA.BowlArmIO(jm, write=True).open()
    cam = WristCam()
    try:
        if a.limp:
            for i in jm.ids[:5]:
                io._write(BA.TORQUE_ENABLE, i, 0, 1)
            print('[limp] arm joints torque OFF (jaw unchanged): place the claw by hand, then run --teach')
            return
        if not io.torque().all():
            io.hold_here()
        else:
            io.last = io.raw().astype(int)
        if a.probe:
            probe(a, io, cam, out)
        if a.save_ref:
            f = cam.frame()
            p = Path(a.save_ref)
            p.parent.mkdir(parents=True, exist_ok=True)
            cam.cv2.imwrite(str(p), f)
            print(f'[ref] saved {p} (tip {Mover(io).tip().round(4).tolist()})')
        m = Mover(io)
        if a.trials:
            trials(a, io, cam, out, m)
        if a.teach:
            teach(a, io, cam, m)
        if a.grip:
            grip(a, io, cam, out, m)
        if a.move:
            m.move(np.array(a.move))
            cam.cv2.imwrite(str(out/'after_move.jpg'), cam.frame())
            print('[move] tip now', m.tip().round(4).tolist())
        if a.servo_to:
            ref = cam.cv2.imread(a.servo_to)
            if ref is None:
                raise RuntimeError(f'cannot read {a.servo_to}')
            servo(a, io, cam, out, ref, m)
            print('[servo] tip now', Mover(io).tip().round(4).tolist())
        print(f'[done] frames in {out.relative_to(ROOT)}')
    except (KeyboardInterrupt, ValueError, RuntimeError) as e:
        print(f'[abort] {e!r}: stopped and holding', flush=True)
        io.stop()
        raise SystemExit(1)
    finally:
        cam.close()
        io.close()


if __name__ == '__main__':
    main()
