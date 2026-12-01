"""The few-bean sim controller (trace.Tracer, policy night.PSTAR) on the REAL spoon arm, unchanged: the Tracer only
talks to `sim` through FK, measured joints, joint goals, a torque cap and the tick clock, and RealSim provides those
from the hardware. Its estimate `est` is the tilted bowl from the spoon camera's 3-D rim fit, tilt size from the bowl
arm's claw (tilt_state_side.py), exactly what scoop_real.py plans on.

    python experiments/few_beans/real_trace.py --bowl-xy X,Y --bowl-tilt-deg T [--execute --yes] [--cap 0.4]

Order: observe pose (reset, away side) -> RealSense rim fit -> Tracer plans the hover above the entry -> transit (NOT
ReKep: one route to 8 cm above the hover, then straight down; bowl-arm keep-out checked on every point) -> land by
contact under the cap, slide test, trace, ladle, tuck, lift (the scoop: parameterized controller, by design) -> cap
restored -> straight up -> route back to the observe pose.

Differences from the sim, on purpose for the first runs: the wrist-camera sideways aim is OFF (no SAM bean mask on the
wrist feed yet); one tick takes as long as the SLSQP solve + bus I/O (slower than the sim's 20 ms: the motion is the
same, only slower). Guards: capped-joint lag (max_delta_rad 0.1 in command_joints and --max-lag-deg), the bowl-arm
keep-out on every commanded pose, jaw/servo temperature, --max-s for the whole contact phase. --dry-run (default):
plans the hover and the transit and prints them, nothing moves."""
import argparse, json, sys, time
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import yaml
ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT/'src'), str(Path(__file__).resolve().parent)]
import trace as TR
import night as N
import wrist_beans as WB
from feeding.paths import CALIBRATION_DIR
from feeding.rekep.environment import ReKepSO101Env
from feeding.scoop import real, torque
from feeding.scoop import tilt as tiltmod
from feeding.scoop.bowl import Bowl
from feeding.scoop.controller import Planner
from feeding.scoop.scene import ScoopScene, load_config
from feeding.scoop.solver import SpoonIK
from feeding import bowl_arm as BA


class Stop(Exception):
    pass


class WristCam:
    """The spoon arm's wrist camera (looks down the spoon: is the dish under the beans?). A thread keeps the latest
    frame and writes a 5 fps video; MJPG, else it times out next to the ZED and RealSense on the same hub."""
    DEV = '/dev/v4l/by-path/pci-0000:05:00.0-usb-0:1.2:1.0-video-index0'

    def __init__(self, video_path):
        import cv2, threading
        self.cv2, self.frame, self.run, self.vw = cv2, None, True, None
        self.burst, self.clock, self.n_burst = None, None, 0   # burst: a dir -> EVERY frame saved there as wr_<t>.jpg
        self.cap = cv2.VideoCapture(self.DEV, cv2.CAP_V4L2)
        self.cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*'MJPG')); self.cap.set(3, 640); self.cap.set(4, 480)
        self.video_path = str(video_path)
        self.th = threading.Thread(target=self._loop, daemon=True); self.th.start()

    def _loop(self):
        t_w = 0.
        while self.run:
            ok, f = self.cap.read()
            if not ok:
                time.sleep(.05); continue
            self.frame = f
            if self.burst is not None:
                self.cv2.imwrite(str(self.burst/f'wr_{self.clock():08.3f}.jpg'), f); self.n_burst += 1
            if time.monotonic() - t_w >= .2:
                if self.vw is None:
                    self.vw = self.cv2.VideoWriter(self.video_path, self.cv2.VideoWriter_fourcc(*'mp4v'), 5, (f.shape[1], f.shape[0]))
                self.vw.write(f); t_w = time.monotonic()

    def save(self, path):
        if self.frame is not None:
            self.cv2.imwrite(str(path), self.frame)

    def close(self):
        self.run = False; self.th.join(1.)
        self.cap.release()
        if self.vw is not None:
            self.vw.release()


class RSBurst:
    """Rohan Nov 29: the contact (landing, drag, wall, wrist-up, lift) is where a scoop works or fails: keep ONE
    RealSense colour stream open and save every frame (rs_<t>.jpg, t = trace clock) to burst/, instead of a 3 s
    get_cam_obs per keyframe (each opens the camera and waits out auto-exposure, holding the arm still meanwhile).
    index.json: per frame t, file and the last logged joints (cmd, meas), for offline overlays."""

    def __init__(self, cfg, d, clock, log, fps=30):
        import pyrealsense2 as rs, threading
        self.d, self.clock, self.log, self.latest, self.idx, self.run = d, clock, log, None, [], True
        d.mkdir(exist_ok=True)
        self.pipe = rs.pipeline(); c_ = rs.config()
        c_.enable_stream(rs.stream.color, cfg['width'], cfg['height'], rs.format.bgr8, fps)
        self.pipe.start(c_)
        self.th = threading.Thread(target=self._loop, daemon=True); self.th.start()

    def _loop(self):
        import cv2
        k = 0
        while self.run:
            try:
                fr = self.pipe.wait_for_frames(1000)
            except RuntimeError:
                continue
            k += 1
            if k <= 20:                                        # auto-exposure settles
                continue
            img = np.asanyarray(fr.get_color_frame().get_data()).copy(); self.latest = img
            t = self.clock(); f = f'rs_{t:08.3f}.jpg'
            cv2.imwrite(str(self.d/f), img)
            e = self.log[-1] if self.log else {}
            self.idx.append(dict(t=round(t, 3), file=f, cmd=e.get('cmd'), meas=e.get('meas')))

    def close(self):
        self.run = False; self.th.join(2.)
        try:
            self.pipe.stop()
        except Exception:
            pass
        (self.d/'index.json').write_text(json.dumps(self.idx))
        return len(self.idx)


class RealSim:
    """The parts of FewBeanSim the Tracer uses, on the hardware."""

    def __init__(self, env, ik, spoon, jaw, cap, guard, limits, execute, transit, log):
        self.env, self.ik, self.jaw, self.capdev, self.guard, self.execute, self.transit, self.log = \
            env, ik, jaw, cap, guard, execute, transit, log
        self.sc = SimpleNamespace(spoon=spoon, act=np.arange(5), bean_positions=lambda: np.zeros((0, 3)),
                                  set_arm=self.set_arm)
        self.m = SimpleNamespace(actuator_ctrlrange=np.asarray(limits[:5], float), actuator_forcerange=np.ones(5))
        self.renderer, self.t_last, self.t0, self.n, self.lead = None, None, None, 0, np.radians(4.)

    # the Tracer places the arm at the hover with set_arm (the sim teleports); here: the transit, or a dry-run stop
    def set_arm(self, q):
        self.transit(np.asarray(q, float))
        self.t0 = time.monotonic()

    def arm_q(self):
        return np.asarray(self.env.robot.joint_positions(), float)[:5]

    def step_for(self, dt, q_target=None, on_frame=None):
        q = np.asarray(q_target, float)[:5]
        self.guard(q)
        if self.execute:                              # never more than `lead` ahead of where the arm is (driver bound 5.7 deg)
            qm = np.asarray(self.env.robot.joint_positions(), float)[:5]
            q = np.clip(q, qm - self.lead, qm + self.lead)
        meas = self.env.robot.command_joints(np.r_[q, self.jaw], max_delta_rad=.1)
        self.log.append(dict(t=round(time.monotonic() - self.t0, 3), cmd=np.round(q, 4).tolist(),
                             meas=np.round(np.asarray(meas, float)[:5], 4).tolist(), cap=self.capdev.fraction))
        now = time.monotonic()
        if self.t_last is not None and now - self.t_last < dt:
            self.env.robot.wait(dt - (now - self.t_last))
        self.t_last = time.monotonic()

    def forces(self):
        return {}

    def spoon_pose(self):                           # from the measured joints (forward kinematics); no beans here, so scores read 0
        tip, R = self.ik.fk(self.arm_q())
        return tip - R @ self.sc.spoon.tip, R


class RealTracer(TR.Tracer):
    def cap(self, frac):                            # the sim scales actuator force ranges; here the RAM torque limit
        self.sim.capdev.set(float(frac) if frac < 1 else 1.)

    def blade_gap(self):                            # truth: the sim's bowl; unknown on the robot
        return float('nan')

    def wrist_lateral(self):
        return None, 0

    wcam, kdir, aim_log, _pile = None, None, None, None

    def look(self, tag):
        """The wrist frame now -> dict(pile mask, c pile centroid px, d dish centroid px, dm dish mask) by SAM, or None."""
        import cv2
        if self.wcam is None or self.wcam.frame is None:
            return None
        npz = str(self.kdir/f'aim_{tag}.npz')
        np.savez(npz, rgb=cv2.cvtColor(self.wcam.frame, cv2.COLOR_BGR2RGB))
        pile, c, d, dm = WB.bean_mask(npz, prev=self._pile)
        if c is not None:
            self._pile = pile
        return None if c is None or d is None else dict(pile=pile, c=c, d=d, dm=dm, g=np.load(npz)['rgb'].mean(2).astype(np.float32))

    GAP_PX = 10                                                      # the lip lands this far short of the strip's near end

    @classmethod
    def land_px(cls, L, c, g=None):
        """Where the dish centroid should be (px) so the leading edge sits GAP_PX short of the strip's near end c, on the
        strip's line along g (the drag direction in the image; default the spoon axis): land there, drag along g."""
        g = WB.SPOON_AXIS if g is None else g; g = g/np.linalg.norm(g)
        dv, du = np.nonzero(L['dm']); front = float(np.max((np.c_[du, dv] - L['d']) @ g))
        return np.asarray(c, float) - (front + cls.GAP_PX)*g

    def draw(self, L, tag, c=None, note='', name=None, land=None, g=None):
        """keyframes/aim_<tag>.jpg: the wrist frame with what the aim saw and decided. Yellow = bean pile (SAM),
        blue = dish mask + centroid, green = target (near end of the bean-richest strip), red arrow = the pixel error
        the next move removes (target -> dish), note = the move in mm."""
        try:
            import cv2
            img = cv2.cvtColor(np.load(str(self.kdir/f'aim_{tag}.npz'))['rgb'], cv2.COLOR_RGB2BGR)
            for m_, col in ((L['pile'], (0, 255, 255)), (L['dm'], (255, 128, 0))):
                cs, _ = cv2.findContours(m_.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                cv2.drawContours(img, cs, -1, col, 2)
            d_ = tuple(int(x) for x in L['d']); cv2.circle(img, d_, 6, (255, 128, 0), -1)
            if c is not None:
                g = WB.SPOON_AXIS if g is None else g; g = g/np.linalg.norm(g); h = np.array([-g[1], g[0]])
                a0 = WB.SPOON_AXIS/np.linalg.norm(WB.SPOON_AXIS)      # grey: the spoon's own axis, for comparison
                cv2.line(img, d_, tuple(int(x) for x in L['d'] + 200*a0), (150, 150, 150), 1)
                dv, du = np.nonzero(L['dm']); P = np.c_[du, dv] - L['d']; half = .5*np.ptp(P @ h)
                ln = land if land is not None else np.asarray(c, float)
                for sg in (-1, 1):                                   # the sweep: the dish-wide band it drags along (white)
                    a_ = ln + sg*half*h
                    cv2.line(img, tuple(int(x) for x in a_), tuple(int(x) for x in a_ + 400*g), (255, 255, 255), 1)
                cv2.arrowedLine(img, tuple(int(x) for x in ln), tuple(int(x) for x in ln + 160*g), (255, 255, 255), 2, tipLength=.12)
                c_ = tuple(int(x) for x in c); cv2.circle(img, c_, 6, (0, 255, 0), -1)   # green: the strip's near end
                if land is not None:                                 # magenta: the dish outline where it should land
                    sh = np.round(land - L['d']).astype(int)
                    cs, _ = cv2.findContours(L['dm'].astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                    cv2.drawContours(img, [x + sh for x in cs], -1, (255, 0, 255), 2)
                    cv2.circle(img, tuple(int(x) for x in land), 6, (255, 0, 255), -1)
                    cv2.putText(img, 'land', tuple(int(x) for x in land + [10, 0]), cv2.FONT_HERSHEY_SIMPLEX, .5, (255, 0, 255), 2)
                    cv2.putText(img, 'sweep', tuple(int(x) for x in ln + 170*g + [8, 0]), cv2.FONT_HERSHEY_SIMPLEX, .5, (255, 255, 255), 2)
                tgt = land if land is not None else np.asarray(c, float)
                cv2.arrowedLine(img, d_, tuple(int(x) for x in tgt), (0, 0, 255), 2, tipLength=.15)   # red: the move (dish now -> target)
                note = f'err {np.linalg.norm(L["d"] - tgt):.0f} px  ' + note
            cv2.putText(img, f'aim {tag}: {note}', (8, 22), cv2.FONT_HERSHEY_SIMPLEX, .55, (255, 255, 255), 2)
            cv2.imwrite(str(self.kdir/f'aim_{name or tag}.jpg'), img)
        except Exception as e:
            print(f'[key] aim drawing {tag} failed: {e!r}', flush=True)

    @staticmethod
    def line_dir(L, J, cap_deg, min_ratio=1.8):
        """The bean line's direction from the pile mask (principal axis), as beta (deg) off the spoon's drag axis toward
        +across (the Jacobian's first column), capped at cap_deg, and its image direction g (unit px). A round pile
        (axis ratio < min_ratio) gives beta 0: straight along the spoon. Scene direction w shows in the image as -J w."""
        a0 = WB.SPOON_AXIS/np.linalg.norm(WB.SPOON_AXIS)
        v, u = np.nonzero(L['pile']); P = np.c_[u, v].astype(float); P -= P.mean(0)
        ev, V = np.linalg.eigh(P.T @ P/len(P)); ratio = float(np.sqrt(ev[1]/max(ev[0], 1e-9)))
        d = V[:, 1]*(1. if V[:, 1] @ a0 >= 0 else -1.)
        m = -np.linalg.solve(J, d); beta = float(np.degrees(np.arctan2(m[0], m[1])))
        raw = beta
        beta = 0. if ratio < min_ratio else float(np.clip(beta, -cap_deg, cap_deg))
        g = -J @ np.array([np.sin(np.radians(beta)), np.cos(np.radians(beta))])
        return beta, raw, ratio, g/np.linalg.norm(g)

    @staticmethod
    def shift(A, B, r=30):
        """How far the beans moved from frame A to B (px): a bean patch from A (the pile point deepest inside the mask,
        away from the image edge and the dish) found in B by template matching. Not the centroid: the pile is cut off at
        the image edge, so the centroid moves with what comes into view (Nov 29: probe gave the wrong sign)."""
        import cv2
        m = A['pile'].copy(); m[:r + 2] = m[-r - 2:] = False; m[:, :r + 2] = m[:, -r - 2:] = False
        m &= ~(cv2.dilate(A['dm'].astype(np.uint8), np.ones((9, 9), np.uint8)) > 0)
        if m.sum() < 50:
            return None
        D = cv2.distanceTransform(m.astype(np.uint8), cv2.DIST_L2, 5); v, u = np.unravel_index(np.argmax(D), D.shape)
        R = cv2.matchTemplate(B['g'], A['g'][v - r:v + r + 1, u - r:u + r + 1], cv2.TM_CCOEFF_NORMED)
        _, sc, _, (u2, v2) = cv2.minMaxLoc(R)
        return np.array([u2 + r - u, v2 + r - v], float) if sc > .6 else None

    @staticmethod
    def chord(L, g, t_prev=None, hyst=1.2):
        """The near end (px) of the dish-wide strip through the pile along g with the most beans, and the strip's
        offset t0 across g (px from the dish): g = the spoon's axis in the image (the drag direction). Rohan Nov 29:
        drag through the most beans along the spoon, not at the centroid. t_prev: the strip picked last frame (carried
        by the bean shift): kept unless another holds hyst x its beans (the argmax flipped between near-equal strips,
        192814). Near end: start of the first dense run of the strip (gaps <= 12 px, >= 25 px long): one stray bean
        does not set it. Offline on the saved aim frames: target jump 12.7 -> 5.9 px median."""
        g = g/np.linalg.norm(g); h = np.array([-g[1], g[0]])
        v, u = np.nonzero(L['pile']); P = np.c_[u, v] - L['d']; s_, t_ = P @ g, P @ h
        dv, du = np.nonzero(L['dm']); half = .5*np.ptp((np.c_[du, dv] - L['d']) @ h)
        ts = np.arange(t_.min(), t_.max() + 1, 4.)
        cnt = np.array([np.sum(np.abs(t_ - x) < half) for x in ts])
        t0 = ts[int(np.argmax(cnt))]
        if t_prev is not None and cnt.max() < hyst*np.sum(np.abs(t_ - t_prev) < half):
            t0 = t_prev
        s = np.sort(s_[np.abs(t_ - t0) < half]); br = np.nonzero(np.diff(s) > 12.)[0]
        near = s[0]
        for a, b in zip(np.r_[0, br + 1], np.r_[br, len(s) - 1]):
            if s[b] - s[a] >= 25 and b - a > 30:
                near = s[a]; break
        return L['d'] + near*g + t0*h, float(t0)

    def aim(self, p, a_t, q_cmd, u3):
        """At the hover, from the wrist camera (Rohan Nov 29: the RealSense barely sees the pile; the wrist does):
        1. two 1 cm probe moves measure the image Jacobian (pixels only: the hand-eye calibration does not fit the printed spoon);
        2. servo the near end of the longest line through the pile along the spoon's axis (image) onto the dish pixel;
        3. step back toward the arm, 1 cm at a time, until the pile no longer touches the dish in the image: land on
           bare floor, drag across it into the pile. Not ReKep: a visual servo."""
        import cv2
        o, dt, n = self.o, self.o['dt'], self.n_s
        w2 = u3 - (u3 @ n)*n; w2 /= np.linalg.norm(w2)              # along the drag line, in the bowl plane
        w1 = np.cross(n, w2)                                          # across it
        p0, st = p.copy(), {}
        self.aim_log = log = dict(steps=[])

        def go(p_new, secs=.8):
            nonlocal p, q_cmd
            a_ = p.copy()
            for k in range(int(secs/dt)):
                q_cmd, _ = self.solve(a_ + (p_new - a_)*min(1., (k + 1)/(.6*secs/dt)), a_t, q_cmd)
                st['q'], st['tm'], st['tc'] = self.tick(q_cmd)
            p = p_new

        def ok(p_new):
            d_rim = self.est.rim_radius - np.linalg.norm(p_new[:2] - self.est.center[:2])
            q_, _ = self.solve(p_new, a_t, q_cmd)
            return d_rim >= o['land_rim'] and (o.get('_land_ok') is None or o['_land_ok'](q_))

        def done(msg):
            log['across_mm'], log['along_mm'] = round(float((p - p0) @ w1)*1e3), round(float((p - p0) @ w2)*1e3)
            self.say(f'aim: {msg}; moved {log["across_mm"]} mm across the drag line, {log["along_mm"]} mm along it')
            return p, q_cmd, st['q'], st['tm'], st['tc']
        go(p, .3)
        L = self.look('0'); L_tag = '0'
        if L is None:
            log['why'] = 'no pile'; return done('no bean pile in the wrist image')
        J = []
        for i, (w, sg) in enumerate(((w1, 1.), (w2, -1.))):          # probes: 1 cm across, then 1 cm BACK toward the arm (away from the pile)
            if not ok(p + sg*.01*w):
                break
            go(p + sg*.01*w)
            L1 = self.look(f'probe{i}')
            if L1 is None:
                break
            sh = self.shift(L, L1)
            self.draw(L1, f'probe{i}', note=f'probe {"1 cm across" if i == 0 else "1 cm back"}: beans shifted {"none found" if sh is None else np.round(sh).tolist()} px')
            if sh is None:
                break
            J.append(sg*sh/.01); L = L1; L_tag = f'probe{i}'
        if len(J) < 2 or np.linalg.cond(np.column_stack(J)) > 10 or min(map(np.linalg.norm, J)) < 300:
            # Rohan Nov 30: don't give up on the aim (runs 220657 / 221806 then landed ~4 cm off a pile the wrist saw).
            # Servo with the median of the 17 Jacobians the probes measured Nov 29 175705 .. Nov 30 221334 (same camera
            # mount; each step re-looks, so a rough J still converges)
            self.say(f'aim: probe moves gave no usable image Jacobian ({np.round(J).tolist()} px/m): servoing with the median measured one')
            log['J_fallback'] = True
            if L is None:
                log['why'] = 'no pile'; return done('no bean pile in the wrist image after the probes')
            J = [np.array([2600., 0.]), np.array([200., 2800.])]
        J = np.column_stack(J); log['J_px_per_m'] = np.round(J).tolist()
        gi = WB.SPOON_AXIS/np.linalg.norm(WB.SPOON_AXIS); bnote = ''
        if o.get('line_cap', 0.) > 0:                                # drag along the bean line (Rohan Nov 29), capped
            beta, raw, ratio, gi = self.line_dir(L, J, o['line_cap'])
            zh = np.array([0., 0., 1.]); sg_ = 1. if w1 @ np.cross(zh, u3) >= 0 else -1.   # +across -> trace's wv side
            log.update(beta_deg=round(sg_*beta, 1), line_raw_deg=round(sg_*raw, 1), line_ratio=round(ratio, 2))
            bnote = f'; line {raw:+.0f} deg (ratio {ratio:.1f}) -> drag {beta:+.0f} deg'
            self.say(f'aim: bean line {raw:+.1f} deg off the spoon axis, elongation {ratio:.1f}: drag at {beta:+.1f} deg (cap {o["line_cap"]:.0f})')
        t_s = None                                                   # the strip, kept between frames
        for it in range(4):                                          # 2. near end of the bean-richest strip onto the dish
            c, t_s = self.chord(L, gi, t_s)
            land = self.land_px(L, c, gi); e_px = L['d'] - land               # Rohan Nov 29: straight to just short of the strip (no on-then-back)
            log['steps'].append(dict(frame=L_tag, target_px=np.round(c).tolist(), land_px=np.round(land).tolist(), dish_px=np.round(L['d']).tolist(), err_px=round(float(np.linalg.norm(e_px)), 1)))
            if np.linalg.norm(e_px) < 15:
                self.draw(L, L_tag, c, 'within 15 px: done' + bnote, land=land, g=gi); break
            want = np.linalg.solve(J, e_px)                          # (across, along) m the image Jacobian asks for
            off = p + want @ np.array([w1, w2]) - p0                 # each axis capped on its own
            tgt = p0 + np.clip(off @ w1, -o['aim_max'], o['aim_max'])*w1 + np.clip(off @ w2, -o['aim_max'], o['aim_max'])*w2
            while not ok(tgt) and np.linalg.norm(tgt - p) > .003:
                tgt = p + .5*(tgt - p)
            mv = np.array([(tgt - p) @ w1, (tgt - p) @ w2])*1e3
            log['steps'][-1].update(want_mm=np.round(want*1e3, 1).tolist(), move_mm=np.round(mv, 1).tolist(), feasible=bool(ok(tgt)))
            self.draw(L, L_tag, c, land=land, g=gi, note=f'wants {want[0]*1e3:+.0f} across {want[1]*1e3:+.0f} along mm; moves {mv[0]:+.0f} / {mv[1]:+.0f}' + ('' if ok(tgt) else ' BLOCKED') + bnote)
            if not ok(tgt):
                break
            go(tgt, max(.8, np.linalg.norm(tgt - p)/.02))
            L1 = self.look(f'step{it}')
            if L1 is None:
                break
            sh = self.shift(L, L1)                                   # carry the strip into the new frame (relative to the dish)
            g_ = gi; h_ = np.array([-g_[1], g_[0]])
            t_s = None if sh is None else t_s + float((sh + L['d'] - L1['d']) @ h_)
            L = L1; L_tag = f'step{it}'
        b_ = np.radians(float(log.get('beta_deg', 0.)))*(1. if w1 @ np.cross([0., 0., 1.], u3) >= 0 else -1.)
        wd = np.cos(b_)*w2 + np.sin(b_)*w1                           # the drag direction (along the bean line)
        log['back_mm'] = 0                                           # 3. back off until the dish is clear of the pile
        for k in range(7):
            touch = int((cv2.dilate(L['pile'].astype(np.uint8), np.ones((15, 15), np.uint8)) > 0)[L['dm']].sum())
            log.setdefault('back', []).append(dict(frame=L_tag, touch_px=touch))
            self.draw(L, L_tag, note=f'back-off check: pile touches dish {touch} px' + (' -> 1 cm back' if touch else ' -> clear'), name=f'{L_tag}_backcheck')
            if not touch:
                break
            if not ok(p - .01*wd):
                return done(f'dish still over the pile ({touch} px) but no room to back off')
            go(p - .01*wd); log['back_mm'] += 10
            L1 = self.look(f'back{k}')
            if L1 is None:
                break
            L = L1; L_tag = f'back{k}'
        return done(f'dish clear of the pile after {log["back_mm"]} mm back')


def _px(obs):
    K, T = np.asarray(obs['intrinsics'], float), np.asarray(obs['T_base_camera'], float)
    Tcb = np.linalg.inv(T)

    def px(p):
        q = Tcb[:3, :3] @ np.asarray(p, float) + Tcb[:3, 3]
        return int(K[0, 0]*q[0]/q[2] + K[0, 2]), int(K[1, 1]*q[1]/q[2] + K[1, 2])
    return px, K, T


def tag_mask(rgb):
    """Pixels of any AprilTag (36h11) in the image, grown by half a tag side (the clear tape around it). Rohan stuck a
    tag in the bowl (Nov 30): to SAM's texture score it looks more like beans than the beans do."""
    import cv2
    A = cv2.aruco
    g = cv2.cvtColor(np.asarray(rgb), cv2.COLOR_RGB2GRAY)
    det = A.ArucoDetector(A.getPredefinedDictionary(A.DICT_APRILTAG_36h11), A.DetectorParameters())
    M = np.zeros(g.shape, np.uint8); found = []
    for s in (1, 2):
        c, ids, _ = det.detectMarkers(cv2.resize(g, None, fx=s, fy=s, interpolation=cv2.INTER_CUBIC) if s > 1 else g)
        for cc, i in zip(c, [] if ids is None else ids.ravel()):
            q = cc[0]/s; side = float(np.mean(np.linalg.norm(q - np.roll(q, 1, 0), axis=1)))
            ctr = q.mean(0); qq = ctr + (q - ctr)*2.                 # grown by half a side all round
            cv2.fillPoly(M, [np.round(qq).astype(np.int32)], 1); found.append(int(i))
    return M.astype(bool), sorted(set(found))


def pile(obs, out, tb):
    """The beans from SAM (perception server /segment on this observation, prompted on a grid over the bowl), as 3-D
    points in the spoon-arm frame. (points, centre, mask) or (None, None, None)."""
    import urllib.request
    px, K, T = _px(obs)
    try:
        # the beans = the most textured pile-sized SAM mask in the bowl (mean image gradient: beans ~58-75, bare bowl
        # patches 11-24 on Nov 29; colour and height vs the bowl model did not separate them)
        import cv2
        D = np.asarray(obs['depth'], float)
        H_, W_ = D.shape
        th_ = np.linspace(0, 2*np.pi, 72, endpoint=False)
        ring_ = np.array([px(tb.center + tb.rim_radius*(np.cos(t)*tb.R[:, 0] + np.sin(t)*tb.R[:, 1])) for t in th_], np.int32)
        E = np.zeros((H_, W_), np.uint8); cv2.fillPoly(E, [ring_], 1); E = E.astype(bool)
        g_ = cv2.cvtColor(np.asarray(obs['rgb']), cv2.COLOR_RGB2GRAY).astype(float)
        grad = np.hypot(cv2.Sobel(g_, cv2.CV_64F, 1, 0), cv2.Sobel(g_, cv2.CV_64F, 0, 1))
        # prompts on a 12 px grid over the rim's image; keep masks that are 90 % inside the rim AND below the rim plane in
        # 3-D (bowl frame). Nov 29: the beans 0.93-1.0 on both; the wheel behind the bowl 0.4-0.66 below; floor ~0 inside
        best, best_h = None, 40.     # below 40 = bare bowl (11-24), not beans (58-75)
        TAG, tag_ids = tag_mask(obs['rgb'])
        if tag_ids:
            print(f'[pile] AprilTag(s) {tag_ids} in view: masks on them are not beans', flush=True)
        gv, gu = np.mgrid[0:H_:12, 0:W_:12]; sel = E[gv, gu]
        # all grid prompts in ONE request: SAM encodes the image once, then decodes each point (same 3 masks per point
        # as one request per point, which re-encoded the same image every time: 44 x 1.1 s, Nov 30)
        t_ = time.time()
        q_ = ';'.join(f'{pu},{pv}' for pu, pv in zip(gu[sel], gv[sel]))
        with urllib.request.urlopen(f'http://127.0.0.1:8765/segment?npz={out/"obs.npz"}&pts={q_}', timeout=60) as r:
            MS = np.unpackbits(np.load(json.loads(r.read())['masks']), axis=-1, count=W_).astype(bool)   # (N, 3, H, W)
        print(f'[pile] SAM: {len(MS)} prompts in one pass, {time.time() - t_:.1f} s', flush=True)
        for ms_ in MS:
            for m_ in ms_:
                if not 150 < m_.sum() < 6000 or (m_ & TAG).sum() > .2*m_.sum():
                    continue
                v3, u3 = np.nonzero(m_ & (D > 0)); d3 = D[v3, u3]
                if len(d3) < 100:
                    continue
                L3 = (np.c_[(u3 - K[0, 2])/K[0, 0]*d3, (v3 - K[1, 2])/K[1, 1]*d3, d3] @ T[:3, :3].T + T[:3, 3] - tb.center) @ tb.R
                if np.mean(np.linalg.norm(L3[:, :2], axis=1) < tb.rim_radius - .005) < .9 or np.mean(L3[:, 2] < -.005) < .9:
                    continue
                n_, _, st_, _ = cv2.connectedComponentsWithStats(m_.astype(np.uint8))
                if st_[1:, cv2.CC_STAT_AREA].max() < .9*m_.sum():      # one blob (a pile), not speckle all over the bowl
                    continue
                h_ = float(grad[cv2.erode(m_.astype(np.uint8), np.ones((5, 5))) > 0].mean())   # inside, off the mask's own edge
                if h_ > best_h:
                    best, best_h = m_, h_
        if best is None:
            print('[pile] no pile-sized SAM mask inside the rim', flush=True); return None, None, None
        m, ok = best[None], [0]
        print(f'[pile] SAM pile mask {int(best.sum())} px, texture {best_h:.0f} (image gradient)', flush=True)
        vv, uu = np.nonzero(m[ok[0]] & (D > 0)); d = D[vv, uu]
        P = np.c_[(uu - K[0, 2])/K[0, 0]*d, (vv - K[1, 2])/K[1, 1]*d, d] @ T[:3, :3].T + T[:3, 3]
        c = np.median(P, 0)
        print(f'[pile] {len(P)} bean points; centre ({c[0]:.3f}, {c[1]:+.3f})', flush=True)
        return P, c, m[ok[0]]
    except Exception as e:
        print(f'[pile] no SAM mask ({e!r})', flush=True); return None, None, None


WRIST_PROBES = ((230, 230), (440, 230))   # wrist-image pixels just left / right of the dish (dish centre ~(335, 195), r ~65 px)


def colour_refs(obs, tb, mask):
    """Mean Lab colour of the bowl interior (inside the rim, not beans) and of the table (3-8 cm outside the rim, near
    table height), from this run's RealSense frame: the references for the wrist miss check."""
    import cv2
    _, K, T = _px(obs)
    D = np.asarray(obs['depth'], float); vv, uu = np.nonzero(D > 0); d = D[vv, uu]
    Q = np.c_[(uu - K[0, 2])/K[0, 0]*d, (vv - K[1, 2])/K[1, 1]*d, d] @ T[:3, :3].T + T[:3, 3]
    r = np.linalg.norm(Q[:, :2] - tb.center[:2], axis=1)
    lab = cv2.cvtColor(np.asarray(obs['rgb']), cv2.COLOR_RGB2LAB)[vv, uu].astype(float)
    bowl = r < tb.rim_radius - .015
    if mask is not None:
        bowl &= ~mask[vv, uu]
    bowl &= ~tag_mask(obs['rgb'])[0][vv, uu]
    table = (r > tb.rim_radius + .03) & (r < tb.rim_radius + .08) & (np.abs(Q[:, 2] - tb.tz) < .015)
    if bowl.sum() < 100 or table.sum() < 100:
        print(f'[key] no colour references (bowl {int(bowl.sum())}, table {int(table.sum())} px)', flush=True); return None
    ref = dict(bowl=lab[bowl].mean(0), table=lab[table].mean(0))
    print(f'[key] colour refs (Lab): bowl {np.round(ref["bowl"]).tolist()}, table {np.round(ref["table"]).tolist()}', flush=True)
    return ref


def draw_entry(obs, out, mask, tb, pile_c, tip, beans):
    """entry.jpg: the beans (SAM, red overlay), the pile centre, where the lip lands (green) and the drag line."""
    import cv2
    px, _, _ = _px(obs)
    img = cv2.cvtColor(np.asarray(obs['rgb']), cv2.COLOR_RGB2BGR).copy()
    if mask is not None:
        img[mask] = (.5*img[mask] + .5*np.array([255, 255, 0])).astype(np.uint8)
    S = lambda xy: np.r_[xy, float(np.nan_to_num(tb.inner_z(np.atleast_2d(xy))[0], nan=tb.center[2]))]   # on the bowl surface (model)
    u = (pile_c[:2] if pile_c is not None else tb.low_point()) - tip[:2]; L = np.linalg.norm(u); u = u/max(L, 1e-6)
    line = [px(S(tip[:2] + f*u)) for f in np.linspace(0, L + .03, 20)]
    cv2.polylines(img, [np.array(line)], False, (0, 255, 255), 1); cv2.arrowedLine(img, line[-2], line[-1], (0, 255, 255), 1, tipLength=1.)
    cv2.circle(img, px(S(tip[:2])), 5, (0, 255, 0), 2)
    if pile_c is not None:
        cv2.drawMarker(img, px(pile_c), (255, 0, 255), cv2.MARKER_CROSS, 10, 1)
    th = np.linspace(0, 2*np.pi, 60)
    ring = [px(tb.center + tb.rim_radius*(np.cos(t)*tb.R[:, 0] + np.sin(t)*tb.R[:, 1])) for t in th]
    cv2.polylines(img, [np.array(ring)], True, (255, 255, 255), 1)
    a, b = px(S(tip[:2])); h, w = img.shape[:2]
    crop = img[max(b - 120, 0):b + 120, max(a - 160, 0):a + 160]
    cv2.imwrite(str(out/'entry.jpg'), cv2.resize(crop, None, fx=2.5, fy=2.5, interpolation=cv2.INTER_CUBIC))
    print(f'[entry] picture {out/"entry.jpg"}: green = lip lands, cyan = beans (SAM), arrow = drag', flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--execute', action='store_true'); ap.add_argument('--dry-run', action='store_true')
    ap.add_argument('--yes', action='store_true')
    ap.add_argument('--bowl-xy', default=None, help='required (here or in the --go file)')
    ap.add_argument('--go', default=None, help='warm start (Rohan Nov 30: cut the 16 s start-up): connect, clamp the spoon, '
                    'then wait for this file; its contents are more arguments (e.g. --bowl-xy), then run')
    ap.add_argument('--go-timeout', type=float, default=900.)
    ap.add_argument('--strip-min-ratio', type=float, default=1.5, help='bean mask elongation (PCA axis ratio) to drag along it (Nov 30)')
    ap.add_argument('--transit-speed', type=float, default=1.0, help='rad/s, fastest joint, observe pose <-> hover (was 0.7; the lag-slowed clock keeps it safe)')
    ap.add_argument('--down-speed', type=float, default=.4, help='rad/s: the last straight-down bit to the hover and the straight-up exit (was 0.15)')
    ap.add_argument('--bowl-tilt-deg', type=float, default=None, help='override the measured tilt (default: spoon camera rim fit)')
    ap.add_argument('--cap', type=float, default=.4, help='torque cap on lift / elbow / wrist flex in contact (sim policy: 0.6; sim cap40 variant tested)')
    ap.add_argument('--no-pile', action='store_true', help='no SAM bean mask: aim at the bowl model\'s pool, entry as in the sim policy')
    ap.add_argument('--opts', default='{}', help='JSON overrides of the controller options (on top of night.BASE + PSTAR)')
    ap.add_argument('--max-lag-deg', type=float, default=5.5)
    ap.add_argument('--max-temp', type=int, default=55)
    ap.add_argument('--max-s', type=float, default=150., help='abort the contact phase after this long')
    ap.add_argument('--keepout', type=float, default=None, help='bowl-arm keep-out (m), default config bowl_arm_keepout')
    ap.add_argument('--cam-bowl', default=None, help='two-camera bowl pose JSON (perception server /bowl, bowl-arm frame): THE bowl model; the spoon-side rim fit is only compared')
    ap.add_argument('--rim-max-shift', type=float, default=.09, help='accept a spoon-camera rim fit this far from --bowl-xy (m)')
    a = ap.parse_args()
    execute = a.execute and not a.dry_run
    env = ReKepSO101Env(yaml.safe_load((ROOT/'src/feeding/rekep/configs/config.yaml').read_text())['env'],
                        execute=execute, hardware=True)
    cap, out = None, None
    log, rec = [], {}
    try:
        _run(a, ap, execute, env, log, rec)
    finally:
        if rec.get('_cap') is not None and execute and rec['_cap'].fraction < 1:
            rec['_cap'].restore()
        out = rec.pop('_out', None); rec.pop('_cap', None)
        if out is not None:
            (out/'trace_log.json').write_text(json.dumps(log))
            (out/'run.json').write_text(json.dumps(rec, indent=1, default=str))
            print(f'[done] logs in {out.relative_to(ROOT)}', flush=True)


def _run(a, ap, execute, env, log, rec):
    t_start = time.monotonic()
    # ---- spoon arm: connect, unfold if at rest, clamp the spoon (needs nothing about the bowl)
    env.reset(unfold=False)
    if execute and env.at_rest(tolerance_deg=env.config['near_rest_deg']):
        env.reset(unfold=True)
    jaw = float(env.get_command_jaw())
    if execute:
        jaw = real.clamp_spoon(env, torque_limit=json.loads((ROOT/'config/scoop_real.json').read_text()).get('clamp_torque_limit', 600))
    print(f'[warm] spoon arm connected, spoon clamped: {time.monotonic() - t_start:.1f} s', flush=True)
    if a.go:                                   # warm: wait here (arm held where it is) for the bowl to be ready
        import shlex
        gp = Path(a.go); print(f'[warm] ready; waiting for {gp}', flush=True)
        t_w = time.monotonic()
        while not gp.exists():
            if time.monotonic() - t_w > a.go_timeout:
                raise SystemExit(f'[warm] no go file after {a.go_timeout:.0f} s: not moving')
            time.sleep(.05)
        time.sleep(.05)                        # the writer renames it into place; settle anyway
        txt = gp.read_text().strip()
        if txt == 'abort':
            raise SystemExit('[warm] aborted: not moving')
        a = ap.parse_args(sys.argv[1:] + shlex.split(txt))
        print(f'[warm] go after {time.monotonic() - t_w:.1f} s waiting: {txt}', flush=True)
    if not a.bowl_xy:
        raise SystemExit('--bowl-xy is required')
    t_go = time.monotonic()
    rc = json.loads((ROOT/'config/scoop_real.json').read_text())
    rc['rim_min_sectors'] = 6                    # Nov 29: 7 sectors over 173 deg, rms 2.7 mm was refused at 8
    rc['rim_max_shift'] = a.rim_max_shift      # the side grip's joint-model rim centre runs ~6 cm off (joints under-read the tilt)
    guess = np.array([float(v) for v in a.bowl_xy.split(',')])
    cfg = load_config()
    cfg['bowl_profile'] = rc.get('bowl_profile', cfg['bowl_profile']); cfg['spoon'].update(rc['spoon'])
    if rc.get('fingertip_to_dish_center'):
        cfg['spoon']['neck'] = rc['fingertip_to_dish_center'] - cfg['spoon']['length']/2
    cfg['bowl_center_xy'] = guess.tolist()
    prof = json.loads((ROOT/cfg['bowl_profile']).read_text())
    r_in, r_out, height = prof['rim_inner_diameter_m']/2, prof['rim_outer_diameter_m']/2, prof['height_m']
    plane = json.loads((CALIBRATION_DIR/'table_plane.json').read_text())
    n_, d_ = plane['normal'], plane['offset']
    table_z = float(-(d_ + n_[0]*guess[0] + n_[1]*guess[1])/n_[2]); cfg['table_top_z'] = table_z
    geo_cfg = json.loads(json.dumps(cfg)); geo_cfg['beans']['settle_seconds'] = .01
    geo = ScoopScene(geo_cfg, seed=0, n_beans=1, cache_dir=ROOT/'outputs/scoop_sim/placement_cache')
    outer_rh = tiltmod.load_outer(prof)
    out = ROOT/'outputs/few_beans/real'/time.strftime('%Y-%m-%d/%H%M%S'); out.mkdir(parents=True, exist_ok=True)
    rec.update(args=vars(a), out=str(out), _out=out, startup_s=round(t_go - t_start, 1))
    cap = None
    jaw_model = float(np.clip(jaw, *env.kinematics.joint_limits_rad[-1]))
    ik = SpoonIK(geo.spoon, jaw_model); ik.bounds = env.kinematics.joint_limits_rad[:5]
    tc = rc.get('tip_correction', {}); ik.correction = (tc.get('radial', 0.), tc.get('down', 0.))
    limits = env.kinematics.joint_limits_rad
    model_clear = lambda q: float(np.min(env.kinematics.clearances(np.r_[q, jaw_model])))
    q_obs = np.asarray(env.reset_joints[:5], float)
    speed = a.transit_speed          # Rohan Nov 30: faster (was rc travel_speed 0.7)
    move = lambda pts: [env.execute_path(np.atleast_2d(p), speed, jaw) for p in pts]
    clear = real.Clearance(Planner(geo), ik)
    move(real.route(clear, env.get_arm_joint_positions(), q_obs, limits, rc['transit_clearance'], model_clear))

    # ---- the estimate: 3-D rim fit (centre, low side), tilt size from the bowl arm's claw
    obs = env.get_cam_obs(); np.savez_compressed(out/'obs.npz', **obs)
    pts = real.backproject(obs['depth'], obs['intrinsics'], obs['T_base_camera'])
    fit = real.locate_bowl(pts, r_in, r_out, table_z + height, guess, rc)
    tb, tfit, lines = tiltmod.observe_tilt(pts, Bowl(geo.bowl.inner_rh, geo.bowl.wall, height, np.r_[guess, table_z + height]),
                                           outer_rh, guess, table_z, rc, None if a.bowl_tilt_deg is None else (a.bowl_tilt_deg, None),
                                           start=fit['center_xy'] if fit['ok'] else None)
    print('\n'.join(lines), flush=True)
    src = 'spoon-side rim fit'
    if a.cam_bowl:   # the one bowl pose: the two-camera estimator (src/feeding/bowl_pose.py), same as the stilt camera gate
        cb = json.loads(Path(a.cam_bowl).read_text())
        S = BA.load_base()['T']
        c_s = S[:3, :3] @ np.asarray(cb['rim_centre_arm'], float) + S[:3, 3]
        n_s = S[:3, :3] @ np.asarray(cb['axis_arm'], float); n_s = n_s/np.linalg.norm(n_s)*np.sign(n_s[2])
        tbc = tiltmod.TiltedBowl.from_rim(Bowl(geo.bowl.inner_rh, geo.bowl.wall, height, np.r_[guess, table_z + height]), outer_rh, c_s, n_s, table_z)
        tc_deg = float(np.degrees(np.arccos(np.clip(n_s[2], -1, 1))))
        print(f"[tilt] TWO-CAMERA pose (used): tilt {tc_deg:.1f} deg (server {cb['tilt_deg']}), rim centre "
              f"({c_s[0]:.3f}, {c_s[1]:.3f}, {c_s[2]*1e3:.0f} mm), low rim {(tbc.rim_min - table_z)*1e3:.0f} mm, "
              f"high rim {(tbc.rim_max - table_z)*1e3:.0f} mm above the table", flush=True)
        if tfit.get('ok') and tb is not None:
            d = np.linalg.norm(tb.center[:2] - tbc.center[:2])*1e3
            print(f"[tilt] COMPARE spoon-side rim fit: tilt {float(tfit['theta_deg']):.1f} vs two-camera {tc_deg:.1f} deg, "
                  f"centre {d:.0f} mm apart", flush=True)
        rec['cam_bowl'] = cb; tb, src = tbc, 'two-camera'
    if tb is None:
        raise SystemExit('Not moving: no bowl pose (two-camera file missing and no spoon-side rim fit)')
    rec['est'] = dict(source=src, center=np.round(tb.center, 4).tolist(), low_point=np.round(tb.low_point(), 4).tolist(),
                      tilt=round(float(np.degrees(np.arccos(np.clip(tb.R[2, 2], -1, 1)))), 1))
    beans, pile_c, mask = (None, None, None) if a.no_pile else pile(obs, out, tb)
    refs = colour_refs(obs, tb, mask)
    if beans is None and not a.no_pile and json.loads(a.opts).get('wrist_aim', True):
        print('[pile] none in the RealSense view: starting over the bowl model\'s pool, the wrist camera aims', flush=True)
    elif beans is None and not a.no_pile:
        raise SystemExit('Not moving: no SAM bean mask (the entry must be on bare bowl; --no-pile to aim at the model pool)')

    # ---- bowl-arm keep-out (the bowl arm is not in the planner's model), as scoop_real.py
    keep = float(a.keepout if a.keepout is not None else rc.get('bowl_arm_keepout', .03))
    B = BA.bowl_arm_polyline_spoon_frame()
    r_link, r_spoon, r_finger = .03, float(cfg['spoon']['width'])/2, .01
    B_link, B_finger = B[:len(BA.LINK_BODIES)], B[len(BA.LINK_BODIES) - 1:]
    nl = len(BA.LINK_BODIES)

    def arm_clear(q):
        tip, R = ik.fk(q[:5])
        S = BA.link_polyline(env.kinematics, np.r_[q[:5], jaw_model], extra=[tip - R[:, 0]*geo.spoon.a, tip])
        return min(BA.polyline_distance(sp, bp) - rs - rb for sp, rs in ((S[:nl], r_link), (S[nl - 1:], r_spoon))
                   for bp, rb in ((B_link, r_link), (B_finger, r_finger)))
    route_clear = lambda q: min(model_clear(q), arm_clear(q) - keep + .003)

    # ---- torque cap + guards
    cap = torque.TorqueCap(env.robot.reader.robot.bus if execute else None, torque.CAPPED, .2); rec['_cap'] = cap
    st = dict(t_temp=0., temps=None)

    def guard(q):
        if arm_clear(q) < keep:
            raise Stop(f'commanded pose {arm_clear(q)*1e3:.0f} mm from the bowl arm (keep-out {keep*1e3:.0f})')
        if model_clear(q) < 0:
            raise Stop('commanded pose hits the table / the arm itself')
        if not execute:
            return
        qm = np.asarray(env.robot.joint_positions(), float)[:5]
        lag = np.degrees(np.abs(np.asarray(env.robot.last, float)[:5] - qm))
        if lag.max() > a.max_lag_deg:
            raise Stop(f'joint {int(lag.argmax())} {lag.max():.1f} deg behind its command')
        if sim.t0 is not None and time.monotonic() - sim.t0 > a.max_s:
            raise Stop(f'contact phase over {a.max_s:.0f} s')
        if time.monotonic() - st['t_temp'] > .5:
            st['temps'], st['t_temp'] = torque.read_status(env.robot.reader.robot.bus)['temp'], time.monotonic()
            hot = {j: t for j, t in (st['temps'] or {}).items() if t is not None and t > a.max_temp}
            st.setdefault('tlog', []).append([round(st['t_temp'], 1), st['temps']]); rec['temps'] = st['tlog']
            if hot and st.get('hot'):     # two reads in a row (0.5 s apart): Nov 29 single reads of 58/64 C fell to ~40 within minutes
                raise Stop(f'servo too hot: {hot}')
            st['hot'] = hot

    def transit(q_h):
        tip, R = ik.fk(q_h)
        q0 = np.asarray(env.get_arm_joint_positions(), float)[:5]
        margin = rc['transit_clearance']

        def why_not(a_, b_):                         # the first check a straight joint-space line a_ -> b_ fails
            lo_ = min(margin, clear(a_), clear(b_))
            for f in np.linspace(0, 1, 41):
                q = a_ + f*(b_ - a_)
                if clear(q) < lo_ - 1e-3:
                    return f'{f:.2f} along: spoon {clear(q)*1e3:.0f} mm over the bowl model (needs {lo_*1e3:.0f})'
                if model_clear(q) < .003:
                    return f'{f:.2f} along: table / self clearance {model_clear(q)*1e3:.0f} mm'
                if arm_clear(q) < keep:
                    return f'{f:.2f} along: {arm_clear(q)*1e3:.1f} mm from the bowl arm (keep-out {keep*1e3:.0f})'
            return None
        tried = [f'hover itself {arm_clear(q_h)*1e3:.1f} mm from the bowl arm']
        dense = None
        if arm_clear(q_h) < keep:
            raise SystemExit('No transit: the hover pose itself is inside the bowl-arm keep-out (' + tried[0] + ')')
        # always over the rim first, then straight down (Nov 29: the direct route came in under the rim and shoved the bowl 3 cm).
        # the rim the spoon crosses = the one nearest the arm (a tilted bowl's far rim is 5 cm higher and out of reach)
        r0 = max(0., tb.rim_pts[np.argmin(np.linalg.norm(tb.rim_pts[:, :2], axis=1)), 2] + .02 - tip[2])
        for rise in (r0 + .03, r0 + .015, r0):
            q_hi, pe, ae = ik.solve(tip + [0, 0, rise], R[:, 0], R[:, 2], q_h)
            if pe > .004 or ae > 20:      # a via point: the joint-space descent sets the angle at the hover, not this
                tried.append(f'{rise*100:.1f} cm above: no pose ({pe*1e3:.0f} mm, {ae:.0f} deg)'); continue
            w = why_not(q_hi, q_h)
            if w:
                tried.append(f'{rise*100:.1f} cm above -> hover: {w}'); continue
            try:
                dense = [np.asarray(p, float) for p in real.route(clear, q0, q_hi, limits, margin, route_clear, tries=600)]
                break
            except ValueError:
                tried.append(f'{rise*100:.1f} cm above: {why_not(q0, q_hi)}')
        print('[transit] ' + ' | '.join(tried), flush=True)
        if dense is None:
            raise SystemExit('No transit route: ' + ' | '.join(tried))
        rec['above_m'] = rise
        down = [q_hi + f*(q_h - q_hi) for f in np.linspace(0, 1, 9)]
        worst = min([arm_clear(q) for q in dense + down])
        print(f'[transit] NOT ReKep: route to {rise*100:.1f} cm above the hover (orientation {ae:.0f} deg off) ({len(dense)} points), straight down; hover tip '
              f'{np.round(tip*1e3).tolist()} mm; closest to the bowl arm {worst*1e3:.0f} mm (keep-out {keep*1e3:.0f})', flush=True)
        rec['hover'] = dict(q=np.round(q_h, 4).tolist(), tip=np.round(tip, 4).tolist(), bowl_arm_mm=round(worst*1e3))
        draw_entry(obs, out, mask, tb, pile_c, tip, beans)
        if worst < keep:
            raise SystemExit('transit too close to the bowl arm')
        if not execute:
            raise Stop('dry run: planned up to the hover, nothing moved')
        move(dense); env.execute_path(np.array(down), a.down_speed, jaw)
        print('[transit] at the hover', flush=True)

    sim = RealSim(env, ik, geo.spoon, jaw, cap, guard, limits, execute, transit, log)
    pol = dict(N.BASE, **N.PSTAR); pol.pop('repool', None); pol.update(N.REAL)
    pol.update(wrist=False, wrist_aim=True, cap=a.cap, hover=.04, stall_s=1.5, tuck_rise=.02, press=.008, speed=.015, back_v=.006, rim_stop=.015, exit_back=.02, land_rim=.035, land_centre=True)   # half speed (Rohan Nov 29: slower, key frames)   # robot (Nov 29 run): stop pushing when stalled, tuck while rising, press harder under the pile   # hover 4 cm (sim 6): lower = further from the bowl arm's claw over the wheel
    pol.update(json.loads(a.opts))
    if beans is not None:
        tilt_now = float(rec['cam_bowl']['tilt_deg']) if 'cam_bowl' in rec else float(rec['est']['tilt'])   # vs the TABLE (two-camera), not the spoon base z (5 deg apart)
        pocket = np.asarray(tb.low_point(), float)[:2]
        # aim at the POCKET (the bowl model's low point, where the beans pool) once the bowl is tilted; the pile centre when flat
        pol.update(_beans_xy=beans[:, :2], _target=pocket if tilt_now > 6. else pile_c[:2])
        Q_ = beans[:, :2] - beans[:, :2].mean(0); w_, V_ = np.linalg.eigh(Q_.T @ Q_/len(Q_))
        el_ = float(np.sqrt(w_[-1]/max(w_[0], 1e-12)))
        rec['strip'] = dict(dir=np.round(V_[:, -1], 3).tolist(), elongation=round(el_, 2))
        if el_ >= a.strip_min_ratio:     # Rohan Nov 30: an elongated strip -> aim at ITS centre and drag along it
            pol.update(_target=pile_c[:2], _strip_dir=V_[:, -1])
            sd_ = V_[:, -1]*np.sign(V_[:, -1] @ pile_c[:2]); u_ = pile_c[:2]/np.linalg.norm(pile_c[:2])
            print(f'[trace] bean strip (RealSense SAM): elongation {el_:.1f}, {np.degrees(np.arctan2(u_[0]*sd_[1] - u_[1]*sd_[0], u_ @ sd_)):+.0f} deg '
                  f'off the radial drag: aim at its centre ({pile_c[0]:.3f}, {pile_c[1]:+.3f}), drag along it (turn capped at {pol.get("strip_cap", 30.):.0f} deg)', flush=True)
        else:
            print(f'[trace] bean pile not elongated ({el_:.1f} < {a.strip_min_ratio}): no strip direction', flush=True)
        print(f'[trace] aim: {"strip centre" if "_strip_dir" in pol else "pocket" if tilt_now > 6. else "pile centre"} (tilt {tilt_now:.1f} deg vs the table) ({pol["_target"][0]:.3f}, {pol["_target"][1]:+.3f}); '
              f'pile centre {np.linalg.norm(pile_c[:2] - pocket)*1e3:.0f} mm from the pocket', flush=True)
    pol['_land_ok'] = lambda q: arm_clear(np.asarray(q, float)) >= keep + .004   # landing spot / slide-back kept off the bowl arm
    rec['policy'] = {k: v for k, v in pol.items() if not k.startswith('_')}
    print(f'[trace] policy {json.dumps({k: v for k, v in pol.items() if not k.startswith("_")})}', flush=True)
    if execute and not a.yes:
        input('Enter to move: ')
    KEYS = {'hover above the entry': '1_hover', 'aim:': '1b_aimed', 'sliding back': '2_landed', 'near wall': '3_slide_end',
            'stopped at the bowl-arm keep-out': '3_slide_end', 'tracing the surface': '4_drag_start',
            'tuck': '5_drag_end', 'wrist up': '5_drag_end', 'lift': '6_tucked'}
    kdir = out/'keyframes'; kdir.mkdir(exist_ok=True)
    wcam, burst = None, [None]
    bdir = out/'burst'
    clock = lambda: time.monotonic() - (sim.t0 or 0.)

    def burst_start():                           # every frame of both cameras from the hover to the lift
        if not execute or burst[0] is not None:
            return
        try:
            burst[0] = RSBurst(env.config['camera'], bdir, clock, log)
        except Exception as e:
            print(f'[key] no RealSense burst ({e!r})', flush=True)
        if wcam is not None:
            bdir.mkdir(exist_ok=True); wcam.clock = clock; wcam.burst = bdir
        print('[key] burst recording on (every frame, both cameras)', flush=True)

    def burst_stop():
        n_rs = burst[0].close() if burst[0] is not None else 0
        n_wr = wcam.n_burst if wcam is not None else 0
        if wcam is not None:
            wcam.burst = None
        if burst[0] is not None or n_wr:
            rec['burst'] = dict(dir=str(bdir), realsense=n_rs, wrist=n_wr)
            print(f'[key] burst: {n_rs} RealSense + {n_wr} wrist frames in {bdir}', flush=True)
        burst[0] = None
    if execute:
        try:
            wcam = WristCam(out/'wrist.mp4')
        except Exception as e:
            print(f'[key] no wrist camera ({e!r})', flush=True)

    def keyframe(tag):
        """The RealSense frame (measured tip green, bowl model ring white) + a ZED snap from the server; the arm
        holds its last command meanwhile."""
        import cv2, threading, urllib.request
        t_k = time.monotonic()
        threading.Thread(target=lambda: urllib.request.urlopen(f'http://127.0.0.1:8765/snap?tag={out.name}_{tag}', timeout=10).read(),
                         daemon=True).start()
        try:
            if burst[0] is not None and burst[0].latest is not None:     # streaming: the latest frame, no pause, no depth
                ob = dict(intrinsics=env.intrinsics, T_base_camera=env.T_base_camera); img = burst[0].latest.copy()
            else:
                ob = env.get_cam_obs(); img = cv2.cvtColor(np.asarray(ob['rgb']), cv2.COLOR_RGB2BGR).copy()
            px, _, _ = _px(ob)
            th = np.linspace(0, 2*np.pi, 60)
            cv2.polylines(img, [np.array([px(tb.center + tb.rim_radius*(np.cos(t)*tb.R[:, 0] + np.sin(t)*tb.R[:, 1])) for t in th])], True, (255, 255, 255), 1)
            q_ = sim.arm_q(); tip_, R_ = ik.fk(q_)
            cv2.circle(img, px(tip_), 4, (0, 255, 0), -1)
            cv2.putText(img, f'{tag}  tip ({tip_[0]*1e3:.0f}, {tip_[1]*1e3:.0f}, {(tip_[2] - table_z)*1e3:.0f} mm up)', (8, 20),
                        cv2.FONT_HERSHEY_SIMPLEX, .5, (0, 255, 255), 1)
            cv2.imwrite(str(kdir/f'{tag}.jpg'), img)
            np.savez_compressed(kdir/f'{tag}.npz', q=q_, **({'depth': ob['depth']} if 'depth' in ob else {}))
            rec.setdefault('keyframes', []).append(dict(tag=tag, t=round(t_k - (sim.t0 or t_k), 2), tip=np.round(tip_, 4).tolist()))
        except Exception as e:
            print(f'[key] {tag} failed: {e!r}', flush=True)
        if wcam is not None:
            wcam.save(kdir/f'{tag}_wrist.jpg')
        sim.t_last = time.monotonic()            # the pause is not a control-loop overrun

    def wrist_check():
        """Over the bowl? SAM on the wrist frame just left and right of the dish; each region's mean colour vs this
        run's references from the RealSense (bowl interior / table around the bowl). Either side table = a miss."""
        import cv2, urllib.request
        if wcam is None or wcam.frame is None or refs is None:
            return None
        f = wcam.frame.copy(); npz = kdir/'hover_wrist_rgb.npz'
        np.savez(npz, rgb=cv2.cvtColor(f, cv2.COLOR_BGR2RGB))
        lab = cv2.cvtColor(f, cv2.COLOR_BGR2LAB).reshape(-1, 3).astype(float)
        out_ = []
        for (u_, v_) in WRIST_PROBES:
            with urllib.request.urlopen(f'http://127.0.0.1:8765/segment?npz={npz}&u={u_}&v={v_}', timeout=30) as r_:
                res_ = json.loads(r_.read())
            m_ = np.load(res_['masks']); k_ = int(np.argmax(res_['scores']))
            # colour only (Lab a, b): the wrist camera and the RealSense expose differently (lightness 137 vs 75 on
            # the same red, Nov 30 17:14), and the median so a sticker or glare inside the bowl mask can't pull it
            c_ = np.median(lab[m_[k_].ravel()], 0)
            db, dt_ = np.linalg.norm((c_ - refs['bowl'])[1:]), np.linalg.norm((c_ - refs['table'])[1:])
            out_.append(dict(px=[u_, v_], bowl=round(float(db), 1), table=round(float(dt_), 1), side='bowl' if db < dt_ else 'table'))
        rec['wrist_check'] = out_
        print(f'[key] wrist check at the hover: ' + ', '.join(f"{c['side']} (colour distance bowl {c['bowl']}, table {c['table']})" for c in out_), flush=True)
        return all(c['side'] == 'bowl' for c in out_)

    def say_key(s_):
        print(f'[trace] {s_}', flush=True)
        # wrist check at the hover: OFF for now (Rohan Nov 30: 4 s, the aim probes cover it); the code stays above
        # if s_.startswith('hover above the entry') and execute and wrist_check() is False:
        #     keyframe('1_hover_MISS')
        #     raise Stop('MISS: the wrist camera sees the table beside the dish at the hover (not over the bowl); not descending')
        k_ = next((v for k, v in KEYS.items() if s_.startswith(k)), None)
        if k_ is None and s_.startswith(('stalled', 'at the rim')):
            k_ = '5a_stopped'
        if k_ and execute:
            keyframe(k_)
        if k_ == '1_hover':
            burst_start()
    T = RealTracer(sim, tb, say=say_key, **pol)
    T.wcam, T.kdir = wcam, kdir
    try:
        res = T.run()
    except Stop as e:
        res = dict(why=f'stopped: {e}')
    except Exception as e:                      # any crash still lifts the spoon out below
        import traceback; traceback.print_exc()
        res = dict(why=f'crashed: {e!r}')
    finally:
        if execute:
            q_now = real.hold_in_place(env, jaw)[:5]
            cap.restore()
        if T.aim_log is not None:
            rec['aim'] = T.aim_log
    rec['result'] = {k: v for k, v in res.items() if not k.startswith('fate') and k not in ('captured', 'peak_on_dish',
                     'at_wall_on_dish', 'after_pump_on_dish', 'after_tuck_on_dish', 'after_hold_on_dish', 'n')}
    print('[trace] result ' + json.dumps({k: (round(v, 1) if isinstance(v, float) else v) for k, v in rec['result'].items()
                                          if k in ('why', 'contact', 'relands', 'wall', 'drag_mm', 'phi_end_deg', 'rise_mm',
                                                   'contact_z_err_mm', 'sag_mm', 'nose_down_end_deg', 'blocked_ticks')}), flush=True)
    try:                                        # the burst runs on through the lift (Nov 30: a fresh RealSense open for the
                                                # 7_lifted keyframe cost ~3 s)
        if execute and sim.t0 is not None:          # out: straight up (if not already high), then back to the observe pose
            tip = ik.fk(q_now)[0]
            if tip[2] < table_z + height + .05:          # straight up (orientation may relax: an exact-orientation IK failed once)
                R_ = ik.fk(q_now)[1]
                for up in (.06, .05, .04, .03):
                    q_up, pe, ae = ik.solve(tip + [0, 0, up], R_[:, 0], R_[:, 2], q_now)
                    if pe < .005 and ae < 15:
                        env.execute_path(np.array([q_now + f*(q_up - q_now) for f in np.linspace(0, 1, 11)]), a.down_speed, jaw)
                        print(f'[trace] up {up*100:.0f} cm', flush=True); keyframe('7_lifted'); break
                else:
                    raise SystemExit('no pose straight above the spoon: holding where it is (experiments/few_beans/spoon_out.py)')
    finally:
        burst_stop()
    if execute and sim.t0 is not None:
        move(real.route(clear, env.get_arm_joint_positions(), q_obs, limits, rc['transit_clearance'], route_clear))
        print('[trace] back at the observe pose', flush=True)
    if wcam is not None:
        wcam.close()


if __name__ == '__main__':
    main()
