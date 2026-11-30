"""Check the bowl-arm base calibration: send the closed claw tip (pointing down) to a few spoon-frame points a few cm
above the table, measure the real tip with the RealSense (background-subtracted, dark pixels, lowest points) and print
real - commanded.   python verify_tip.py X,Y,H;X,Y,H;...   (H = tip height above the table, m)"""
import sys, json, time, yaml, cv2, numpy as np
from pathlib import Path
ROOT = Path(__import__('os').environ.get('FEEDING_ROOT', Path.home()/'feeding')); sys.path[:0] = [str(ROOT/s) for s in ('scripts', 'src', 'lerobot/src', 'experiments')]
from feeding import bowl_arm as BA
from feeding.scoop import real
from feeding.rekep.environment import ReKepSO101Env
import bowl_arm_touch_auto as A

pts = [tuple(map(float, s.split(','))) for s in sys.argv[1].split(';')]
bowl_xy = (.399, .025)
base = BA.load_base(); T = np.asarray(base['T']); jm = BA.JointMap(offsets_deg=base['offsets_deg'])
kin = BA.arm_kinematics(None, table=False)
tcp = BA.TCPKinematics(kin, BA.TIP_OFFSET)
lim = jm.limits(kin.joint_limits_rad)
n, d = A.table_plane()
env = ReKepSO101Env(yaml.safe_load((ROOT/'src/feeding/rekep/configs/config.yaml').read_text())['env'], execute=False, hardware=True)
K, Tc = env.intrinsics, env.T_base_camera
tz = lambda xy: A.table_z(n, d, xy)
obs = lambda: env.get_cam_obs()
up = BA.to_arm(T, [0, 0, 1.])[0] - BA.to_arm(T, [0, 0, 0.])[0]
kr = BA.arm_kinematics(T, [BA.cylinder_obstacle('bowl', T, bowl_xy, tz(bowl_xy) - .01, tz(bowl_xy) + .085, .11)])


def cloud(o):
    D = o['depth']; H, W = D.shape; v, u = np.mgrid[:H, :W]
    return np.dstack([(u-K[0, 2])*D/K[0, 0], (v-K[1, 2])*D/K[1, 1], D]) @ Tc[:3, :3].T + Tc[:3, 3]


def measure(o, B, target):
    D, rgb = o['depth'], o['rgb']
    pc = cloud(o)
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    new = (D > 0) & ((B == 0) | (D < B - .015)) & ((hsv[..., 2] < 100) | ((hsv[..., 0] >= 4) & (hsv[..., 0] <= 22) & (hsv[..., 1] > 150)))
    new &= np.linalg.norm(pc - target, axis=-1) < .12
    new = cv2.morphologyEx(new.astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    nl, lab, st, _ = cv2.connectedComponentsWithStats(new, 8)
    if nl < 2:
        return None
    m = lab == 1 + int(np.argmax(st[1:, 4]))
    P = pc[m]; h = P @ n + d
    return np.median(P[h <= np.percentile(h, 3)], 0)


io = BA.BowlArmIO(jm, write=True).open()
try:
    io.hold_here() if not io.torque().all() else None
    io.last = io.raw().astype(int)
    jaw = io.jm.raw_to_q(io.last)[5]
    clear = lambda q: float(np.min(kr.clearances(np.r_[q[:5], jaw])))
    # background: arm raised out of the way first
    q = io.q()
    B = obs()['depth']
    for (x, y, h) in pts:
        p = np.r_[x, y, tz((x, y)) + h]
        _, R = A.down_pose(T, p)
        best = None
        for rz in np.deg2rad(np.arange(0, 360, 30)):
            c, s = np.cos(rz), np.sin(rz)
            qh, pe, ae = BA.ik_pose(tcp, io.q()[:5], BA.to_arm(T, p + [0, 0, .05])[0], R @ np.array([[1, 0, 0], [0, c, -s], [0, s, c]]),
                                    lim, jaw, rot_weight=.3)
            if best is None or (pe < .003 and ae < best[2]):
                best = (qh, pe, ae)
        qh, pe, ae = best
        if pe > .003 or ae > 25:
            print(f'[skip] {x, y, h}: IK off ({pe*1e3:.1f} mm, {ae:.0f} deg)'); continue
        route = real.route(clear, io.q()[:5], qh, lim, .01)
        io.follow(np.array(route), .2, jaw, tracking_tol=.2)
        down, de, da = BA.straight_line(tcp, qh, -.05*up, lim, jaw)
        io.follow(down, .08, jaw, tracking_tol=.15)
        time.sleep(.8)
        qm = io.q()
        tip_model = BA.to_spoon(T, BA.tip_position(kin, qm))[0]
        o = obs(); real_tip = measure(o, B, tip_model)
        vis = cv2.cvtColor(o['rgb'], cv2.COLOR_RGB2BGR)
        def px(p):
            c = np.linalg.inv(Tc) @ np.r_[p, 1]; return int(K[0, 0]*c[0]/c[2] + K[0, 2]), int(K[1, 1]*c[1]/c[2] + K[1, 2])
        cv2.circle(vis, px(tip_model), 5, (0, 255, 255), 2)
        if real_tip is not None: cv2.circle(vis, px(real_tip), 5, (0, 255, 0), 2)
        cv2.imwrite(str(ROOT/f'outputs/cfg_probe/verify_{x:.2f}_{y:.2f}.jpg'), vis)
        if real_tip is None:
            print(f'[meas] {x, y, h}: tip not found')
        else:
            e = (real_tip - tip_model)*1e3
            print(f'[meas] target ({x:.3f}, {y:.3f}, {h*1e3:.0f} mm up): model tip {np.round(tip_model, 3).tolist()} '
                  f'({float(tip_model @ n + d)*1e3:.0f} mm up), real {np.round(real_tip, 3).tolist()} ({float(real_tip @ n + d)*1e3:.0f} mm up); '
                  f'real - model {np.round(e).tolist()} mm', flush=True)
        back, _, _ = BA.straight_line(tcp, io.q()[:5], .06*up, lim, jaw)
        io.follow(back, .1, jaw, tracking_tol=.2)
except BaseException as e:
    print(f'[abort] {e!r}: holding', flush=True); io.stop()
finally:
    io.close()
