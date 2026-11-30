"""Picture of the WRIST-PITCH tilt (src/feeding/rekep/wheel_pitch.py) at a candidate bowl spot, before anything moves.
Plans it (side grasp, tilt up to --pool in 5 deg steps, back down to --scoop), then draws the SO-101 (real meshes),
the bowl (measured profile) with its wheel, the table: flat until the jaws close, then carried rigidly by the pinch.
Planning + drawing only, no serial port.

    MUJOCO_GL=egl python experiments/radial_line/render_pitch.py --bowl 0.42,-0.08 --wheel -30 --az -90 --out outputs/radial_line/pitch_042

Writes <out>_sheet.jpg, <out>.mp4, <out>_plan.json.
Markers: green line = the radial drag line through the expected bean strip (24 mm to the low side of the bowl centre,
pool_line.py), green arrow = the target low side, magenta line = toward the spoon-arm base, blue = the low foot the
bowl pivots on, cyan = where it started."""
import argparse, json, sys
import xml.etree.ElementTree as ET
from pathlib import Path
import cv2, mujoco, numpy as np
from scipy.spatial.transform import Rotation
ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT/'src')]
from feeding import bowl_arm as BA
from feeding.pickup.adapters.mujoco_model import JOINT_NAMES, ROBOT_XML
from feeding.rekep import wheel_pitch as WP, wheel_side as WS
from feeding.rekep.utils import get_config

ap = argparse.ArgumentParser()
ap.add_argument('--bowl', default='0.42,-0.08'); ap.add_argument('--wheel', type=float, default=-30.)
ap.add_argument('--az', type=float, default=-90.); ap.add_argument('--pool', type=float, default=45.)
ap.add_argument('--scoop', type=float, default=15.); ap.add_argument('--model-up-mm', type=float, default=26.)
ap.add_argument('--wheel-json', default=str(ROOT/'outputs/radial_line/wheel_arm_1557.json'))
ap.add_argument('--q0', default='31.6,-20.0,14.8,-1.4,-20.4')
ap.add_argument('--closed-pct', type=float, default=12.)
ap.add_argument('--strip-mm', type=float, default=24.)
ap.add_argument('--size', type=int, nargs=2, default=[640, 480])
ap.add_argument('--out', default=str(ROOT/'outputs/radial_line/pitch'))
a = ap.parse_args()
bxy = [float(v) for v in a.bowl.split(',')]

# ---------------------------------------------------------------- plan
g0 = WP.load_g0(a.wheel_json, a.model_up_mm)
g = WP.placed(g0, bxy, a.wheel)
dvec = WP.low_dir(g, WP.target_dir(bxy, a.az))
jm = BA.JointMap(offsets_deg=np.array(json.loads((BA.CALIBRATION_DIR/'realsense_bowlarm.json').read_text())['bowl_arm_joint_offsets_deg']))
A = WS.make_arm(g, jm, .01, 60., 5., -.007, obstacles=False)
cfg = get_config()
cfg['subgoal_solver'] = dict(cfg['subgoal_solver'], grasp_axis_tolerance=max(cfg['subgoal_solver']['grasp_axis_tolerance'], float(np.sin(np.deg2rad(25.)))))
c = WP.plan(g, A, np.deg2rad([float(v) for v in a.q0.split(',')]), dvec, a.pool, a.scoop, 5., .005, .065, cfg,
            side_opts=dict(approach_tol_deg=25., close_tol_deg=25.), signs=(1,))
steps = [s for s in c['steps'] if s['ok']]
print(f"[pitch] grasp {'OK' if c['ok'] else 'NOT OK'}, tilt {'OK' if c['tilt_ok'] else 'NOT OK'}: reached {c['reached']:.0f}; "
      f"wrist-flex share {c['wrist_share']:.2f}; joint change grasp -> top {np.round(c['joint_change_deg'], 1).tolist()} deg")
L = lambda x: np.asarray(x, float)[..., :5].tolist()
out = Path(a.out); out.parent.mkdir(parents=True, exist_ok=True)
Path(f'{out}_plan.json').write_text(json.dumps(dict(
    ok=c['ok_all'], bowl_spoon=bxy, wheel_bearing=a.wheel, az=a.az, pool=a.pool, scoop=a.scoop, d=c['d'].tolist(),
    q_start=L(np.deg2rad([float(v) for v in a.q0.split(',')])), q_hover=L(c['q_hover']), q_grasp=L(c['q_grasp']),
    path_down=L(c['path_in']), thetas=[s['theta'] for s in steps], q_tilts=[L(s['q']) for s in steps],
    tilt_paths=[L(s['path']) for s in steps], states=[s['state'] for s in steps],
    margins=[float(s['margin_deg'].min()) for s in steps], keypoints=c['keypoints_pitch'].tolist(), tcp=A.tcp.tolist()), indent=1))

# ---------------------------------------------------------------- scene
up, u = g.up, g.u
kp0 = c['keypoints_pitch']
q_g = np.asarray(c['q_grasp'], float)
jaw_closed = float(jm.jaw_pct_to_rad(a.closed_pct))
prof = json.loads((ROOT/'config/bowl_profile_2026-11-21_ruler.json').read_text())
bot = kp0[3]
rim_c = bot + prof['height_m']*up
T_sa = BA.load_base()['T']                                      # spoon base <- bowl-arm base
spoon_base = (np.linalg.inv(T_sa) @ np.r_[0, 0, 0, 1.])[:3]
spoon_base = spoon_base - (spoon_base @ up + g.d)*up
radial = bot - spoon_base; radial -= (radial @ up)*up; radial /= np.linalg.norm(radial)
side = np.cross(up, radial)
strip_c = bot + (a.strip_mm/1e3)*dvec + .004*up               # the bean strip, on the table under the bowl floor (marker only)


def bowl_mesh(n=72, k=36):
    o, i = np.array(prof['outer_rh']), np.array(prof['inner_rh'])
    o, i = o[np.linspace(0, len(o) - 1, k).astype(int)], i[np.linspace(0, len(i) - 1, k).astype(int)]
    loop = np.vstack([o, i[::-1]])
    ang = np.linspace(0, 2*np.pi, n, endpoint=False)
    V = np.array([[r*np.cos(t), r*np.sin(t), h] for r, h in loop for t in ang])
    F = []
    for j in range(len(loop) - 1):
        for t in range(n):
            p, q, r_, s = j*n + t, j*n + (t + 1) % n, (j + 1)*n + t, (j + 1)*n + (t + 1) % n
            F += [[p, q, s], [p, s, r_]]
    return V, np.array(F)


s_ = lambda v: ' '.join(f'{x:.6f}' for x in np.ravel(v))
quat = lambda R: np.roll(Rotation.from_matrix(R).as_quat(), 1)


def seg(parent, p0, p1, r, rgba):
    v = p1 - p0; L_ = np.linalg.norm(v); z = v/L_
    x = np.cross(z, up) if abs(z @ up) < .99 else np.cross(z, radial); x /= np.linalg.norm(x)
    ET.SubElement(parent, 'geom', type='cylinder', size=f'{r} {L_/2}', pos=s_((p0 + p1)/2), quat=s_(quat(np.c_[x, np.cross(z, x), z])),
                  rgba=rgba, contype='0', conaffinity='0')


def build():
    root = ET.parse(ROBOT_XML).getroot()
    root.find('compiler').set('meshdir', str(ROBOT_XML.parent/'assets'))
    vis = root.find('visual') if root.find('visual') is not None else ET.SubElement(root, 'visual')
    ET.SubElement(vis, 'global', offwidth='1600', offheight='1200')
    ET.SubElement(vis, 'headlight', ambient='.45 .45 .45', diffuse='.6 .6 .6', specular='0 0 0')
    asset = root.find('asset')
    V, F = bowl_mesh()
    ET.SubElement(asset, 'mesh', name='bowl_vis', vertex=' '.join(f'{x:.5f}' for x in V.ravel()), face=' '.join(map(str, F.ravel())))
    if asset.find("texture[@type='skybox']") is None:
        ET.SubElement(asset, 'texture', type='skybox', builtin='flat', rgb1='.82 .86 .90', rgb2='.82 .86 .90', width='64', height='64')
    wb = root.find('worldbody')
    Rt = np.c_[radial, side, up]
    tc = (bot + spoon_base)/2
    ET.SubElement(wb, 'geom', type='box', size='.55 .45 .01', pos=s_(tc - .0101*up), quat=s_(quat(Rt)), rgba='.80 .68 .48 1',
                  contype='0', conaffinity='0')
    ET.SubElement(wb, 'light', pos=s_(bot + .9*up), dir=s_(-up), diffuse='.5 .5 .5')
    # spoon-arm base stand-in and the radial line to it
    ET.SubElement(wb, 'geom', type='cylinder', size='.045 .03', pos=s_(spoon_base + .03*up), quat=s_(quat(Rt)), rgba='.3 .3 .35 1',
                  contype='0', conaffinity='0')
    seg(wb, spoon_base + .002*up, bot + .002*up, .002, '1 0 1 .9')
    seg(wb, strip_c - .09*radial, strip_c + .09*radial, .003, '0 .85 0 1')                     # drag line through the strip
    seg(wb, bot + .002*up, bot + .11*dvec + .002*up, .004, '0 .6 0 1')                         # low-side arrow
    ET.SubElement(wb, 'geom', type='sphere', size='.008', pos=s_(bot + .11*dvec + .002*up), rgba='0 .6 0 1', contype='0', conaffinity='0')
    R0 = np.c_[u, np.cross(up, u), up]
    b = ET.SubElement(wb, 'body', name='bowl', mocap='true', pos=s_(rim_c), quat=s_(quat(R0)))
    loc = lambda p: R0.T @ (p - rim_c)
    ET.SubElement(b, 'geom', type='mesh', mesh='bowl_vis', rgba='.85 .12 .10 1', contype='0', conaffinity='0')
    ET.SubElement(b, 'geom', type='cylinder', size=f'{WS.WHEEL_R} {WS.WHEEL_W/2}', pos=s_(loc(g.cen)), quat='0.7071068 0 0.7071068 0',
                  rgba='.08 .08 .08 1', contype='0', conaffinity='0')
    ET.SubElement(b, 'geom', type='cylinder', size=f'.006 {WS.WHEEL_W/2 + .001}', pos=s_(loc(g.cen)), quat='0.7071068 0 0.7071068 0',
                  rgba='.75 .75 .75 1', contype='0', conaffinity='0')
    ET.SubElement(b, 'geom', type='sphere', size='.006', pos=s_(loc(kp0[2])), rgba='.1 .2 1 1', contype='0', conaffinity='0')
    ET.SubElement(wb, 'geom', type='cylinder', size='.008 .0006', pos=s_(kp0[5] + .0006*up), quat=s_(quat(Rt)), rgba='0 .9 .9 1',
                  contype='0', conaffinity='0')
    c0 = bot + .05*up

    def cam(name, pos, look, fovy=40):
        z = pos - look; z /= np.linalg.norm(z)
        x = np.cross(up, z)
        x = radial.copy() if np.linalg.norm(x) < 1e-6 else x/np.linalg.norm(x)
        ET.SubElement(wb, 'camera', name=name, pos=s_(pos), xyaxes=s_(np.r_[x, np.cross(z, x)]), fovy=str(fovy))
    cam('spoon', c0 - .55*radial + .22*up, c0)                     # from behind the spoon arm, looking out along the radial line
    cam('low', c0 + .50*dvec + .08*up, c0)                         # from the low side: the bowl tilts toward the camera
    cam('top', bot + 2.2*up + .001*radial, bot, fovy=10)                # near-orthographic, straight down on the bowl
    cam('wide', c0 - .35*radial - .45*dvec + .40*up, c0 + .06*side, fovy=50)
    return mujoco.MjModel.from_xml_string(ET.tostring(root, encoding='unicode')), R0


m, R0 = build()
d = mujoco.MjData(m)
qadr = np.array([m.joint(n).qposadr[0] for n in JOINT_NAMES])
Tg = A.kin.T_base_gripper(np.r_[q_g, A.jaw_open])
T_b0 = np.eye(4); T_b0[:3, :3] = R0; T_b0[:3, 3] = rim_c
W, H = a.size
ren = mujoco.Renderer(m, H, W)


def frame(q, jaw, held, cams):
    d.qpos[qadr] = np.r_[q[:5], jaw]
    T = (A.kin.T_base_gripper(np.r_[q[:5], A.jaw_open]) @ np.linalg.inv(Tg) @ T_b0) if held else T_b0
    d.mocap_pos[0] = T[:3, 3]
    d.mocap_quat[0] = np.roll(Rotation.from_matrix(T[:3, :3]).as_quat(), 1)
    mujoco.mj_forward(m, d)
    res = []
    for cm in cams:
        ren.update_scene(d, camera=cm)
        res.append(cv2.cvtColor(ren.render(), cv2.COLOR_RGB2BGR))
    return res


def label(img, text, sub=''):
    for txt, org, sc in ((text, (10, 30), .75), (sub, (10, H - 14), .62)):
        if txt:
            cv2.putText(img, txt, org, cv2.FONT_HERSHEY_SIMPLEX, sc, (0, 0, 0), 4, cv2.LINE_AA)
            cv2.putText(img, txt, org, cv2.FONT_HERSHEY_SIMPLEX, sc, (255, 255, 255), 2, cv2.LINE_AA)
    return img


def sub_of(s):
    return f"tilt {s['state']['tilt']:.0f}, low side {s['state']['dir_err']:+.0f} deg off, foot {s['state']['foot_mm']:.0f} mm, pinch {s['state']['rise_mm']:+.0f} mm"


top = max(steps, key=lambda s: s['theta']) if steps else None
stages = [('hover (jaw open)', np.asarray(c['q_hover']), A.jaw_open, False, ''),
          ('at the wheel', q_g, A.jaw_open, False, ''),
          ('jaws closed', q_g, jaw_closed, True, 'tilt 0')]
mid = [s for s in steps if abs(s['theta'] - 20) < 1e-6 and s is not steps[-1]]
for s in (mid[:1] + ([top] if top else []) + ([steps[-1]] if steps and steps[-1] is not top else [])):
    stages.append((f"{'pool' if s is top else ('scoop' if s is steps[-1] else 'tilting')} {s['theta']:.0f} deg", s['q'], jaw_closed, True, sub_of(s)))
views = [('spoon', 'from behind the spoon arm'), ('low', 'from the low side'), ('top', 'top')]
rows = [[] for _ in views]
for name, q, jaw, held, sub in stages:
    for r, (img, (_, vn)) in enumerate(zip(frame(q, jaw, held, [v[0] for v in views]), views)):
        rows[r].append(label(img, name if r == 0 else vn, sub if r == 0 else ''))
sheet = np.vstack([np.hstack(r) for r in rows])
cv2.imwrite(f'{out}_sheet.jpg', sheet, [cv2.IMWRITE_JPEG_QUALITY, 88])
print('[render]', f'{out}_sheet.jpg', sheet.shape)

seq = [(np.asarray(c['q_hover']), A.jaw_open, False, 'hover')]*10
seq += [(np.asarray(q), A.jaw_open, False, 'approach along the fingers') for q in c['path_in']]
seq += [(q_g, A.jaw_open + f*(jaw_closed - A.jaw_open), False, 'closing on the wheel') for f in np.linspace(0, 1, 12)]
for s in steps:
    seq += [(np.asarray(q), jaw_closed, True, f"wrist pitch -> {s['theta']:.0f} deg") for q in s['path']]
    seq += [seq[-1]]*3
seq += [seq[-1]]*20
vw = cv2.VideoWriter(f'{out}.mp4', cv2.VideoWriter_fourcc(*'mp4v'), 20, (2*W, 2*H))
for q, jaw, held, txt in seq:
    f4 = frame(q, jaw, held, ['wide', 'spoon', 'low', 'top'])
    for img, n in zip(f4, ('overview', 'from behind the spoon arm', 'from the low side', 'top')):
        label(img, n)
    label(f4[0], 'overview', txt)
    vw.write(np.vstack([np.hstack(f4[:2]), np.hstack(f4[2:])]))
vw.release()
print('[render]', f'{out}.mp4', len(seq), 'frames')
