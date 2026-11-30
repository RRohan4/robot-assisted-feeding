"""MuJoCo picture of a side-grip plan (scripts/scratch_wheel/side_plan.py JSON) BEFORE anything moves: the SO-101 with
its real meshes, the bowl (measured profile) with the wheel on its rim, the table. The bowl is drawn where the plan
puts it: flat until the jaws close, then carried rigidly by the pinch (its far foot sliding over the table).
  python render.py /tmp/side_plan.json --out outputs/side_grip/plan [--video]
Writes <out>_sheet.jpg (3 views x stages) and, with --video, <out>.mp4.
Views: 'along the hinge' = looking back along the claw's approach (the bowl tilts in the picture plane),
'along the axle' = from outside the bowl at the wheel's face, 'top' = straight down the table normal.
Markers: yellow = pinch point, white line = the vertical line it rises on, blue = the bowl's far foot, cyan = where
that foot started."""
import argparse, json, sys
import xml.etree.ElementTree as ET
from pathlib import Path
import cv2, mujoco, numpy as np
from scipy.spatial.transform import Rotation
ROOT = Path.home()/'feeding'
sys.path[:0] = [str(ROOT/'src')]
from feeding import bowl_arm as BA
from feeding.pickup.adapters.mujoco_model import JOINT_NAMES, ROBOT_XML
from feeding.rekep import wheel_side as WS, wheel_tilt as WT

ap = argparse.ArgumentParser()
ap.add_argument('plan'); ap.add_argument('--out', default=str(ROOT/'outputs/side_grip/plan'))
ap.add_argument('--video', action='store_true'); ap.add_argument('--closed-pct', type=float, default=28.)
ap.add_argument('--tilts', type=float, nargs='*', default=None, help='tilt stages on the sheet (default: 3 evenly spaced)')
ap.add_argument('--size', type=int, nargs=2, default=[640, 480])
a = ap.parse_args()
P = json.loads(Path(a.plan).read_text())
G = P['geom']
g = WT.wheel_geometry(P['wheel'], G['shift'], G['rs_scale'], G['foot_r'])
jm = BA.JointMap(offsets_deg=np.array(json.loads((BA.CALIBRATION_DIR/'realsense_bowlarm.json').read_text())['bowl_arm_joint_offsets_deg']))
A = WS.make_arm(g, jm, G['tip_past'], G['open_pct'], G['joint_margin_deg'], G['rim_above'], obstacles=False)
A.rim_h = g.h(g.cen) + G['rim_above']
_ax = g.cen - (WS.WHEEL_W/2 + .003 + .083)*g.u
A.bowl_axis = _ax - g.h(_ax)*g.up
kp0 = np.array(P['keypoints'])
q_g = np.array(P['q_grasp'])
jaw_closed = float(jm.jaw_pct_to_rad(a.closed_pct))
up, u, apd = g.up, g.u, WS.approach_dir(g)
prof = json.loads((ROOT/'config/bowl_profile_2026-11-21_ruler.json').read_text())
rim_r, rim_h = prof['rim_outer_diameter_m']/2, A.rim_h
rim_c = A.bowl_axis + rim_h*up                                   # rim-top centre, bowl flat


def bowl_mesh(n=72, k=36):
    """Solid of revolution from the measured profile (rim-top centre origin, +z out of the opening)."""
    o, i = np.array(prof['outer_rh']), np.array(prof['inner_rh'])
    o, i = o[np.linspace(0, len(o) - 1, k).astype(int)], i[np.linspace(0, len(i) - 1, k).astype(int)]
    loop = np.vstack([o, i[::-1]])                                # bottom centre -> rim (outside) -> bottom centre (inside)
    ang = np.linspace(0, 2*np.pi, n, endpoint=False)
    V = np.array([[r*np.cos(t), r*np.sin(t), h] for r, h in loop for t in ang])
    F = []
    for j in range(len(loop) - 1):
        for t in range(n):
            p, q, r_, s = j*n + t, j*n + (t + 1) % n, (j + 1)*n + t, (j + 1)*n + (t + 1) % n
            F += [[p, q, s], [p, s, r_]]
    return V, np.array(F)


def build():
    root = ET.parse(ROBOT_XML).getroot()
    root.find('compiler').set('meshdir', str(ROBOT_XML.parent/'assets'))
    vis = root.find('visual') if root.find('visual') is not None else ET.SubElement(root, 'visual')
    ET.SubElement(vis, 'global', offwidth='1600', offheight='1200')
    ET.SubElement(vis, 'headlight', ambient='.45 .45 .45', diffuse='.6 .6 .6', specular='0 0 0')
    asset = root.find('asset')
    V, F = bowl_mesh()
    ET.SubElement(asset, 'mesh', name='bowl_vis', vertex=' '.join(f'{x:.5f}' for x in V.ravel()), face=' '.join(map(str, F.ravel())))
    wb = root.find('worldbody')
    s = lambda v: ' '.join(f'{x:.6f}' for x in np.ravel(v))
    quat = lambda R: np.roll(Rotation.from_matrix(R).as_quat(), 1)
    Rt = np.c_[apd, np.cross(up, apd), up]                        # table frame: x along the hinge axis, z up
    tc = g.cen - g.h(g.cen)*up - .08*u
    ET.SubElement(wb, 'geom', name='table_vis', type='box', size='.45 .45 .01', pos=s(tc - .0101*up), quat=s(quat(Rt)),
                  rgba='.80 .68 .48 1', contype='0', conaffinity='0')
    ET.SubElement(wb, 'light', pos=s(g.cen + .9*up + .3*u), dir=s(-up), diffuse='.5 .5 .5')
    if root.find('asset').find("texture[@type='skybox']") is None:
        ET.SubElement(root.find('asset'), 'texture', type='skybox', builtin='flat', rgb1='.82 .86 .90', rgb2='.82 .86 .90', width='64', height='64')
    R0 = np.c_[u, np.cross(up, u), up]                            # bowl frame: x toward the wheel, z out of the opening
    b = ET.SubElement(wb, 'body', name='bowl', mocap='true', pos=s(rim_c), quat=s(quat(R0)))
    loc = lambda p: R0.T @ (p - rim_c)
    ET.SubElement(b, 'geom', type='mesh', mesh='bowl_vis', rgba='.85 .12 .10 1', contype='0', conaffinity='0')
    ET.SubElement(b, 'geom', type='cylinder', size=f'{WS.WHEEL_R} {WS.WHEEL_W/2}', pos=s(loc(g.cen)), quat='0.7071068 0 0.7071068 0',
                  rgba='.08 .08 .08 1', contype='0', conaffinity='0')
    ET.SubElement(b, 'geom', type='cylinder', size=f'.006 {WS.WHEEL_W/2 + .001}', pos=s(loc(g.cen)), quat='0.7071068 0 0.7071068 0',
                  rgba='.75 .75 .75 1', contype='0', conaffinity='0')          # hub, so the wheel centre shows
    ET.SubElement(b, 'geom', type='sphere', size='.005', pos=s(loc(kp0[2])), rgba='.1 .2 1 1', contype='0', conaffinity='0')
    ET.SubElement(wb, 'geom', type='sphere', size='.004', pos=s(kp0[4]), rgba='1 .9 0 1', contype='0', conaffinity='0')
    ET.SubElement(wb, 'geom', type='cylinder', size='.0012 .09', pos=s(kp0[4] + .07*up), quat=s(quat(Rt)), rgba='1 1 1 .8',
                  contype='0', conaffinity='0')
    ET.SubElement(wb, 'geom', type='cylinder', size='.007 .0006', pos=s(kp0[6] + .0006*up), quat=s(quat(Rt)), rgba='0 .9 .9 1',
                  contype='0', conaffinity='0')
    c0 = kp0[4] + .02*up

    def cam(name, pos, look, fovy=38):
        z = pos - look; z /= np.linalg.norm(z)
        x = np.cross(up, z)
        if np.linalg.norm(x) < 1e-6:
            x = apd.copy()
        x /= np.linalg.norm(x)
        ET.SubElement(wb, 'camera', name=name, pos=s(pos), xyaxes=s(np.r_[x, np.cross(z, x)]), fovy=str(fovy))
    cam('hinge', c0 + .50*apd + .10*up - .06*u, c0 - .06*u)
    cam('axle', c0 + .45*u + .10*up - .03*apd, c0 - .03*apd)
    cam('top', c0 + .60*up - .05*u - .03*apd, c0 - .05*u - .03*apd, fovy=36)
    cam('wide', c0 + .45*u + .35*up + .45*apd, c0 - .08*u - .06*apd + .02*up, fovy=42)
    m = mujoco.MjModel.from_xml_string(ET.tostring(root, encoding='unicode'))
    return m, R0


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
    out = []
    for c in cams:
        ren.update_scene(d, camera=c)
        out.append(cv2.cvtColor(ren.render(), cv2.COLOR_RGB2BGR))
    return out


def label(img, text, sub=''):
    for txt, org, sc in ((text, (10, 30), .8), (sub, (10, H - 14), .7)):
        if txt:
            cv2.putText(img, txt, org, cv2.FONT_HERSHEY_SIMPLEX, sc, (0, 0, 0), 4, cv2.LINE_AA)
            cv2.putText(img, txt, org, cv2.FONT_HERSHEY_SIMPLEX, sc, (255, 255, 255), 2, cv2.LINE_AA)
    return img


th = P['thetas']
want = a.tilts or ([th[len(th)//3 - 1 if len(th) >= 3 else 0], th[2*len(th)//3 - 1 if len(th) >= 3 else -1], th[-1]] if th else [])
stages = [('hover (jaw open)', np.array(P['q_hover']), A.jaw_open, False, ''),
          ('at the wheel (jaw open)', q_g, A.jaw_open, False, ''),
          ('jaws closed', q_g, jaw_closed, True, 'tilt 0')]
for t in want:
    i = int(np.argmin(np.abs(np.array(th) - t)))
    s = P['states'][i]
    stages.append((f'tilt {th[i]:.0f} deg', np.array(P['q_tilts'][i]), jaw_closed, True,
                   f'up {s["rise"]*1e3:.0f} mm, foot slid {s["foot_slide"]*1e3:.0f} mm'))
views = [('hinge', 'along the hinge'), ('axle', 'along the axle'), ('top', 'top')]
rows = [[] for _ in views]
for name, q, jaw, held, sub in stages:
    for r, (img, (_, vn)) in enumerate(zip(frame(q, jaw, held, [v[0] for v in views]), views)):
        rows[r].append(label(img, f'{name}' if r == 0 else vn, sub if r == 0 else ('view: along the hinge' if False else '')))
sheet = np.vstack([np.hstack(r) for r in rows])
out = Path(a.out); out.parent.mkdir(parents=True, exist_ok=True)
cv2.imwrite(f'{out}_sheet.jpg', sheet, [cv2.IMWRITE_JPEG_QUALITY, 90])
print('[render]', f'{out}_sheet.jpg', sheet.shape)

if a.video:
    seq = [(np.array(P['q_hover']), A.jaw_open, False, 'hover')]*10
    seq += [(np.array(q), A.jaw_open, False, 'level approach') for q in P['path_down']]
    seq += [(q_g, A.jaw_open + f*(jaw_closed - A.jaw_open), False, 'closing') for f in np.linspace(0, 1, 12)]
    for t, path in zip(th, P['tilt_paths']):
        seq += [(np.array(q), jaw_closed, True, f'rise in place -> {t:.0f} deg') for q in path]
    seq += [seq[-1]]*15
    vw = cv2.VideoWriter(f'{out}.mp4', cv2.VideoWriter_fourcc(*'mp4v'), 20, (2*W, 2*H))
    for q, jaw, held, txt in seq:
        f4 = frame(q, jaw, held, ['wide', 'hinge', 'axle', 'top'])
        for img, n in zip(f4, ('overview', 'along the hinge', 'along the axle', 'top')):
            label(img, n)
        label(f4[0], 'overview', txt)
        vw.write(np.vstack([np.hstack(f4[:2]), np.hstack(f4[2:])]))
    vw.release()
    print('[render]', f'{out}.mp4', len(seq), 'frames')
