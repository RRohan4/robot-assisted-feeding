"""Draw the bowl arm's claw (model meshes at given joints) and the located wheel on a perception_server snapshot, in
both cameras: the check that a PLANNED grasp really lands on the wheel before anything moves, and that the model claw
at the MEASURED joints sits where the real claw is (camera <-> arm registration at that pose).
  python overlay.py SNAP.npz --out TAG [--q-measured] [--plan PLAN.json --keys q_hover q_grasp] [--wheel-json W]
Colours: yellow = wheel faces (located), cyan = bowl rim (profile, at the located centre), green/magenta = the claw
(fixed finger side / moving jaw) per pose, white dot = pinch TCP."""
import argparse, json, sys
from pathlib import Path
import cv2, mujoco, numpy as np
ROOT = Path.home()/'feeding'
sys.path[:0] = [str(ROOT/'src')]
from feeding import bowl_arm as BA, two_camera as tc
from feeding.rekep import wheel_tilt as WT

WHEEL_R, WHEEL_W = .024, .022


def mesh_points(kin, q, bodies=('gripper', 'moving_jaw_so101_v1'), every=3):
    """World points of the visual meshes of `bodies` at joints q (6, model rad): {body: (N, 3)}."""
    m, d = kin.model, kin._data
    kin._update(np.asarray(q, float))
    out = {}
    for g in range(m.ngeom):
        b = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, m.geom_bodyid[g])
        if b not in bodies or m.geom_type[g] != mujoco.mjtGeom.mjGEOM_MESH:
            continue
        i = m.geom_dataid[g]
        V = m.mesh_vert[m.mesh_vertadr[i]:m.mesh_vertadr[i] + m.mesh_vertnum[i]][::every]
        out.setdefault(b, []).append(V @ d.geom_xmat[g].reshape(3, 3).T + d.geom_xpos[g])
    return {b: np.vstack(v) for b, v in out.items()}


def circle(c, axis, r, n=72):
    axis = axis/np.linalg.norm(axis)
    e1 = np.cross(axis, [0, 0, 1.]); e1 /= np.linalg.norm(e1); e2 = np.cross(axis, e1)
    t = np.linspace(0, 2*np.pi, n)
    return c + r*(np.cos(t)[:, None]*e1 + np.sin(t)[:, None]*e2)


def draw(img, cam, g, kin, poses, tcp=None, rim_r=.083, rim_above=(.004,), glue=.003, scale=1):
    """poses: list of (q6, strength 0..1)."""
    pl = lambda P, col, th=1: cv2.polylines(img, [np.round(cam.project(P)[0]*scale).astype(np.int32)], False, col, th, cv2.LINE_AA)
    for s in (-1, 1):
        pl(circle(g.cen + s*WHEEL_W/2*g.u, g.u, WHEEL_R), (0, 255, 255))
    # the rim, referenced to the WHEEL (glued to it): an arc of radius rim_r whose edge is `glue` inside the wheel's
    # inner face, `ra` above the wheel centre; one colour per candidate ra (rim_above)
    for ra, col in zip(rim_above, [(255, 255, 0), (255, 128, 0), (255, 0, 255), (0, 128, 255), (255, 255, 255)]):
        c = g.cen - (WHEEL_W/2 + glue + rim_r)*g.u + ra*g.up
        t = np.deg2rad(np.linspace(-60, 60, 60))
        pl(c + rim_r*(np.cos(t)[:, None]*g.u + np.sin(t)[:, None]*g.tan), col)
    for q, k in poses:
        P = mesh_points(kin, q)
        for b, col in (('gripper', (0, 255, 0)), ('moving_jaw_so101_v1', (255, 0, 255))):
            for uv in np.round(cam.project(P[b])[0]*scale).astype(int):
                cv2.circle(img, tuple(int(x) for x in uv), 0, tuple(int(c*k) for c in col), -1)
        if tcp is not None:
            T = kin.T_base_gripper(np.asarray(q, float))
            p = T[:3, :3] @ tcp + T[:3, 3]
            cv2.circle(img, tuple(int(x) for x in np.round(cam.project(p)[0][0]*scale)), 3, (255, 255, 255), -1)
    return img


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('snap'); ap.add_argument('--out', required=True)
    ap.add_argument('--q-measured', action='store_true', help='draw the claw at the joints stored in the snapshot')
    ap.add_argument('--plan'); ap.add_argument('--keys', nargs='*', default=['q_hover', 'q_grasp'])
    ap.add_argument('--wheel-json', default='/tmp/wheel_arm.json')
    ap.add_argument('--shift', type=float, nargs=3, default=[0., 0., 0.])
    ap.add_argument('--rim-above-mm', type=float, nargs='*', default=None); ap.add_argument('--glue-mm', type=float, default=3.)
    ap.add_argument('--rim-r-mm', type=float, default=83.)
    ap.add_argument('--zoom', type=int, default=4); ap.add_argument('--half', type=int, default=70)
    a = ap.parse_args()
    z = np.load(a.snap)
    jm = BA.JointMap(offsets_deg=np.array(json.loads((BA.CALIBRATION_DIR/'realsense_bowlarm.json').read_text())['bowl_arm_joint_offsets_deg']))
    kin = BA.arm_kinematics(None, table=False)
    P = json.loads(Path(a.plan).read_text()) if a.plan else {}
    W = json.loads(Path(P.get('wheel_json', a.wheel_json)).read_text()) if not P.get('wheel') else P['wheel']
    G = dict(dict(shift=a.shift, rs_scale=.94, foot_r=.045), **P.get('geom', {}))
    g = WT.wheel_geometry(W, G['shift'], G['rs_scale'], G['foot_r'])
    poses = []
    if a.q_measured:
        q = z['q'].astype(float).copy(); q[:5] += np.deg2rad(jm.offsets); poses.append((q, 1.))
    for i, k in enumerate(a.keys if a.plan else []):
        qk = np.asarray(P[k], float)
        qk = qk[-1] if qk.ndim == 2 else qk                 # e.g. q_tilts: the last one
        poses.append((np.r_[qk[:5], P.get('jaw_open', .478)], .5 + .5*(i + 1)/len(a.keys)))
    tcp = np.asarray(P['tcp'], float) if 'tcp' in P else None
    for name, cam in zip(('realsense', 'zed'), tc.load()):
        s = a.zoom
        c = np.round(cam.project(g.cen)[0][0]).astype(int); h = a.half if name == 'realsense' else int(a.half*1.4)
        x0, y0 = max(c[0] - h, 0), max(c[1] - h, 0)
        crop = cv2.resize(z[f'{name}_bgr'][y0:c[1] + h, x0:c[0] + h], None, fx=s, fy=s, interpolation=cv2.INTER_CUBIC)

        class Shift:                                    # project into the zoomed crop
            def project(self_, X):
                uv, *rest = cam.project(X)
                return (np.atleast_2d(uv) - [x0, y0], *rest)
        raw = crop.copy()
        ra = a.rim_above_mm if a.rim_above_mm is not None else [G.get('rim_above', .004)*1e3]
        draw(crop, Shift(), g, kin, poses, tcp, rim_r=a.rim_r_mm/1e3, rim_above=[x/1e3 for x in ra], glue=a.glue_mm/1e3, scale=s)
        cv2.putText(crop, 'rim_above mm: ' + ' '.join(f'{x:+.0f}' for x in ra) + ' (cyan, blue, magenta, orange, white)', (6, 16), cv2.FONT_HERSHEY_SIMPLEX, .45, (255, 255, 255), 1, cv2.LINE_AA)
        out = ROOT/f'outputs/side_grip/{a.out}_{name}.jpg'; out.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(out), np.hstack([raw, crop]))
        print('[overlay]', out)
