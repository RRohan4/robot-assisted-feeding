"""Bimanual tilt, experiment 2: can a second SO-101 hold the bowl at the tilt from experiment 1? (CPU, kinematics +
statics; run on Macchiato in ~/bimanual_tilt.)

Two-arm model: the scene's SO-101 (scooper, base at the origin facing +x, bowl at x = 0.30 m) plus a second copy attached
with MjSpec at a candidate base pose (prefix b_). The second arm's spoon and wrist camera are removed. A printed
hook/paddle is a 45 mm capsule ending at the gripperframe site (the fingertip, same reach as the follower's claw).

Mechanisms (contact points in the flat-bowl frame, then carried by the tilt R(theta), t(theta) of bt.tilt_tf):
  hookL / hookH   leader arm lifts a rim tab on the HIGH side (r = outer rim + 5 mm, 2 mm under the rim top). Tool axis must point
         under the tab. hookH = straight paddle: tool axis horizontal-ish pointing in from outside (cos >= 0.5), face
         (site +-z) within 35 deg of the bowl's up axis. hookL = L-hook: shaft (site x) down the outside within 45 deg of
         vertical, toe (site +z) pointing in under the tab (cos >= 0.5); lifting face normal = up the shaft. Force on the tool: straight down, F = g*(m_bowl*x_bowl + m_beans*x_beans)/x_c
         (moments about the hinge; x = horizontal lever arm from the hinge).
  press  leader arm pushes the LOW-side rim top down with a paddle (the bowl pivots on its low foot because the rim is
         outside the foot radius). Tool axis pointing down (cos >= 0.5 with -up), paddle face within 35 deg of up.
  grip   follower with its gripper pinching the high-side rim wall (jaws straddle the wall, rigid grasp: the grasp frame
         must rotate with the bowl -> full 6-D IK; position < 3 mm and orientation < 5 deg).
Torque: tau = qfrc_bias(q) - J^T f_ext at the contact point, arm at rest. Limits: follower 2.94 N m on every joint
(sim forcerange); leader scaled by gear ratio / 345: pan 191, lift 345, elbow 191, wrist flex 147, wrist roll 147.

  python -u reach.py run      -> out/reach.jsonl (+ clearance to the scooper's planned scrape paths if out/lib_scrape.pkl)
"""
import json, os, sys, time
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import bt                                                  # noqa: E402
T, on = bt.T, bt.on
OUT = bt.OUT
G_ACC = 9.81
LIM_F = np.full(5, 2.94)
LIM_L = 2.94*np.array([191, 345, 191, 147, 147])/345.
M_BOWL = dict(sim=None, ceramic=.312, heavy=.500)          # sim: read from the model (box geoms at density 1000)
M_BEANS = .075                                             # 150 beans x 0.5 g, at the tilted floor centre (conservative)
THETA_T = [10., 15., 20., 25.]
TAB = .005
TOE_COS = .5                                               # hookL toe direction vs radial-inward
HOOK_DZ = -.002                                            # hook contact height below the rim top
STEP = 2.5


def placements():
    P = []
    for D in (.20, .25, .30):
        P.append((f'side+{D:.2f}', (.30, D), -90.))
        P.append((f'side-{D:.2f}', (.30, -D), 90.))
        P.append((f'across{D:.2f}', (.30 + D, 0.), 180.))
    for Y in (.15, .20, .25):
        P.append((f'sbs+{Y:.2f}', (0., Y), 0.))
        P.append((f'sbs-{Y:.2f}', (0., -Y), 0.))
    return P


def build(base_xy, yaw):
    import mujoco
    sc, cfg, _ = on.make_scene(T.DES, .30, 1)
    sp = mujoco.MjSpec.from_string(sc.xml)
    s2 = mujoco.MjSpec.from_string(sc.xml)
    for nm in ('spoon', 'camera_mount'):
        s2.delete(s2.body(nm))
    g = s2.body('gripper')
    site = s2.site('gripperframe')
    from scipy.spatial.transform import Rotation
    q = np.array(site.quat, float); q /= np.linalg.norm(q)
    Rs = Rotation.from_quat([q[1], q[2], q[3], q[0]]).as_matrix()
    p0 = np.array(site.pos, float)
    a = Rs[:, 0]
    g.add_geom(name='hook', type=mujoco.mjtGeom.mjGEOM_CAPSULE, fromto=np.r_[p0 - .045*a, p0 - .006*a].tolist(),
               size=[.006, 0, 0], rgba=[.2, .6, .2, 1], mass=.02)
    fr = sp.worldbody.add_frame(pos=[base_xy[0], base_xy[1], 0.], quat=[np.cos(np.deg2rad(yaw)/2), 0, 0, np.sin(np.deg2rad(yaw)/2)])
    fr.attach_body(s2.body('base'), 'b_', '')
    m = sp.compile()
    d = mujoco.MjData(m)
    m.body_mass[m.body('spoon').id] = m.body_mass[m.body('spoon').id]     # scooper unchanged
    J = SimpleArm(m, d, sc)
    return J


class SimpleArm:
    def __init__(self, m, d, sc):
        import mujoco
        self.m, self.d, self.sc = m, d, sc
        self.jn = ['shoulder_pan', 'shoulder_lift', 'elbow_flex', 'wrist_flex', 'wrist_roll']
        self.q1 = np.array([m.jnt_qposadr[m.joint(n).id] for n in self.jn])
        self.q2 = np.array([m.jnt_qposadr[m.joint('b_' + n).id] for n in self.jn])
        self.v2 = np.array([m.jnt_dofadr[m.joint('b_' + n).id] for n in self.jn])
        self.jaw1 = m.jnt_qposadr[m.joint('gripper').id]
        self.jaw2 = m.jnt_qposadr[m.joint('b_gripper').id]
        self.lo = np.array([m.jnt_range[m.joint('b_' + n).id][0] for n in self.jn]) + .02
        self.hi = np.array([m.jnt_range[m.joint('b_' + n).id][1] for n in self.jn]) - .02
        self.site = m.site('b_gripperframe').id
        self.gbody = m.body('b_gripper').id
        self.bowl = m.body('bowl').id
        bodies = {m.body(i).name: i for i in range(m.nbody)}
        self.g_arm2 = [g for g in range(m.ngeom) if m.body(m.geom_bodyid[g]).name.startswith('b_')
                       and (m.geom_contype[g] or m.geom_conaffinity[g])]
        names1 = ('shoulder', 'upper_arm', 'lower_arm', 'wrist', 'gripper', 'camera_mount', 'moving_jaw_so101_v1', 'spoon')
        self.g_arm1 = [g for g in range(m.ngeom) if m.body(m.geom_bodyid[g]).name in names1
                       and (m.geom_contype[g] or m.geom_conaffinity[g])]
        self.g_bowl = [g for g in range(m.ngeom) if m.geom_bodyid[g] == self.bowl]
        self.g_arm2_body = [g for g in self.g_arm2 if m.body(m.geom_bodyid[g]).name in
                            ('b_shoulder', 'b_upper_arm', 'b_lower_arm', 'b_wrist')]
        self.d.qpos[self.q1] = sc.cfg['park_joints'][:5]

    def set_bowl(self, R, t):
        import mujoco
        self.m.body_pos[self.bowl] = t
        self.m.body_quat[self.bowl] = bt.quat_of(R)

    def fk(self, q):
        import mujoco
        self.d.qpos[self.q2] = q
        mujoco.mj_kinematics(self.m, self.d)
        return self.d.site_xpos[self.site].copy(), self.d.site_xmat[self.site].reshape(3, 3).copy()

    def jaw_dir(self):
        """Direction (site frame) in which the moving jaw closes: displacement of the jaw body's geom centres from
        open to closed."""
        import mujoco
        q = np.zeros(5)
        out = []
        for jaw in (1.2, 0.):
            self.d.qpos[self.jaw2] = jaw
            self.fk(q)
            jb = self.m.body('b_moving_jaw_so101_v1').id
            gs = [g for g in range(self.m.ngeom) if self.m.geom_bodyid[g] == jb]
            c = np.mean([self.d.geom_xpos[g] for g in gs], 0)
            out.append(self.d.site_xmat[self.site].reshape(3, 3).T @ (c - self.d.site_xpos[self.site]))
        v = out[1] - out[0]
        return v/np.linalg.norm(v)

    def torques(self, q, f_ext, point):
        import mujoco
        self.d.qpos[self.q2] = q
        self.d.qvel[:] = 0
        mujoco.mj_forward(self.m, self.d)
        jp = np.zeros((3, self.m.nv))
        mujoco.mj_jac(self.m, self.d, jp, None, point, self.gbody)
        return self.d.qfrc_bias[self.v2] - jp[:, self.v2].T @ f_ext

    def min_dist(self, ga, gb, cap=.06):
        import mujoco
        best = cap
        ft = np.zeros(6)
        for a in ga:
            for b in gb:
                lb = np.linalg.norm(self.d.geom_xpos[a] - self.d.geom_xpos[b]) - self.m.geom_rbound[a] - self.m.geom_rbound[b]
                if lb > best:
                    continue
                dd = mujoco.mj_geomDistance(self.m, self.d, a, b, cap, ft)
                best = min(best, dd)
        return best


def contact(mech, d2, R, t):
    """Contact point and frame vectors (world) for mechanism on the tilted bowl (low-side direction d2)."""
    b = T.geo()['bowl']
    c0 = b.center
    d = np.r_[d2, 0.]
    up = R @ np.array([0, 0, 1.])
    if mech.startswith('hook'):
        p = c0 + (b.rim_radius + b.wall + TAB)*(-d) + [0, 0, HOOK_DZ]
        inward = d
    elif mech == 'press':
        p = c0 + (b.rim_radius + b.wall/2)*d
        inward = -d
    else:
        p = c0 + (b.rim_radius + b.wall/2)*(-d) + [0, 0, -.008]
        inward = d
    return R @ p + t, R @ inward, up


def lift_force(mech, R, t, d2, p, m_bowl):
    """Vertical contact force magnitude needed to hold the bowl at this tilt (moments about the hinge line)."""
    b = T.geo()['bowl']
    tz = bt.table_z()
    d = np.r_[d2, 0.]
    hinge = np.r_[b.center[:2] + bt.RF*d2, tz]
    com_b = R @ np.r_[b.center[:2], tz + .0279] + t
    com_beans = R @ np.r_[b.center[:2], b.center[2] + b.inner_rh[0, 1]] + t
    lev = lambda x: float((x - hinge) @ (-d))
    mom = G_ACC*(m_bowl*lev(com_b) + M_BEANS*lev(com_beans))
    lc = lev(p)
    return mom/lc if mech != 'press' else mom/(-lc)


def residual_fn(A, mech, p, inward, up, Rg=None, jd=None):
    def res(q):
        x, Rx = A.fk(q)
        r = list(x - p)
        a = Rx[:, 0]
        if mech == 'grip':
            from scipy.spatial.transform import Rotation
            e = Rotation.from_matrix(Rg @ Rx.T).as_rotvec()
            r += list(.05*e)
        else:
            if mech == 'hookH':          # straight paddle under the tab: shaft points in from outside, face +-z up
                ah = a[:2]/max(np.linalg.norm(a[:2]), 1e-9)
                c1 = max(0., .5 - ah @ inward[:2]/max(np.linalg.norm(inward[:2]), 1e-9)) if np.linalg.norm(a[:2]) > .05 else 0.
                c2 = max(0., np.cos(np.deg2rad(35.)) - abs(Rx[:, 2] @ up))
            elif mech == 'hookL':        # L-hook: shaft (x) down the outside within 45 deg, toe (+z) under the tab
                c1 = max(0., np.cos(np.deg2rad(45.)) - a @ (-up))
                zh = Rx[:2, 2]
                c2 = max(0., TOE_COS - zh @ inward[:2]/max(np.linalg.norm(zh), 1e-9)/max(np.linalg.norm(inward[:2]), 1e-9)) if np.linalg.norm(zh) > .1 else .5
            else:                        # press: paddle pushes along the tool axis, within 60 deg of straight down
                c1 = max(0., .5 - a @ (-up))
                c2 = 0.
            r += [.02*c1/.1, .02*c2/.1]
        return np.array(r)
    return res


def solve(A, res, seeds):
    from scipy.optimize import least_squares
    best = None
    for s in seeds:
        r = least_squares(res, np.clip(s, A.lo, A.hi), bounds=(A.lo, A.hi), max_nfev=200)
        if best is None or r.cost < best.cost:
            best = r
        if np.linalg.norm(best.fun[:3]) < 1e-3 and np.abs(best.fun[3:]).max() < 2e-3:
            break
    return best


def ok_sol(mech, r):
    if r is None:
        return False
    pe = np.linalg.norm(r.fun[:3])
    if mech == 'grip':
        return pe < .003 and np.linalg.norm(r.fun[3:])/.05 < np.deg2rad(5.)
    return pe < .002 and np.abs(r.fun[3:]).max() < .002


def grip_frames(A, d2, inward, up):
    """Candidate grasp frames at theta = 0: tool x down the rim wall, tilted 0/30/60 deg toward the outside, jaws
    closing radially (either sign)."""
    jd = A.jaw_dir()
    out = []
    radial = -np.r_[d2, 0.]            # outward at the high side
    tang = np.cross([0, 0, 1.], radial)
    for beta in (0., 30., 60.):
        b_ = np.deg2rad(beta)
        x = -np.cos(b_)*np.array([0, 0, 1.]) + np.sin(b_)*radial       # pointing down, tipped outward
        x /= np.linalg.norm(x)
        for sgn in (1., -1.):
            jw = sgn*(radial - (radial @ x)*x); jw /= np.linalg.norm(jw)
            # site frame axes: x = approach, jaw closing direction jd (site coords) must map to jw
            jd_perp = jd - jd[0]*np.array([1., 0, 0]); jd_perp /= np.linalg.norm(jd_perp)
            Sb = np.column_stack([[1., 0, 0], jd_perp, np.cross([1., 0, 0], jd_perp)])     # site-frame basis
            Wb = np.column_stack([x, jw, np.cross(x, jw)])                                 # its world image
            Rsite = Wb @ Sb.T                    # columns = world directions of the site axes
            out.append((beta, sgn, Rsite))
    return out


def seeds_for(A, p, base_xy, yaw):
    v = p[:2] - np.asarray(base_xy)
    pan = np.arctan2(v[1], v[0]) - np.deg2rad(yaw)
    pan = (pan + np.pi) % (2*np.pi) - np.pi
    S = []
    for g in ([0., 0., 0., 1.2, 0.], [0., -.5, .5, 1.2, 0.], [0., .3, -.3, 1.4, 0.], [0., -.8, 1., .8, 0.],
              [0., 0., .8, 0., 1.5], [0., -.3, 1.2, -.5, -1.5], [0., .5, 0., 1.5, 1.5], [0., -1., 1.5, .5, 0.]):
        S.append(np.r_[pan, g[1:]])
    return S


def run_case(A, pname, base_xy, yaw, mech, dname, phi, thetas, lib):
    d2 = np.array([np.cos(np.deg2rad(phi)), np.sin(np.deg2rad(phi))])
    lim = LIM_F if mech == 'grip' else LIM_L
    rows = []
    q_prev = None
    th_ok = 0.
    path = []
    Rg = None
    grips = None
    for th in np.arange(0., max(thetas) + 1e-6, STEP):
        R, t = bt.tilt_tf(th, phi)
        A.set_bowl(R, t)
        p, inward, up = contact(mech, d2, R, t)
        if mech == 'grip':
            if grips is None:
                cands = []
                for beta, sgn, Rs0 in grip_frames(A, d2, inward, up):
                    r = solve(A, residual_fn(A, mech, p, inward, up, Rs0), seeds_for(A, p, base_xy, yaw))
                    if ok_sol(mech, r):
                        cands.append((r.cost, beta, sgn, Rs0, r.x))
                if not cands:
                    break
                c = min(cands, key=lambda z: z[0])
                Rg0, q_prev = c[3], c[4]
                grips = dict(beta=c[1], sgn=c[2])
            Rg = R @ Rg0
        res = residual_fn(A, mech, p, inward, up, Rg)
        seeds = ([q_prev] if q_prev is not None else []) + seeds_for(A, p, base_xy, yaw)
        r = solve(A, res, seeds)
        if not ok_sol(mech, r):
            break
        q_prev = r.x
        th_ok = th
        x, Rx = A.fk(r.x)
        F = 0. if th == 0 else None
        path.append((th, r.x.copy(), p, R, t))
    for th_t in thetas:
        reached = th_ok + 1e-6 >= th_t
        row = dict(placement=pname, base=list(base_xy), yaw=yaw, mech=mech, dir=dname, theta=th_t, reached=bool(reached),
                   theta_max=float(th_ok), grip=grips)
        if reached:
            seg = [z for z in path if z[0] <= th_t + 1e-6]
            for mb_name, mb in M_BOWL.items():
                mbv = mb if mb is not None else float(A.m.body_mass[A.bowl])
                worst = np.zeros(5)
                Fmax = 0.
                for th, q, p, R, t in seg:
                    if th == 0:
                        continue
                    F = lift_force(mech, R, t, d2, p, mbv)
                    Fmax = max(Fmax, F)
                    f_ext = np.array([0, 0, -F]) if mech != 'press' else np.array([0, 0, F])
                    tau = A.torques(q, f_ext, p)
                    worst = np.maximum(worst, np.abs(tau))
                row[f'F_{mb_name}'] = round(Fmax, 2)
                row[f'tau_{mb_name}'] = np.round(worst, 3).tolist()
                row[f'frac_{mb_name}'] = np.round(worst/lim, 3).tolist()
                row[f'margin_{mb_name}'] = round(float(1 - (worst/lim).max()), 3)
            row['m_bowl_sim'] = float(A.m.body_mass[A.bowl])
            th, q, p, R, t = seg[-1]
            A.set_bowl(R, t)
            A.fk(q)
            row['q_hold'] = np.round(q, 3).tolist()
            row['arm_bowl_mm'] = round(A.min_dist(A.g_arm2_body, A.g_bowl)*1e3, 1)
            # clearance to the scooper's planned scrape paths in this tilt state (all feasible library entries)
            key = 'flat' if th_t == 0 else f'{dname}{th_t:.0f}'
            if lib and key in lib:
                dmin, per = [], []
                ents = list(lib[key].items())
                for c, pl in ents[::max(1, len(ents)//25)]:
                    dm = .06
                    for qq in pl['Q'][::3]:
                        A.d.qpos[A.q1] = qq[:5]
                        A.fk(q)
                        dm = min(dm, A.min_dist(A.g_arm1, A.g_arm2))
                    per.append(dm)
                row['clear_scoop_mm_min'] = round(min(per)*1e3, 1)
                row['clear_scoop_mm_med'] = round(float(np.median(per))*1e3, 1)
                row['clear_scoop_frac_ok'] = round(float(np.mean(np.array(per) > .01)), 2)
                row['clear_n_entries'] = len(per)
                A.d.qpos[A.q1] = A.sc.cfg['park_joints'][:5]
        rows.append(row)
    return rows


def motion_check(A, base_xy, yaw, mech, dname, phi):
    """Which bowl motions the arm can drive from the theta=0 hold: instantaneous twist feasibility of the contact
    frame. hook/press: only the contact point's velocity matters (3-D) -> any direction is producible if J_p has
    rank 3, but the contact is unilateral (hook: pull up/outward; press: push down) and tangential drags rely on
    friction. grip: the 6-D twist of a rigid grasp; residual of the least-squares joint velocity."""
    import mujoco
    d2 = np.array([np.cos(np.deg2rad(phi)), np.sin(np.deg2rad(phi))])
    R, t = bt.tilt_tf(0., phi)
    A.set_bowl(R, t)
    p, inward, up = contact(mech, d2, R, t)
    Rs0 = None
    if mech == 'grip':
        cands = [c for c in grip_frames(A, d2, inward, up)]
        best = None
        for beta, sgn, Rs in cands:
            r = solve(A, residual_fn(A, mech, p, inward, up, Rs), seeds_for(A, p, base_xy, yaw))
            if ok_sol(mech, r) and (best is None or r.cost < best[0].cost):
                best = (r, Rs)
        if best is None:
            return None
        r = best[0]
    else:
        r = solve(A, residual_fn(A, mech, p, inward, up), seeds_for(A, p, base_xy, yaw))
        if not ok_sol(mech, r):
            return None
    A.fk(r.x)
    mujoco.mj_forward(A.m, A.d)
    jp, jr = np.zeros((3, A.m.nv)), np.zeros((3, A.m.nv))
    mujoco.mj_jac(A.m, A.d, jp, jr, p, A.gbody)
    Jp, Jr = jp[:, A.v2], jr[:, A.v2]
    b = T.geo()['bowl']
    c = R @ b.center + t
    out = {}
    motions = {'drag x': (np.zeros(3), np.array([1., 0, 0])), 'drag y': (np.zeros(3), np.array([0, 1., 0])),
               'lift z': (np.zeros(3), np.array([0, 0, 1.])), 'spin (yaw about bowl axis)': (np.array([0, 0, 1.]), None)}
    for dn, ph in bt.DIRS.items():
        dd = np.r_[np.cos(np.deg2rad(ph)), np.sin(np.deg2rad(ph)), 0.]
        motions[f'tilt {dn}'] = (np.cross([0, 0, 1.], dd), ('hinge', dd))
    for name, (w, v) in motions.items():
        if isinstance(v, tuple):
            h = np.r_[b.center[:2] + bt.RF*v[1][:2], bt.table_z()]
            vel = np.cross(w, p - h)
        elif v is None:
            vel = np.cross(w, p - c)
        else:
            vel = v
        if mech == 'grip':
            J = np.vstack([Jp, .05*Jr])
            V = np.r_[vel, .05*w]
        else:
            J, V = Jp, vel
        qd = np.linalg.lstsq(J, V, rcond=None)[0]
        out[name] = round(float(np.linalg.norm(J @ qd - V)/max(np.linalg.norm(V), 1e-9)), 3)
    return out


def cmd_run():
    import pickle
    lf = OUT/'lib_scrape.pkl'
    lib = pickle.loads(lf.read_bytes()) if lf.exists() else None
    out = OUT/'reach.jsonl'
    done = set()
    if out.exists():
        for l in out.read_text().splitlines():
            r = json.loads(l)
            done.add((r['placement'], r['mech'], r['dir']))
    sel = os.environ.get('REACH_PLACE')
    for pname, bxy, yaw in placements():
        if sel and pname not in sel.split(','):
            continue
        A = build(bxy, yaw)
        t0 = time.time()
        for mech in ('hookL', 'hookH', 'press', 'grip'):
            for dname, phi in bt.DIRS.items():
                if (pname, mech, dname) in done:
                    continue
                rows = run_case(A, pname, bxy, yaw, mech, dname, phi, THETA_T, lib)
                mc = motion_check(A, bxy, yaw, mech, dname, phi)
                for r in rows:
                    r['motion_resid'] = mc
                with out.open('a') as fh:
                    fh.writelines(json.dumps(r) + '\n' for r in rows)
                print(f"{pname} {mech} {dname}: theta max {rows[0]['theta_max']:.1f}; " +
                      ', '.join(f"{r['theta']:.0f}: m {r.get('margin_ceramic')} cl {r.get('clear_scoop_mm_min')}" for r in rows),
                      flush=True)
        print(f'[{time.strftime("%H:%M")}] placement {pname} done in {time.time()-t0:.0f} s', flush=True)
    print('REACH_DONE', flush=True)


if __name__ == '__main__':
    {'run': cmd_run}[sys.argv[1]]()
