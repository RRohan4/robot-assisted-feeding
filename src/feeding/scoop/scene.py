"""MuJoCo scene for scooping: SO-101 with a rigid spoon on the claw, the scanned bowl, beans, cameras.

Frames: world = robot base frame. The spoon frame equals the `gripperframe` site (fingertip): +x along the
handle out of the claw, +z the spoon's concave-side normal (in the arm's vertical plane at wrist_roll = 0),
+y lateral. Simulation stand-ins (not hardware-faithful): beans are capsules, the spoon is a paraboloid
dish of thin boxes, and the spoon keypoints come from this geometry rather than a touch test.
"""
import json
import xml.etree.ElementTree as ET
from pathlib import Path

import mujoco
import numpy as np

from ..pickup.adapters.mujoco_model import JOINT_NAMES, PROJECT_ROOT
from ..pickup.adapters.mujoco_sim import load_config as load_pickup_config, scene_xml
from .bowl import Bowl, _quat

SITE_POS = '0.012 -0.000218 -0.098127'     # gripperframe in the gripper body (so101.xml)
SITE_QUAT = '1 0 1 0'


def load_config(path=None):
    return json.loads(Path(path or PROJECT_ROOT/'config/scoop_sim.json').read_text())


def make_bowl(cfg):
    """The bowl sits on a platform of height bowl_platform (0 = on the table)."""
    return Bowl.from_json(PROJECT_ROOT/cfg['bowl_profile'], cfg['bowl_center_xy'],
                          cfg['table_top_z'] + cfg.get('bowl_platform', 0.))


class Spoon:
    """Spoon geometry and keypoints in the spoon (gripperframe site) frame."""

    def __init__(self, s):
        self.s = s
        b = np.deg2rad(s.get('mount_pitch_deg', 0.))
        # spoon frame in the gripperframe site: the neck is bent by mount_pitch towards the claw's +z
        # (x_spoon = cos b x + sin b z), i.e. a rotation of -b about the site y axis
        self.R_mount = np.array([[np.cos(b), 0, -np.sin(b)], [0, 1, 0], [np.sin(b), 0, np.cos(b)]])
        # optional roll of the whole spoon about the site x axis, applied before the bend (side-mounted spoon:
        # -90 puts the dish normal along site +y, the wrist-camera side, so the IK rolls the camera to the top)
        r = np.deg2rad(s.get('mount_roll_deg', 0.))
        if r:
            Rx = np.array([[1, 0, 0], [0, np.cos(r), -np.sin(r)], [0, np.sin(r), np.cos(r)]])
            self.R_mount = Rx @ self.R_mount
        # where the spoon frame's origin sits in the gripperframe site frame (m); 0 = at the site (sim spoon)
        self.mount_offset = np.array(s.get('mount_offset', [0., 0., 0.]), float)
        self.xc = s['neck'] + s['length']/2          # dish centre along the handle
        self.a, self.b, self.d = s['length']/2, s['width']/2, s['depth']
        self.tip = np.array([self.xc+self.a, 0, 0])
        self.bowl_center = np.array([self.xc, 0, -self.d])
        self.up_point = np.array([self.xc, 0, .05])
        self.extra_points = np.zeros((0, 3))        # claw/wrist geometry, filled in by ScoopScene
        # printed sleeve spoon (config 'outline', from make_spoon_stl.py's planner_outline): the keel under the
        # neck and dish, and the knee + sleeve around the fixed jaw, as corner points in the spoon frame (m)
        self.keel_points = self.mount_points = np.zeros((0, 3))
        o = s.get('outline')
        if o:
            self.keel_points = np.array([[x, y, z] for x, z in o['keel_bottom_XZ_mm']
                                         for y in (-o['keel_half_width_mm'], o['keel_half_width_mm'])])/1e3
            knee = [[x, y, z] for x, z in o.get('knee_corners_spoon_frame_mm', [])
                    for y in (-o['knee_half_width_mm'], o['knee_half_width_mm'])]
            # side-mounted spoon: the connector from the sleeve's side face to the neck root (hull corners, 3-D)
            knee += [list(p) for p in o.get('connector_hull_spoon_frame_mm', [])]
            bx = o['sleeve_box_site_frame_mm']
            sleeve = (np.array([[x, y, z] for x in bx['x'] for y in bx['y'] for z in bx['z']])/1e3
                      - self.mount_offset) @ self.R_mount        # site frame -> spoon frame
            self.mount_points = np.vstack([np.array(knee)/1e3, sleeve])

    def surface_z(self, x, y):
        q = ((x-self.xc)/self.a)**2 + (y/self.b)**2
        return -self.d*(1-q)

    def underside_points(self):
        """Points on the outside of the dish and the handle, for bowl clearance checks."""
        t = self.s['thickness']
        pts = []
        for sr in (0, .5, .85, 1.):
            for phi in np.linspace(0, 2*np.pi, 12, endpoint=False):
                x, y = self.xc+self.a*sr*np.cos(phi), self.b*sr*np.sin(phi)
                pts.append([x, y, self.surface_z(x, y)-t])
        for x in np.linspace(0, self.s['neck'], 3):
            pts.append([x, 0, -t])
        h = self.handle_dir
        for back in np.linspace(0, .10, 6):           # handle in the jaws, then the claw up to the wrist
            for side in (-.02, 0, .02):
                pts.append(-back*h + [0, side, 0] - [0, 0, .015*(back > .01)])
        # the keel (printed spoon only) goes after the existing points, so the sim spoon's points are unchanged
        return np.vstack([np.unique(np.round(pts, 6), axis=0), self.keel_points])

    @property
    def handle_dir(self):
        """The claw's approach axis (gripperframe x) in the spoon frame; the handle runs back along it."""
        return self.R_mount.T @ np.array([1., 0, 0])

    def geoms(self):
        """(type, pos, quat, size) for the handle and a paraboloid dish of thin boxes (inner face on the
        surface)."""
        s, t = self.s, self.s['thickness']
        h = self.handle_dir
        out = [('box', np.array([s['neck']/2, 0, -t/2]), np.array([1., 0, 0, 0]), np.array([s['neck']/2, .007, t/2])),
               ('box', -s['handle_back']/2*h - [0, 0, t/2], _quat(np.column_stack([h, [0, 1, 0], np.cross(h, [0, 1, 0])])),
                np.array([s['handle_back']/2, .007, t/2]))]
        rings = [(0., .35), (.35, .6), (.6, .82), (.82, 1.)]
        for r0, r1 in rings:
            n_az = 1 if r0 == 0 else 14
            for j in range(n_az):
                phi = 2*np.pi*j/n_az
                sm = 0 if r0 == 0 else (r0+r1)/2
                x, y = self.xc+self.a*sm*np.cos(phi), self.b*sm*np.sin(phi)
                z = self.surface_z(x, y)
                fx, fy = 2*self.d*(x-self.xc)/self.a**2, 2*self.d*y/self.b**2
                n = np.array([-fx, -fy, 1.])
                n /= np.linalg.norm(n)
                if r0 == 0:
                    R = np.eye(3)
                    half = np.array([self.a*r1, self.b*r1, t/2])
                else:
                    radial = np.array([np.cos(phi)*self.a, np.sin(phi)*self.b, 0])
                    radial = radial - (radial @ n)*n
                    radial /= np.linalg.norm(radial)
                    R = np.column_stack([radial, np.cross(n, radial), n])
                    ell = np.hypot(self.a*np.cos(phi), self.b*np.sin(phi))
                    slope = np.hypot(fx, fy)
                    half = np.array([(r1-r0)*ell/2*np.sqrt(1+slope**2)*1.1,
                                     sm*np.hypot(self.a*np.sin(phi), self.b*np.cos(phi))*np.pi/n_az*1.25, t/2])
                out.append(('box', np.array([x, y, z])-n*t/2, _quat(R), half))
        return out


def build_xml(cfg, bowl, spoon, n_beans, rng):
    pickup = load_pickup_config()
    pickup.update(width=640, height=480, table_top_z=cfg['table_top_z'])
    root = ET.fromstring(scene_xml(pickup))
    world = root.find('worldbody')
    world.remove(world.find("body[@name='breadstick']"))
    opt = root.find('option')
    opt.set('timestep', str(cfg['timestep']))
    opt.set('iterations', str(cfg['solver_iterations']))
    opt.set('impratio', '1')                     # so101 default 10 is costly with hundreds of contacts
    opt.set('solver', 'CG')                      # Newton's dense Hessian (nv ~ 6 per bean) is 100x slower here
    opt.set('jacobian', 'sparse')
    ET.SubElement(root, 'size', memory='512M')

    # spoon, rigidly on the claw (child of the gripper body; no joint)
    gripper = root.find(".//body[@name='gripper']")
    q_site = np.array([float(v) for v in SITE_QUAT.split()])
    q_site /= np.linalg.norm(q_site)
    q_body = np.zeros(4)
    mujoco.mju_mulQuat(q_body, q_site, _quat(spoon.R_mount))
    R_site = np.zeros(9)
    mujoco.mju_quat2Mat(R_site, q_site)
    sp_pos = np.array([float(v) for v in SITE_POS.split()]) + R_site.reshape(3, 3) @ spoon.mount_offset
    sp = ET.SubElement(gripper, 'body', name='spoon', pos=_s(sp_pos, 9), quat=_s(q_body))
    for i, (kind, pos, quat, size) in enumerate(spoon.geoms()):
        ET.SubElement(sp, 'geom', name=f'spoon_{i}', type=kind, pos=_s(pos), quat=_s(quat), size=_s(size),
                      rgba='0.72 0.53 0.32 1', density='700', friction=f"{spoon.s['friction']} 0.005 0.0001",
                      contype='1', conaffinity='1', condim='3')
    contact = root.find('contact')
    if contact is None:
        contact = ET.SubElement(root, 'contact')
    ET.SubElement(contact, 'exclude', body1='spoon', body2='moving_jaw_so101_v1')

    # bowl (static), optionally on a platform
    (dpos, drad, dhalf), boxes = bowl.collision_boxes()
    bw = ET.SubElement(world, 'body', name='bowl')
    plat = cfg.get('bowl_platform', 0.)
    if plat > 0:
        ET.SubElement(bw, 'geom', name='bowl_platform', type='cylinder', size=f'{bowl.rim_radius+.03} {plat/2}',
                      pos=_s([*bowl.center[:2], cfg['table_top_z']+plat/2]), rgba='0.6 0.6 0.6 1')
    ET.SubElement(bw, 'geom', name='bowl_bottom', type='cylinder', pos=_s(dpos), size=f'{drad} {dhalf}',
                  rgba='0.8 0.1 0.1 1', friction='0.4 0.005 0.0001')
    for i, (pos, quat, half) in enumerate(boxes):
        ET.SubElement(bw, 'geom', name=f'bowl_{i}', type='box', pos=_s(pos), quat=_s(quat), size=_s(half),
                      rgba='0.8 0.1 0.1 1', friction='0.4 0.005 0.0001')

    # beans, spawned on a jittered grid inside the bowl
    b = cfg['beans']
    for i, p in enumerate(_spawn_points(bowl, n_beans, b['radius'], rng)):
        k = 1 + rng.uniform(-b['size_jitter'], b['size_jitter'])
        q = rng.normal(size=4)
        body = ET.SubElement(world, 'body', name=f'bean{i}', pos=_s(p), quat=_s(q/np.linalg.norm(q)))
        ET.SubElement(body, 'freejoint')
        ET.SubElement(body, 'geom', name=f'bean{i}', type='capsule', size=f"{b['radius']*k} {b['half_length']*k}",
                      mass=str(b['mass']*k**3), rgba='0.45 0.08 0.1 1', friction=f"{b['friction']} 0.005 0.0001",
                      condim='3', group='1')

    # overhead depth camera (looks straight down at the bowl) and a side camera for videos
    dc = cfg['depth_camera']
    c = bowl.center
    ET.SubElement(world, 'camera', name='depth_cam', pos=_s(c+[0, 0, dc['height_above_rim']]),
                  xyaxes='0 -1 0 1 0 0', fovy=str(dc['fovy']))
    eye = c + np.array([.05, -.42, .25])
    zax = eye - (c+np.array([0, 0, -.02]))
    zax /= np.linalg.norm(zax)
    xax = np.cross([0, 0, 1.], zax)
    xax /= np.linalg.norm(xax)
    ET.SubElement(world, 'camera', name='side_cam', pos=_s(eye), xyaxes=_s(np.r_[xax, np.cross(zax, xax)]),
                  fovy='50')
    return ET.tostring(root, encoding='unicode')


def _spawn_points(bowl, n, radius, rng, spacing=.0115):
    c, pts = bowl.center, []
    z = bowl.z_inner(0) + radius + .002
    layer = 0
    while len(pts) < n:
        r_max = bowl.wall_radius(min(z, c[2]-.002)) - .012
        off = (layer % 2)*spacing/2
        g = np.arange(-r_max, r_max+1e-9, spacing)
        for x in g+off:
            for y in g+off:
                if np.hypot(x, y) < r_max:
                    pts.append(np.array([c[0]+x, c[1]+y, z]) + rng.uniform(-.002, .002, 3)*[1, 1, 0])
        z += spacing
        layer += 1
    pts = np.array(pts[:n])
    return pts


def _s(v, digits=6):
    return ' '.join(f'{float(x):.{digits}g}' for x in np.ravel(v))


def _box_surface(c, half, step):
    """Points on a box's surface, at most `step` apart (corners only miss a thin rim pressing on a face)."""
    ax = [np.linspace(-h, h, max(2, int(np.ceil(2*h/step)) + 1)) for h in half]
    G = np.stack(np.meshgrid(*ax, indexing='ij'), -1).reshape(-1, 3)
    return c + G[np.any(np.isclose(np.abs(G), half), axis=1)]


def claw_points(m, d, spoon_body, bodies=('gripper', 'moving_jaw_so101_v1', 'wrist', 'camera_mount'), reach=.14, step=None):
    """Corner points of the claw/wrist collision geoms, in the spoon frame (for bowl-clearance planning).
    camera_mount = the wrist camera housing: it hangs beside the claw and can clip the side rim during a deep drag."""
    p0, R0 = d.xpos[spoon_body], d.xmat[spoon_body].reshape(3, 3)
    names = {m.body(i).name for i in range(m.nbody)}
    ids = {m.body(b).id for b in bodies if b in names}
    signs = np.array([[i, j, k] for i in (-1, 1) for j in (-1, 1) for k in (-1, 1)], float)
    pts = []
    for g in range(m.ngeom):
        if m.geom_bodyid[g] not in ids or not (m.geom_contype[g] or m.geom_conaffinity[g]):
            continue
        Rg, pg, size = d.geom_xmat[g].reshape(3, 3), d.geom_xpos[g], m.geom_size[g]
        t = m.geom_type[g]
        if t == mujoco.mjtGeom.mjGEOM_BOX:
            local = signs*size if step is None else _box_surface(np.zeros(3), size[:3], step)
        elif t == mujoco.mjtGeom.mjGEOM_MESH:
            local = (m.geom_aabb[g, :3] + signs*m.geom_aabb[g, 3:] if step is None
                     else _box_surface(m.geom_aabb[g, :3], m.geom_aabb[g, 3:], step))
        elif t == mujoco.mjtGeom.mjGEOM_SPHERE:
            local = np.vstack([np.eye(3), -np.eye(3)])*size[0]
        elif t == mujoco.mjtGeom.mjGEOM_CAPSULE:
            local = np.vstack([[0, 0, size[1]+size[0]], [0, 0, -size[1]-size[0]]])
        else:
            local = np.zeros((1, 3))
        world = pg + local @ Rg.T
        pts.extend((world - p0) @ R0)
    pts = np.array(pts)
    return pts[np.linalg.norm(pts, axis=1) < reach]


class ScoopScene:
    """Model + data + ids. Beans are settled once per seed and cached (standardized reset)."""

    def __init__(self, cfg=None, seed=0, n_beans=None, cache_dir=None):
        self.cfg = cfg or load_config()
        self.bowl = make_bowl(self.cfg)
        self.spoon = Spoon(self.cfg['spoon'])
        self.n_beans = n_beans or self.cfg['beans']['n']
        self.seed = seed
        rng = np.random.default_rng(seed)
        self.xml = build_xml(self.cfg, self.bowl, self.spoon, self.n_beans, rng)
        self.model = mujoco.MjModel.from_xml_string(self.xml)
        self.data = mujoco.MjData(self.model)
        self._index()
        m = self.model
        self.set_arm(np.array(self.cfg['park_joints']))
        self.spoon.extra_points = np.vstack([claw_points(m, self.data, self.spoon_body), self.spoon.mount_points])
        # the same claw/wrist surfaces sampled <= 6 mm apart: with the bowl model's 5 mm inflation no thin rim slips between
        self.spoon.claw_dense = np.vstack([claw_points(m, self.data, self.spoon_body, step=.006), self.spoon.mount_points])
        cache = Path(cache_dir or PROJECT_ROOT/'outputs/scoop_sim/bean_cache')
        import hashlib
        key = json.dumps({k: v for k, v in self.cfg.items() if k not in ('scoop', 'depth_camera', 'park_joints')},
                         sort_keys=True)
        key = hashlib.sha1(key.encode()).hexdigest()[:10]
        f = cache/f'settled_n{self.n_beans}_seed{seed}_{key}.npy'
        if f.exists():
            self.data.qpos[:] = np.load(f)
            self.data.qvel[:] = 0
            mujoco.mj_forward(m, self.data)
        else:
            self.settle(self.cfg['beans']['settle_seconds'])
            cache.mkdir(parents=True, exist_ok=True)
            np.save(f, self.data.qpos.copy())
        self.data.time = 0.
        self.initial_qpos = self.data.qpos.copy()

    def _index(self):
        m = self.model
        self.arm_qadr = np.array([m.jnt_qposadr[m.joint(n).id] for n in JOINT_NAMES])
        self.arm_dofadr = np.array([m.jnt_dofadr[m.joint(n).id] for n in JOINT_NAMES])
        self.act = np.array([m.actuator(n).id for n in JOINT_NAMES])
        self.bean_bodies = np.array([m.body(f'bean{i}').id for i in range(self.n_beans)])
        self.bean_geoms = np.array([m.geom(f'bean{i}').id for i in range(self.n_beans)])
        # -1 for a frozen (static) bean, see reduced()
        self.bean_qadr = np.array([m.jnt_qposadr[m.body_jntadr[b]] if m.body_jntadr[b] >= 0 else -1
                                   for b in self.bean_bodies])
        self.bean_dofadr = np.array([m.jnt_dofadr[m.body_jntadr[b]] if m.body_jntadr[b] >= 0 else -1
                                     for b in self.bean_bodies])
        self.bean_mass = m.body_mass[self.bean_bodies].copy()
        self.spoon_body = m.body('spoon').id
        self.bowl_body = m.body('bowl').id
        self.site = m.site('gripperframe').id
        self.geom_is_bean = np.zeros(m.ngeom, bool)
        self.geom_is_bean[self.bean_geoms] = True

    def reduced(self, active, state=None):
        """A scene built from this (full) scene in which only beans[active] are free bodies; the others become
        static geoms frozen where they are. They still collide with the spoon and the free beans and still
        render, but add no DoF, and static-static pairs (frozen beans, bowl) are never collision-checked, so
        the per-step cost falls roughly in proportion to the free-bean count.
        State (time, arm, controls, bean poses, free-bean velocities) is copied from `state` (default: this
        scene), which may itself be a reduced scene, so a trial can switch between active sets mid-run."""
        src = state or self
        sd = src.data
        pos, quat = sd.xpos[src.bean_bodies], sd.xquat[src.bean_bodies]
        active = np.asarray(active, bool)
        root = ET.fromstring(self.xml)
        world = root.find('worldbody')
        for i in np.flatnonzero(~active):
            body = world.find(f"body[@name='bean{i}']")
            body.remove(body.find('freejoint'))
            body.set('pos', _s(pos[i], 12))
            body.set('quat', _s(quat[i], 12))
        new = object.__new__(ScoopScene)
        new.cfg, new.bowl, new.spoon, new.n_beans, new.seed = self.cfg, self.bowl, self.spoon, self.n_beans, self.seed
        new.xml = self.xml                     # always rebuild from the full scene
        new.model = mujoco.MjModel.from_xml_string(ET.tostring(root, encoding='unicode'))
        new.data = d = mujoco.MjData(new.model)
        new._index()
        d.time = sd.time
        d.qpos[new.arm_qadr] = sd.qpos[src.arm_qadr]
        d.qvel[new.arm_dofadr] = sd.qvel[src.arm_dofadr]
        d.ctrl[new.act] = sd.ctrl[src.act]
        for i in np.flatnonzero(active):
            a = new.bean_qadr[i]
            d.qpos[a:a+3], d.qpos[a+3:a+7] = pos[i], quat[i]
            if src.bean_qadr[i] >= 0:
                d.qvel[new.bean_dofadr[i]:new.bean_dofadr[i]+6] = sd.qvel[src.bean_dofadr[i]:src.bean_dofadr[i]+6]
        mujoco.mj_forward(new.model, d)
        new.initial_qpos = d.qpos.copy()
        new.n_free = int(active.sum())
        return new

    def set_arm(self, q5, jaw=None):
        jaw = self.cfg['closed_jaw'] if jaw is None else jaw
        q = np.r_[q5[:5], jaw]
        self.data.qpos[self.arm_qadr] = q
        self.data.qvel[self.arm_dofadr] = 0
        self.data.ctrl[self.act] = q
        mujoco.mj_forward(self.model, self.data)

    def settle(self, seconds):
        for _ in range(int(seconds/self.model.opt.timestep)):
            mujoco.mj_step(self.model, self.data)
        # beans resting: zero residual velocity so every trial starts from rest
        self.data.qvel[:] = 0
        mujoco.mj_forward(self.model, self.data)

    def reset(self):
        self.data.qpos[:] = self.initial_qpos
        self.data.qvel[:] = 0
        self.data.time = 0.
        self.set_arm(np.array(self.cfg['park_joints']))

    def bean_positions(self):
        return self.data.xpos[self.bean_bodies].copy()

    def bean_speeds(self):
        """Linear speed of each bean (0 for frozen ones)."""
        v = np.zeros(self.n_beans)
        f = self.bean_dofadr >= 0
        idx = self.bean_dofadr[f][:, None] + np.arange(3)
        v[f] = np.linalg.norm(self.data.qvel[idx], axis=1)
        return v

    def spoon_pose(self):
        """World pose of the spoon frame (the spoon body)."""
        return self.data.xpos[self.spoon_body].copy(), self.data.xmat[self.spoon_body].reshape(3, 3).copy()

    def contact_forces(self):
        """Total contact normal force on the spoon from beans and from the bowl (N), and on any arm body from
        the bowl."""
        m, d = self.model, self.data
        f6 = np.zeros(6)
        spoon_beans = spoon_bowl = arm_bowl = 0.
        for i in range(d.ncon):
            con = d.contact[i]
            b1, b2 = m.geom_bodyid[con.geom1], m.geom_bodyid[con.geom2]
            pair = {b1, b2}
            if self.bowl_body in pair:
                other = b2 if b1 == self.bowl_body else b1
                if other == self.spoon_body:
                    mujoco.mj_contactForce(m, d, i, f6)
                    spoon_bowl += abs(f6[0])
                elif not self.geom_is_bean[con.geom1] and not self.geom_is_bean[con.geom2] and other != 0:
                    mujoco.mj_contactForce(m, d, i, f6)
                    arm_bowl += abs(f6[0])
            elif self.spoon_body in pair and (self.geom_is_bean[con.geom1] or self.geom_is_bean[con.geom2]):
                mujoco.mj_contactForce(m, d, i, f6)
                spoon_beans += abs(f6[0])
        return spoon_beans, spoon_bowl, arm_bowl
