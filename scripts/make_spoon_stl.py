#!/usr/bin/env python3
"""Printable SO-101 scoop spoon: the simulated spoon (config/scoop_sim.json -> spoon) on a sleeve that slides over
the claw's FIXED jaw, so it seats the same way every time. Level-set (implicit) model + marching cubes -> STL.

Frames (mm). Spoon frame = sim spoon frame: origin at the `gripperframe` site, +X along the neck, +Z = concave side
of the dish, Y lateral. Site frame: x = claw approach axis, z = towards the moving jaw. The neck is pitched
`mount_pitch_deg` (b) from the site x axis towards +z:  x = cos b X - sin b Z,  z = sin b X + cos b Z.

Measured from sim/vendor/robotstudio_so101 (meshes placed by so101.xml; the JAW table below):
  * the site is NOT on a jaw: it floats 19.9 mm above the fixed jaw's clamping face (towards the moving jaw) and
    6.3 mm behind the fixed jaw's tip; at gripper q = 0 it is at the moving jaw's tip.
  * the fixed jaw finger is a wedge that grows backwards in every direction (width, outer face 20 deg, stepped
    inner face), so a pocket can slide on from the front and stop on the tip.
  * the moving jaw swings about a hinge at (x, z) = (-74.7, 8.2) with radius 82.8 mm. A neck rooted at the site
    would sit in that swing, so the neck starts ~15 mm out and is carried by a knee that stays outside the swing.

Part = sleeve (pocket = jaw + clearance, pad on top for the moving jaw, zip-tie slots in side bosses, flat rear face)
     + knee (gusset from the sleeve nose up to the neck; its back face is a 45 deg chamfer outside the jaw swing)
     + neck (T section: flange 14->10 mm wide x `thickness`, rib on the concave side that ends in a 45 deg fade
       sitting on the back rim, above the rim plane)
     + dish (inner surface exactly the sim paraboloid, wall `thickness` vertical; on the leading third the outer
       surface closes onto the rim -> thin leading edge). --lip adds an optional back-rim lip (off by default).
Nothing beyond the knee is below the sim underside or wider than the dish; the sleeve and knee outline is written
to the JSON report (planner_outline) for the planner's claw points.
Print orientation: ON ITS SIDE (lateral axis vertical), so bending loads run along the layers; the first, upright
print cracked at the neck-to-dish joint. *_print.stl is already oriented; needs supports outside the pocket.

--side-mount (sim: outputs/scoop_real_check/analysis/bo_design.py Geometry, roll -90): same sleeve, the claw is rolled
-90 deg so the dish sits under the fixed jaw, dish normal ~ site +y. Spoon frame -> site: R = Rx(roll) @ rot(bend),
origin at site (0, -drop, z0). The knee is replaced by a solid convex-hull connector from the front of the sleeve's
-y side face (site x in --conn-x) to the neck root, clipped to the -y side of that face over the sleeve; neck end /
keel / dish are the v2 ones shifted along X by (v2 neck - neck), exactly as in the sim. The STL is in the new spoon
frame (origin at the neck root). e.g.  --side-mount --drop 10 --z0 -21.5 --bend 20 --neck 0.031 Run with the repo venv (.venv/bin/python): numpy, scipy, scikit-image, matplotlib;
mujoco for the claw checks and previews (skip with --no-measure).
"""
import argparse
import functools
import json
import struct
import sys
from pathlib import Path

import numpy as np
from skimage.measure import marching_cubes

ROOT = Path(__file__).resolve().parents[1]

# Fixed jaw finger in the site frame (mm), measured from wrist_roll_follower_so101_v1.stl as placed by so101.xml.
# Replace with caliper numbers if the real jaw differs. Station tables: linear interpolation is >= the mesh to 0.06 mm.
JAW = dict(
    tip_x=6.3,                  # foremost point of the fixed jaw (site x)
    top_z=-19.9,                # clamping (inner) face of the front step, x in [-2.5, 6.2]; steps down further back
    x=[6.3, 6.25, 6.0, 5.5, 5.0, 4.5, 4.0, 3.0, 2.0, 1.0, 0., -2., -4., -6., -8., -10., -13., -16., -20., -25., -30.,
       -35., -40., -45.],
    zbot=[-23.3, -23.33, -24.1, -24.83, -25.27, -25.55, -25.74, -26.1, -26.46, -26.83, -27.19, -27.92, -28.65, -29.38,
          -30.1, -30.83, -31.92, -33.02, -34.47, -36.29, -38.11, -39.93, -41.75, -43.57],     # outer (convex-side) face
    hw=[0.0, 0.46, 1.26, 2.07, 2.6, 3.01, 3.36, 3.91, 4.35, 4.72, 5.03, 5.54, 5.95, 6.29, 6.56, 6.81, 7.12, 7.37, 7.68,
        8.03, 8.39, 8.82, 9.29, 10.02],                                                          # half width (y)
    hinge=(-74.73, 8.2),        # moving-jaw hinge (site x, z); axis along y
    jaw_r=82.8,                 # farthest point of the moving jaw from its hinge
    mj_hw=8.2,                  # moving jaw half width (|site y|) in front of x = -30 (mesh: y in [-8.0, 8.2])
)


def _mx(fs):
    return functools.reduce(np.maximum, fs)


def _mn(fs):
    return functools.reduce(np.minimum, fs)


def _interp(x, xs, vs):
    xs, vs = np.asarray(xs, float), np.asarray(vs, float)
    return np.interp(x, xs[::-1], vs[::-1])


def build(s, bend_deg, p):
    """Returns (level_set(X, Y, Z) -> <=0 inside, info). Works on broadcastable arrays or point lists (mm)."""
    J = JAW
    neck, L, W, D = s['neck']*1e3, s['length']*1e3, s['width']*1e3, s['depth']*1e3
    t = s['thickness']*1e3
    a, b, xc = L/2, W/2, neck + L/2
    cb, sb = np.cos(np.deg2rad(bend_deg)), np.sin(np.deg2rad(bend_deg))
    c, cs = p.clear, p.clear if p.clear_side is None else p.clear_side
    tip, top = J['tip_x'], J['top_z']
    pad0 = top + p.pad                                   # pad top at x = 0 (site z)
    pad = lambda x: pad0 - p.pad_slope*x                 # tilted to match the moving jaw's underside at contact
    zb = lambda x: _interp(x, J['x'], J['zbot'])
    hw = lambda x: _interp(x, J['x'], J['hw'])
    hx, hz = J['hinge']
    R_sw = J['jaw_r'] + p.swing_margin
    to_spoon = lambda x, z: (cb*x + sb*z, -sb*x + cb*z)
    # rear face of the sleeve: plane X = K_rear (perpendicular to the neck, so it prints flat on the bed),
    # placed so the sleeve's outer (bottom) wall reaches back to site x = p.rear_x
    K_rear = to_spoon(p.rear_x, zb(p.rear_x) - c - p.wall_bot)[0]
    # where the jaw swing circle meets the pad plane (front side) -> start of the 45 deg chamfer on the knee
    lo_, hi_ = 0., 30.
    for _ in range(60):
        m_ = (lo_ + hi_)/2
        lo_, hi_ = (m_, hi_) if np.hypot(m_-hx, pad(m_)-hz) < R_sw else (lo_, m_)
    XP, ZP = to_spoon(hi_, pad(hi_))
    K45 = XP - ZP
    cap_x = tip + c + p.wall_front
    # knee: convex polygon in (X, Z), extruded +-knee_w/2
    pts = [to_spoon(x, z) for x, z in ((-2., zb(-2.) - c - p.wall_bot), (cap_x, zb(tip) - c - p.wall_bot),
                                      (cap_x, pad(cap_x)), (-2., pad(-2.)))]
    foot = to_spoon(cap_x, zb(tip) - c - p.wall_bot)
    pts += [(foot[0] + p.knee_foot, foot[1]), (p.knee_reach, -t), (p.knee_reach, 0.), (0., 0.), (0., -t)]
    from scipy.spatial import ConvexHull
    pts = np.array(pts)
    hull = pts[ConvexHull(pts).vertices]                  # counter-clockwise
    edges = []
    for i in range(len(hull)):
        p0, p1 = hull[i], hull[(i+1) % len(hull)]
        d = (p1-p0)/np.linalg.norm(p1-p0)
        edges.append((p0, np.array([d[1], -d[0]])))       # outward normal for a CCW polygon
    rib_x0 = K45 + t                                      # roughly where the chamfer crosses the neck
    # keel under the back of the dish: the neck meets the dish at the narrow, shallow back tip of the ellipse, so
    # with the dish inside fixed the joint can only get depth from below. Bottom line: neck underside at keel_x0 ->
    # keel_drop below it at the rim (X = neck) -> straight on to touch the dish underside tangentially.
    zu = lambda X: -D*(1-((X-xc)/a)**2) - p.wall
    dzu = lambda X: 2*D*(X-xc)/a**2
    Pz = -t - p.keel_drop
    lo_, hi_ = neck + .5, xc - .5                         # tangent point from (neck, Pz) to the underside
    for _ in range(60):
        m_ = (lo_ + hi_)/2
        g_ = zu(m_) + dzu(m_)*(neck - m_) - Pz
        lo_, hi_ = (m_, hi_) if g_ > 0 else (lo_, m_)
    keel_xt = (lo_ + hi_)/2
    keel_pts = [(p.keel_x0, -t), (neck, Pz), (keel_xt, zu(keel_xt))]
    info = dict(K_rear=K_rear, K45=K45, chamfer_start_site=(hi_, pad(hi_)), cap_x=cap_x, pad0=pad0,
                knee_polygon_XZ=hull.round(2).tolist(), R_swing=R_sw, rib_x0=rib_x0,
                keel_bottom_XZ=np.round(keel_pts, 2).tolist())

    def F(X, Y, Z, only_spoon=False, ribs=True, pieces=False):
        x, z = cb*X - sb*Z, sb*X + cb*Z                   # site frame
        ay = np.abs(Y)
        # --- dish: exact sim inner surface; outer paraboloid (a+e, b+e) meets the rim plane just outside the rim
        q = ((X-xc)/a)**2 + (Y/b)**2
        zi = -D*(1-q)
        knife = -(D+p.wall)*(1 - ((X-xc)/(a+p.edge))**2 - (Y/(b+p.edge))**2)
        sfront = np.clip((X - (xc + .25*a))/(.35*a), 0, 1)          # thin edge only on the leading third
        zo = zi - p.wall + sfront*np.maximum(knife - (zi - p.wall), 0)
        dish = _mx([Z - zi, zo - Z, (np.sqrt(q)-1)*min(a, b)])
        cavity = _mx([zi - Z, (np.sqrt(q)-1)*min(a, b), Z])    # dish interior up to the rim plane: kept empty
        # back lip: a band inside the rim, ABOVE the rim plane only, tallest at the back, gone by lip_end_x.
        # Stiffens the neck-to-dish junction (the weak section) without touching the inner surface or underside.
        sq = np.sqrt(q)
        dl = p.lip_w/b
        hl = p.lip*np.clip((p.lip_end_x - X)/(p.lip_end_x - neck), 0, 1)
        lip = _mx([(1-dl) - sq, sq - 1, -Z, Z - hl]) if p.lip > 0 else np.inf
        # --- neck flange + rib (concave side), 45 deg end where the rib meets the dish
        wn = 14 + (10-14)*np.clip(X/neck, 0, 1)
        flange = _mx([-5-X, X-(neck+6), ay-wn/2, -t-Z, Z])
        # rib: 45 deg end that reaches the rim plane exactly at the dish edge, so it never overhangs the dish
        hr = np.minimum(_interp(X, [neck, rib_x0], [p.rib_end, p.rib_root]), neck - X)
        rib = _mx([-5-X, ay-p.rib_w/2, -t-Z, Z-hr])
        kb = _interp(X, [x_ for x_, _ in keel_pts][::-1], [z_ for _, z_ in keel_pts][::-1])
        keel = _mx([ay - p.keel_w/2, kb - Z, Z, p.keel_x0 - X, X - keel_xt]) if p.keel_drop > 0 else np.inf
        # --- knee
        kn = np.full(np.broadcast_shapes(np.shape(X), np.shape(Z)), -np.inf)
        for p0, n in edges:
            kn = np.maximum(kn, (X-p0[0])*n[0] + (Z-p0[1])*n[1])
        knee = np.maximum(kn, ay - p.knee_w/2)
        # cut from knee/neck/rib: above the pad plane AND (inside the jaw swing OR behind the 45 deg chamfer)
        cut = np.maximum(pad(x) - z, np.minimum(np.hypot(x-hx, z-hz) - R_sw, (X-Z) - K45))
        spoon = np.maximum(_mn([flange, rib, knee]), -cut)
        spoon = _mn([spoon, dish, lip, keel])
        # --- sleeve
        lead = p.lead*np.clip(1 - (X-K_rear)/p.lead, 0, 1)                 # lead-in chamfer at the pocket mouth
        hwx, zbx = hw(x), zb(x)
        pocket = _mx([ay - (hwx + cs + lead), (zbx - c - lead) - z, z - (top + c + lead), x - (tip + c)])
        if ribs and p.crush > 0:
            # crush ribs: thin V-ridges along the slide direction that reach `crush` INTO the jaw outline. The pocket
            # follows the jaw's taper, so they only bite over the last few mm of travel and get squashed/shaved as the
            # sleeve is pushed home; the tip stays the stop, so size errors don't become position errors.
            inx = np.maximum(p.crush_x[0] - x, x - p.crush_x[1])
            h = p.crush_w/2
            rs = _mx([(hwx - p.crush + (cs + p.crush)*np.abs(z - (zbx + p.crush_side_z))/h) - ay, inx])
            rb = _mx([z - (zbx + p.crush - (c + p.crush)*np.abs(ay - p.crush_bot_y)/h), inx])
            pocket = _mx([pocket, -rs, -rb])
        zf = top + c + p.wall_top
        ztop = np.maximum(zf, np.minimum(pad(x), zf + (x - p.pad_back)))
        outer = _mx([ay - (hwx + cs + p.wall_side), (zbx - c - p.wall_bot) - z, z - ztop, x - cap_x, K_rear - X])
        # bosses for the zip-tie slots run back to the rear face (no ceilings when printed upright)
        boss = _mx([x - (p.tie_x + p.tie_w/2 + 2.), ay - (hwx + cs + p.wall_side + p.boss),
                    (zbx - c - p.wall_bot) - z, z - ztop, K_rear - X])
        slot = _mx([np.abs(x-p.tie_x) - p.tie_w/2, np.abs(ay - (hwx + cs + 1.0 + p.tie_t/2)) - p.tie_t/2])
        sleeve = np.maximum(np.minimum(outer, boss), -slot)
        if pieces:                                        # building blocks for the side-mounted variant
            return dict(flange=flange, rib=rib, keel=keel, dish=dish, lip=lip, cavity=cavity, sleeve=sleeve,
                        pocket=pocket)
        if only_spoon:
            return _mx([spoon, -pocket, -cavity])
        part = np.minimum(spoon, sleeve)
        return _mx([part, -pocket, -cavity])

    info.update(keel_w=p.keel_w, pad=pad, zb=zb, hw=hw, to_spoon=to_spoon, cb=cb, sb=sb, c=c, cs=cs,
                to_site=lambda v: np.c_[cb*v[:, 0] - sb*v[:, 2], v[:, 1], sb*v[:, 0] + cb*v[:, 2]],
                to_sp=lambda v: np.c_[cb*v[:, 0] + sb*v[:, 2], v[:, 1], -sb*v[:, 0] + cb*v[:, 2]],
                sleeve_X=lambda v: cb*v[:, 0] + sb*v[:, 2], xhat=np.array([cb, 0., -sb]))
    return F, info


def side_mount(bend_deg, drop, z0, roll=-90.):
    """(R, off): spoon frame -> site frame, site = R @ v + off (mm). Same as the sim (bo_design.Geometry.mount):
    R = Rx(roll) @ rot(bend), spoon origin at site (0, -drop, z0). roll -90: dish normal ~ site +y."""
    b, r = np.deg2rad(bend_deg), np.deg2rad(roll)
    Rb = np.array([[np.cos(b), 0, -np.sin(b)], [0, 1, 0], [np.sin(b), 0, np.cos(b)]])
    Rx = np.array([[1, 0, 0], [0, np.cos(r), -np.sin(r)], [0, np.sin(r), np.cos(r)]])
    return Rx @ Rb, np.array([0., -drop, z0])


def build_side(s, s_ref, sleeve_bend, bend_deg, p):
    """Side-mounted variant: the v2 sleeve (unchanged, built with `sleeve_bend`), the v2 neck end / keel / dish
    (built with the reference neck s_ref['neck'] and shifted back along X by the difference, exactly like the sim's
    Geometry.points), placed with side_mount(), and a solid connector = convex hull of the front of the sleeve's -y
    side face and the neck root (sim: Geometry.conn_hull). Level set in the NEW spoon frame (origin at the neck root,
    +X along the neck, +Z concave side). Returns (F, info) like build()."""
    from scipy.spatial import ConvexHull
    F2, info2 = build(s_ref, sleeve_bend, p)
    J = JAW
    R, off = side_mount(bend_deg, p.drop, p.z0, p.roll)
    to_site = lambda v: v @ R.T + off
    to_sp = lambda v: (v - off) @ R
    neck, t = s['neck']*1e3, s['thickness']*1e3
    shift = (s_ref['neck'] - s['neck'])*1e3             # new X + shift = reference (v2) X
    hw, zb, pad, c, cs = info2['hw'], info2['zb'], info2['pad'], info2['c'], info2['cs']
    cbs, sbs = info2['cb'], info2['sb']
    face_y = lambda x: -(hw(x) + cs + p.wall_side)        # sleeve -y side face (outside the zip-tie bosses)
    zf = J['top_z'] + c + p.wall_top
    ztop = lambda x: np.maximum(zf, np.minimum(pad(x), zf + (x - p.pad_back)))
    # connector hull: attach face corners (on the real side face, inset into the wall) + neck root box
    ins = .3
    att = [[x, face_y(x) + ins, z] for x in p.conn_x for z in (zb(x) - c - p.wall_bot + ins, min(ztop(x), p.conn_ztop) - ins)]
    x_join = min(20., p.conn_root)
    root = [[X, Y, Z] for X in (0., x_join) for Y in (-p.conn_root_w/2, p.conn_root_w/2) for Z in (0., -t)]
    hull_pts = np.vstack([to_sp(np.array(att, float)), root])
    H = ConvexHull(hull_pts)
    eq = H.equations                                      # n.v + d <= 0 inside, |n| = 1
    R_sw = J['jaw_r'] + p.swing_margin
    hx, hz = J['hinge']
    mj_y = J['mj_hw'] + p.swing_margin
    # where the fixed-jaw pocket/sleeve allow the connector: nothing on the +y side of the side face over the sleeve
    cap_x = info2['cap_x']
    kb_ref = info2['keel_bottom_XZ']
    keel_pts = [[x_ - shift, z_] for x_, z_ in kb_ref]

    def F(X, Y, Z, only_spoon=False, ribs=True):
        X, Y, Z = np.broadcast_arrays(X, Y, Z)
        x = R[0, 0]*X + R[0, 1]*Y + R[0, 2]*Z + off[0]
        y = R[1, 0]*X + R[1, 1]*Y + R[1, 2]*Z + off[1]
        z = R[2, 0]*X + R[2, 1]*Y + R[2, 2]*Z + off[2]
        fr = F2(X + shift, Y, Z, ribs=False, pieces=True)  # v2 neck end / keel / dish, shifted
        start = -p.neck_start - X
        flange = np.maximum(fr['flange'], start)
        rib = np.maximum(fr['rib'], start)
        hull = functools.reduce(np.maximum, [eq[i, 0]*X + eq[i, 1]*Y + eq[i, 2]*Z + eq[i, 3] for i in range(len(eq))])
        # over the sleeve's length, the connector stays on the -y side of the side face
        conn = np.maximum(hull, -np.maximum(face_y(x) - y, x - cap_x))
        spoon = _mn([flange, rib, conn])
        # moving-jaw sweep (with margin): its width band, above (pad - mj_below), inside the swing circle
        if p.mj_below is not None:
            sweep = _mx([np.abs(y) - mj_y, (pad(x) - p.mj_below) - z, np.hypot(x - hx, z - hz) - R_sw])
            spoon = np.maximum(spoon, -sweep)
        spoon = _mn([spoon, fr['dish'], fr['lip'], fr['keel']])
        # sleeve: the v2 level set, evaluated in the v2 spoon frame
        X2, Z2 = cbs*x + sbs*z, -sbs*x + cbs*z
        sl = F2(X2, y, Z2, ribs=ribs, pieces=True)
        if only_spoon:
            return _mx([spoon, -sl['pocket'], -fr['cavity']])
        return _mx([np.minimum(spoon, sl['sleeve']), -sl['pocket'], -fr['cavity']])

    # sleeve extent (coarse) for the grid box
    gx, gy, gz = np.meshgrid(np.arange(-70, 20, 1.), np.arange(-25, 25, 1.), np.arange(-55, 0, 1.), indexing='ij')
    X2, Z2 = cbs*gx + sbs*gz, -sbs*gx + cbs*gz
    sl = F2(X2, gy, Z2, pieces=True)['sleeve'] <= 1.
    sl_sp = to_sp(np.c_[gx[sl], gy[sl], gz[sl]])
    L, W, D = s['length']*1e3, s['width']*1e3, s['depth']*1e3
    lo = np.minimum(sl_sp.min(0), [-p.neck_start, -W/2, -D - t - p.keel_drop]) - 2
    hi = np.maximum(sl_sp.max(0), [neck + L, W/2, p.rib_root]) + 2
    info = dict(info2)
    info.update(side=True, R=R.round(4).tolist(), mount_offset_site_mm=off.tolist(), roll_deg=p.roll,
                ref_neck_shift_mm=shift, keel_bottom_XZ=np.round(keel_pts, 2).tolist(),
                conn_hull_spoon_mm=hull_pts.round(2).tolist(), conn_front_X=x_join,
                to_site=to_site, to_sp=to_sp, sleeve_X=lambda v: cbs*v[:, 0] + sbs*v[:, 2],
                xhat=R.T @ np.array([1., 0., 0.]), bbox=(lo, hi), face_y=face_y)
    for k in ('knee_polygon_XZ', 'K45', 'rib_x0', 'chamfer_start_site'):
        info.pop(k, None)
    return F, info


def write_stl(path, verts, faces, header=b'SO-101 scoop spoon (sleeve mount), mm'):
    tri = verts[faces]
    n = np.cross(tri[:, 1]-tri[:, 0], tri[:, 2]-tri[:, 0])
    n /= np.linalg.norm(n, axis=1, keepdims=True) + 1e-12
    with open(path, 'wb') as f:
        f.write(header.ljust(80, b' '))
        f.write(struct.pack('<I', len(faces)))
        rec = np.zeros(len(faces), dtype=[('n', '<f4', 3), ('v', '<f4', (3, 3)), ('a', '<u2')])
        rec['n'], rec['v'] = n, tri
        f.write(rec.tobytes())


def claw_meshes(gripper_q):
    """Fixed jaw, moving jaw (at gripper_q) and camera mount meshes, vertices in the site frame (mm)."""
    import mujoco
    m = mujoco.MjModel.from_xml_path(str(ROOT/'sim/vendor/robotstudio_so101/so101.xml'))
    d = mujoco.MjData(m)
    d.qpos[m.joint('gripper').qposadr[0]] = gripper_q
    mujoco.mj_forward(m, d)
    sid = m.site('gripperframe').id
    P0, R0 = d.site_xpos[sid], d.site_xmat[sid].reshape(3, 3)
    out = {}
    for g in range(m.ngeom):
        if m.geom_type[g] != mujoco.mjtGeom.mjGEOM_MESH:
            continue
        name = m.mesh(m.geom_dataid[g]).name
        if name not in ('wrist_roll_follower_so101_v1', 'moving_jaw_so101_v1', 'wrist_roll_follower_so101_camera_mount',
                        'sts3215_03a_v1'):
            continue
        mid = m.geom_dataid[g]
        v = m.mesh_vert[m.mesh_vertadr[mid]:m.mesh_vertadr[mid]+m.mesh_vertnum[mid]]
        f = m.mesh_face[m.mesh_faceadr[mid]:m.mesh_faceadr[mid]+m.mesh_facenum[mid]]
        w = v @ d.geom_xmat[g].reshape(3, 3).T + d.geom_xpos[g]
        out[name] = ((w-P0) @ R0 * 1e3, f)
    jr = m.jnt_range[m.joint('gripper').id]
    return out, jr


def checks(F, info, s, bend, a, verts, faces, vol):
    """Numeric checks against the sim geometry and the claw meshes. Returns a dict for the report."""
    cb, sb = info['cb'], info['sb']
    neck, L, W, D = s['neck']*1e3, s['length']*1e3, s['width']*1e3, s['depth']*1e3
    t = s['thickness']*1e3
    xc = neck + L/2
    r = {}
    # dish: inner surface samples (top of the solid in each column inside the rim) and outline
    dv = verts[verts[:, 0] > neck + 1]
    r['dish_tip_X'] = round(float(dv[:, 0].max()), 2)
    r['dish_width_Y'] = round(float(np.ptp(dv[:, 1])), 2)
    zz = np.linspace(-20, 1, 4201)
    col = F(np.full_like(zz, xc), np.zeros_like(zz), zz)
    solid = zz[col <= 0]
    r['dish_centre_inner_Z'] = round(float(solid.max()), 2)          # should be -depth
    r['dish_centre_wall'] = round(float(np.ptp(solid)), 2)
    xs = np.linspace(neck, neck+L, 1201)
    zin = np.array([zz[F(np.full_like(zz, x), np.zeros_like(zz), zz) <= 0].max(initial=-np.inf) for x in xs[::10]])
    zin[zin == -np.inf] = np.nan
    ok = np.isfinite(zin) & (zin < -1)
    cf = np.polyfit(xs[::10][ok], zin[ok], 2)
    r['dish_lowest_inner_at_X'] = round(float(-cf[1]/(2*cf[0])), 2)          # parabola vertex; should be xc = 80
    r['dish_depth_from_fit'] = round(float(-np.polyval(cf, -cf[1]/(2*cf[0]))), 2)
    r['site_to_dish_centre_along_neck'] = r['dish_lowest_inner_at_X']
    rim = dv[np.abs(dv[:, 2]) < .05]
    r['rim_plane_Z_spread'] = round(float(np.ptp(rim[:, 2])), 3) if len(rim) else None
    # leading-edge thickness (normal to the surface) at the tip
    for xq in (xc + .97*L/2,):
        zcol = zz[F(np.full_like(zz, xq), np.zeros_like(zz), zz) <= 0]
        slope = 2*D*(xq-xc)/(L/2)**2
        r['leading_edge_vertical_mm_at_97pct'] = round(float(np.ptp(zcol)), 2)
        r['leading_edge_normal_mm_at_97pct'] = round(float(np.ptp(zcol)/np.sqrt(1+slope**2)), 2)
    # bend: pocket top face (parallel to the claw axis) vs dish rim plane (Z = 0), from the mesh triangles
    tri = verts[faces]
    nrm = np.cross(tri[:, 1]-tri[:, 0], tri[:, 2]-tri[:, 0])
    area = np.linalg.norm(nrm, axis=1)
    nrm /= area[:, None] + 1e-12
    cen = tri.mean(1)
    st = info['to_site'](cen)
    xsite, zsite = st[:, 0], st[:, 2]
    pk = (np.abs(zsite - (JAW['top_z'] + info['c'])) < .2) & (xsite < 0) & (xsite > -30) & (np.abs(st[:, 1]) < 4)
    rm = (np.abs(cen[:, 2]) < .05) & (cen[:, 0] > neck+3) & (nrm[:, 2] > .9)
    if pk.any() and rm.any() and not info.get('side'):
        def plane_n(P):
            P = P - P.mean(0)
            return np.linalg.svd(P, full_matrices=False)[2][-1]
        n1, n2 = plane_n(tri[pk].reshape(-1, 3)), plane_n(tri[rm].reshape(-1, 3))
        r['bend_deg_pocket_face_vs_rim_plane'] = round(float(np.degrees(np.arccos(abs(n1 @ n2)))), 2)
    # outline vs the sim: beyond the knee nothing below the sim underside or wider than the dish
    q = ((verts[:, 0]-xc)/(L/2))**2 + (verts[:, 1]/(W/2))**2
    sim_under = np.where(verts[:, 0] < neck, -t, -D*(1-np.minimum(q, 1)) - t)
    kx = info['keel_bottom_XZ']
    keel_zone = (verts[:, 0] >= kx[0][0]) & (verts[:, 0] <= kx[-1][0]) & (np.abs(verts[:, 1]) <= a.keel_w/2 + .3)
    r['keel_max_below_sim_underside_mm'] = round(float(np.max((sim_under - verts[:, 2])[keel_zone], initial=0)), 2)
    r['keel_X_range'] = [kx[0][0], round(kx[-1][0], 1)]
    beyond = (verts[:, 0] > info['knee_front_X']) & ~keel_zone
    r['beyond_knee_from_X'] = round(float(info['knee_front_X']), 1)
    r['beyond_knee_outside_keel_max_below_sim_underside_mm'] = round(float(np.max(sim_under[beyond] - verts[beyond, 2])), 3)
    r['beyond_knee_max_abs_Y'] = round(float(np.abs(verts[beyond, 1]).max()), 2)
    r['volume_cm3'] = round(vol, 2)
    r['mass_g_PLA_100pct'] = round(vol*1.24, 1)
    r['mass_g_PETG_100pct'] = round(vol*1.27, 1)
    return r


def stiffness(occ, axes, res, s, F_N=5.):
    """Euler-Bernoulli estimate: slice the voxel model normal to the neck (X), bending about Y, cantilever from
    the jaw nose (X = 0; everything behind is backed by the jaw) to the tip, load F_N normal to the neck at the tip."""
    X, Y, Z = axes
    L_tip = (s['neck'] + s['length'])*1e3
    sel = (X >= 0) & (X <= L_tip)
    I = np.zeros(sel.sum())
    for k, i in enumerate(np.where(sel)[0]):
        sl = occ[i]
        if not sl.any():
            continue
        zc = np.broadcast_to(Z[None, :], sl.shape)[sl]
        A = sl.sum()*res**2
        zbar = zc.mean()
        I[k] = ((zc - zbar)**2).sum()*res**2 + A*res**2/12
    xs = X[sel]
    out = {}
    for name, E in (('PLA', 2500.), ('PETG', 1900.)):
        integrand = F_N*(L_tip - xs)**2/(E*np.maximum(I, 1e-6))
        out[f'tip_deflection_mm_{name}_E{E/1000:.1f}GPa'] = round(float(np.trapezoid(integrand, xs)), 3)
    # contributions by region
    E = 1900.
    integ = F_N*(L_tip - xs)**2/(E*np.maximum(I, 1e-6))
    for lo, hi in ((0, 20), (20, 35), (35, 50), (50, 65), (65, 80), (80, L_tip)):
        m = (xs >= lo) & (xs < hi)
        out[f'PETG_share_X{lo:.0f}-{hi:.0f}'] = round(float(np.trapezoid(integ[m], xs[m])), 3)
    m = (xs > 40) & (xs < 75)
    out['I_min_mm4_X40-75'] = [round(float(I[m].min()), 0), round(float(xs[m][np.argmin(I[m])]), 1)]
    out['I_mm4_at_X'] = {f'{x:.0f}': round(float(I[np.argmin(np.abs(xs-x))]), 0) for x in (5, 15, 25, 35, 45, 50, 55, 60, 65, 70, 80, 95)}
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--config', default=str(ROOT/'config/scoop_sim.json'))
    p.add_argument('--bend', type=float, default=None, help='override mount_pitch_deg')
    p.add_argument('--neck', type=float, default=None, help='override neck length (m)')
    p.add_argument('--wall', type=float, default=None, help='dish wall at the centre, mm (default: spoon thickness)')
    p.add_argument('--edge', type=float, default=1.5, help='outer paraboloid overshoot at the rim, mm (sets the '
                   'leading-edge thickness)')
    # fit: the ONE number to tune after a test print
    p.add_argument('--clear', type=float, default=0.3, help='pocket clearance per side, mm (all faces)')
    p.add_argument('--clear-side', type=float, default=None, help='override the clearance on the two side walls')
    p.add_argument('--crush', type=float, default=0.25, help='crush-rib interference with the jaw when seated, mm '
                   '(0 = no ribs). Too hard to push home -> lower it; still loose -> raise it')
    p.add_argument('--crush-w', type=float, default=1.6, help='crush-rib base width, mm (V profile)')
    p.add_argument('--crush-x', type=float, nargs=2, default=[-30., -6.], help='site x span of the ribs, mm')
    p.add_argument('--crush-side-z', type=float, default=3.5, help='side ribs: height above the jaw outer face, mm')
    p.add_argument('--crush-bot-y', type=float, default=3.5, help='bottom ribs: |y| of the two ribs, mm')
    p.add_argument('--pad', type=float, default=4.0, help='pad top above the jaw clamping face at the jaw tip, mm')
    p.add_argument('--pad-slope', type=float, default=0.12, help='pad tilt (rises backwards), matches the moving jaw')
    p.add_argument('--pad-back', type=float, default=-8., help='site x where the pad ends; behind it the top wall '
                   'ramps down (45 deg) to --wall-top')
    p.add_argument('--wall-top', type=float, default=3.0, help='top wall behind the pad (incl. clearance), mm')
    p.add_argument('--wall-side', type=float, default=2.0)
    p.add_argument('--wall-bot', type=float, default=2.0)
    p.add_argument('--wall-front', type=float, default=2.5)
    p.add_argument('--rear-x', type=float, default=-30., help='site x the sleeve bottom wall reaches back to, mm')
    p.add_argument('--lead', type=float, default=0.8, help='lead-in chamfer at the pocket mouth, mm')
    p.add_argument('--tie-x', type=float, default=-22., help='zip-tie slot centre (site x), mm')
    p.add_argument('--tie-w', type=float, default=4.0, help='zip-tie slot length along the claw, mm')
    p.add_argument('--tie-t', type=float, default=1.8, help='zip-tie slot width, mm')
    p.add_argument('--boss', type=float, default=2.6, help='extra side-wall thickness at the zip-tie slots, mm')
    p.add_argument('--knee-w', type=float, default=14.)
    p.add_argument('--knee-foot', type=float, default=6., help='how far the knee foot reaches past the sleeve nose')
    p.add_argument('--knee-reach', type=float, default=32., help='X where the knee front meets the neck underside')
    p.add_argument('--rib-w', type=float, default=5.0)
    p.add_argument('--rib-root', type=float, default=10.0, help='rib height above the rim plane at the knee, mm')
    p.add_argument('--rib-end', type=float, default=8.0, help='rib height above the rim plane at the dish, mm')
    p.add_argument('--keel-drop', type=float, default=7.0, help='keel depth below the neck underside at the dish '
                   'rim, mm (0 = no keel). Goes below the sim underside at the back of the dish')
    p.add_argument('--keel-w', type=float, default=10.0, help='keel width, mm')
    p.add_argument('--keel-x0', type=float, default=30.0, help='X where the keel starts on the neck underside, mm')
    p.add_argument('--lip', type=float, default=0.0, help='back-rim lip height above the rim plane at the back of '
                   'the dish, mm (0 = no lip)')
    p.add_argument('--lip-w', type=float, default=3.0, help='lip band width inside the rim, mm')
    p.add_argument('--lip-end-x', type=float, default=80., help='X where the lip has tapered to zero, mm')
    p.add_argument('--swing-margin', type=float, default=2.0, help='clearance to the moving jaw swing, mm')
    p.add_argument('--res', type=float, default=.3, help='voxel size, mm')
    p.add_argument('--no-measure', action='store_true', help='skip the mesh checks and renders (no mujoco)')
    p.add_argument('--out', default=str(ROOT/'outputs/spoon'))
    g = p.add_argument_group('side-mounted variant (claw rolled -90 deg, connector from the sleeve -y side face)')
    g.add_argument('--side-mount', action='store_true', help='build the side-mounted spoon (sim: bo_design.Geometry '
                   'with roll -90); --bend/--neck set its bend/neck, the sleeve stays the v2 one')
    g.add_argument('--drop', type=float, default=10., help='spoon origin below the site along site -y, mm')
    g.add_argument('--z0', type=float, default=-21.5, help='spoon origin along site z (jaw-opening axis), mm')
    g.add_argument('--roll', type=float, default=-90., help='spoon roll about the claw axis, deg')
    g.add_argument('--conn-x', type=float, nargs=2, default=[-11.9, 0.], help='site x span of the attach face, mm')
    g.add_argument('--conn-ztop', type=float, default=-15.5, help='attach face top (site z), mm')
    g.add_argument('--conn-root', type=float, default=None, help='X where the connector meets the neck (default: '
                   'where the v2 neck end starts, 32 - (v2 neck - neck))')
    g.add_argument('--conn-root-w', type=float, default=12., help='connector width at the neck root, mm (sim: 8)')
    g.add_argument('--neck-start', type=float, default=5., help='neck flange/rib start behind the spoon origin, mm')
    g.add_argument('--mj-below', type=float, default=None, help='optional cut of the moving-jaw sweep from the '
                   'connector/neck: within the jaw width + swing margin and the swing circle, down to this far below '
                   'the pad plane, mm. Off by default: the default part clears the jaw by > 3 mm without it, and the '
                   'cut leaves non-manifold edges where it grazes the neck root')
    side_keys = {a_.dest for a_ in g._group_actions}
    a = p.parse_args()
    s = json.loads(Path(a.config).read_text())['spoon']
    s_ref = dict(s)
    if a.neck is not None:
        s['neck'] = a.neck
    if a.wall is None:
        a.wall = s['thickness']*1e3
    bend = s.get('mount_pitch_deg', 0.) if a.bend is None else a.bend
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    tip = (s['neck'] + s['length'])*1e3
    if a.side_mount:
        if a.conn_root is None:
            a.conn_root = 32. - (s_ref['neck'] - s['neck'])*1e3
        F, info = build_side(s, s_ref, s_ref.get('mount_pitch_deg', 0.), bend, a)
        lo, hi = info.pop('bbox')
    else:
        F, info = build(s, bend, a)
        lo = np.array([info['K_rear'] - 2, -s['width']*1e3/2 - 2, -34.])
        hi = np.array([tip + 2, s['width']*1e3/2 + 2, a.rib_root + 4])
    axes = [np.arange(l, h, a.res) for l, h in zip(lo, hi)]
    if a.side_mount:                                     # full 3D arrays in this frame: evaluate in slabs
        G = np.concatenate([F(axes[0][i:i+40, None, None], axes[1][None, :, None], axes[2][None, None, :])
                            .astype(np.float32) for i in range(0, len(axes[0]), 40)])
    else:
        G = F(axes[0][:, None, None], axes[1][None, :, None], axes[2][None, None, :]).astype(np.float32)
    occ = G <= 0
    vol = float(occ.sum()*a.res**3/1000)
    Gp = np.pad(G, 1, constant_values=1.)
    verts, faces, _, _ = marching_cubes(Gp, 0., spacing=(a.res,)*3)
    verts += lo - a.res
    if not a.side_mount:
        faces = faces[:, ::-1]      # (v2 as built: this leaves the triangles wound inwards; slicers re-orient)
    if a.side_mount:
        name = f"spoon_side_drop{a.drop:g}_bend{bend:g}_neck{s['neck']*1e3:g}"
        write_stl(out/f'{name}.stl', verts, faces, header=b'SO-101 scoop spoon (side mount), mm')
        # print on its side like v2 (spoon lateral Y vertical: neck/dish bending runs along the layers); of the two
        # ways up, take the one with less downward-facing (> 45 deg overhang) area
        best = None
        for sgn in (1., -1.):
            v_ = np.c_[verts[:, 0], -sgn*verts[:, 2], sgn*verts[:, 1]]
            v_[:, 2] -= v_[:, 2].min()
            tri = v_[faces]
            n_ = np.cross(tri[:, 1]-tri[:, 0], tri[:, 2]-tri[:, 0])
            ar = np.linalg.norm(n_, axis=1)/2
            dn = (n_[:, 2]/(2*ar + 1e-12) < -np.cos(np.deg2rad(45))) & (tri[:, :, 2].min(1) > .5)
            ov = float(ar[dn].sum())
            if best is None or ov < best[0]:
                best, worst_ov = (ov, sgn, v_), (best[0] if best else ov)
            else:
                worst_ov = ov
        info['print_up'] = 'spoon +Y (site -z, fixed-jaw outer side) up' if best[1] > 0 else \
            'spoon -Y (site +z, pad/moving-jaw side) up'
        info['print_overhang_area_mm2'] = round(best[0], 0)
        info['print_overhang_area_other_way_up_mm2'] = round(worst_ov, 0)
        vp = best[2]
        vp[:, :2] -= (vp[:, :2].min(0) + vp[:, :2].max(0))/2
        write_stl(out/f'{name}_print.stl', vp, faces, header=b'SO-101 scoop spoon (side mount), mm')
        info['knee_front_X'] = float(info['conn_front_X'])
    else:
        name = f"spoon_sleeve_bend{bend:.0f}_neck{s['neck']*1e3:.0f}mm"
        write_stl(out/f'{name}.stl', verts, faces)
        # print-oriented copy: on its side (lateral axis Y vertical), so bending loads run along the layers
        vp = np.c_[verts[:, 0], -verts[:, 2], verts[:, 1]]
        vp[:, :2] -= (vp[:, :2].min(0) + vp[:, :2].max(0))/2
        vp[:, 2] -= vp[:, 2].min()
        write_stl(out/f'{name}_print.stl', vp, faces)
        # knee front = farthest X of the part below the neck flange
        info['knee_front_X'] = float(max(X for X, Z in info['knee_polygon_XZ'] if Z < -s['thickness']*1e3 + 1e-6))
    report = dict(stl=str(out/f'{name}.stl'), stl_print=str(out/f'{name}_print.stl'), bend_deg=bend,
                  neck_mm=s['neck']*1e3, dish_mm=[s['length']*1e3, s['width']*1e3, s['depth']*1e3],
                  print_height_mm=round(float(vp[:, 2].max()), 1),
                  footprint_mm=np.ptp(vp[:, :2], 0).round(1).tolist(), triangles=len(faces),
                  params={k: v for k, v in vars(a).items() if k not in ('config', 'out') and
                          (a.side_mount or k not in side_keys)},
                  derived={k: (np.round(v, 3).tolist() if isinstance(v, (tuple, np.ndarray)) else
                               (round(v, 3) if isinstance(v, float) else v))
                           for k, v in info.items() if not callable(v) and k != 'xhat'})
    report['geometry_check'] = checks(F, info, s, bend, a, verts, faces, vol)
    report['stiffness'] = stiffness(occ, axes, a.res, s)
    report['planner_outline'] = outline_points(verts, info, s, a.knee_w)
    if not a.no_measure:
        report['claw_check'] = claw_check(F, info, s, bend, out, name, verts, faces, axes, G, a)
    (out/f'{name}.json').write_text(json.dumps(report, indent=1))
    print(json.dumps({k: v for k, v in report.items() if k != 'planner_outline'}, indent=1))


def outline_points(verts, info, s, knee_w):
    """Outline of what the sim spoon model does not have: the sleeve (behind the fingertip, box in the site frame)
    and the knee (below the neck root). Corner points in the spoon frame (m), for the planner's claw points."""
    t = s['thickness']*1e3
    if info.get('side'):
        st = info['to_site'](verts)
        sl = st[st[:, 0] < info['cap_x'] + .5]
        box = dict(x=[float(sl[:, 0].min()), float(sl[:, 0].max())], y=[float(sl[:, 1].min()), float(sl[:, 1].max())],
                   z=[float(sl[:, 2].min()), float(sl[:, 2].max())])
        pts = info['to_sp'](np.array([[x, y, z] for x in box['x'] for y in box['y'] for z in box['z']]))
        kb = info['keel_bottom_XZ']
        pts = np.vstack([pts, info['conn_hull_spoon_mm'],
                         [[X, y, Z] for X, Z in kb for y in (-info['keel_w']/2, info['keel_w']/2)]])
        return dict(sleeve_box_site_frame_mm={k: np.round(v, 1).tolist() for k, v in box.items()},
                    connector_hull_spoon_frame_mm=info['conn_hull_spoon_mm'], keel_bottom_XZ_mm=kb,
                    keel_half_width_mm=info['keel_w']/2, points_spoon_frame_m=(pts/1e3).round(4).tolist())
    cb, sb = info['cb'], info['sb']
    sl = verts[verts[:, 0] < info['to_spoon'](info['cap_x'], info['pad'](info['cap_x']))[0]]
    xs, zs = cb*sl[:, 0] - sb*sl[:, 2], sb*sl[:, 0] + cb*sl[:, 2]
    box = dict(x=[float(xs.min()), float(xs.max())], y=[float(sl[:, 1].min()), float(sl[:, 1].max())],
               z=[float(zs.min()), float(zs.max())])
    pts = [[cb*x + sb*z, y, -sb*x + cb*z] for x in box['x'] for y in box['y'] for z in box['z']]
    knee = [(X, Z) for X, Z in info['knee_polygon_XZ'] if Z < -t + 1e-6]
    pts += [[X, y, Z] for X, Z in knee for y in (-knee_w/2, knee_w/2)]
    kb = info['keel_bottom_XZ']
    pts += [[X, y, Z] for X, Z in kb for y in (-info['keel_w']/2, info['keel_w']/2)]
    return dict(sleeve_box_site_frame_mm={k: np.round(v, 1).tolist() for k, v in box.items()},
                knee_corners_spoon_frame_mm=[[round(X, 1), round(Z, 1)] for X, Z in knee],
                knee_half_width_mm=knee_w/2, keel_bottom_XZ_mm=kb, keel_half_width_mm=info['keel_w']/2,
                points_spoon_frame_m=(np.array(pts)/1e3).round(4).tolist())


def claw_check(F, info, s, bend, out, name, verts, faces, axes, G, a):
    """Pocket vs the fixed-jaw mesh, moving-jaw swing vs the part, camera mount; renders the previews."""
    to_sp, to_site = info['to_sp'], info['to_site']
    meshes, jr = claw_meshes(0.)
    r = {}
    fv, ff = meshes['wrist_roll_follower_so101_v1']
    fin = fv[(fv[:, 0] > a.rear_x - 15) & (fv[:, 2] < -15)]      # fixed jaw finger, inside the sleeve span
    # clearance of each jaw vertex to the pocket walls (exact for the box-like pocket terms; >0 = free)
    x, y, z = fin.T
    c, cs = info['c'], info['cs']
    terms = np.c_[(info['hw'](x) + cs) - np.abs(y), z - (info['zb'](x) - c), (JAW['top_z'] + c) - z,
                  (JAW['tip_x'] + c) - x]
    inside_span = info['sleeve_X'](fin) > info['K_rear'] + a.lead
    cl = terms.min(1)[inside_span]
    r['jaw_to_pocket_min_clearance_mm'] = round(float(cl.min()), 3)
    which = ['side', 'outer(bottom)', 'clamp face(top)', 'tip']
    tm = terms[inside_span]
    r['jaw_to_pocket_min_by_face_mm'] = {w: round(float(tm[:, i].min()), 3) for i, w in enumerate(which)}
    fsp = to_sp(fin)
    r['jaw_vertices_inside_part_without_ribs'] = int((F(*fsp.T, ribs=False) < -0.05).sum())
    if a.crush > 0:
        xhat = info['xhat']
        r['crush_rib_interference_when_seated_mm'] = round(float(-F(*fsp.T).min()), 3)
        # how far before the seated position the ribs start to bite, for side and bottom ribs
        side = np.abs(fin[:, 1]) > info['hw'](x) - 1.0      # site y
        for nm, msk in (('side', side), ('bottom', ~side)):
            ss = np.arange(0., 15., 0.1)
            bite = [s_ for s_ in ss if F(*(fsp[msk] - s_*xhat).T).min() < -0.02]
            r[f'crush_ribs_{nm}_bite_over_last_mm'] = round(float(max(bite)), 1) if bite else 0.0
    # moving jaw: from fully open down to the limit; first q where it touches the part = clamp angle
    qs = np.linspace(jr[1], jr[0], 160)
    first = None
    import mujoco
    m = mujoco.MjModel.from_xml_path(str(ROOT/'sim/vendor/robotstudio_so101/so101.xml'))
    d = mujoco.MjData(m)
    sid = m.site('gripperframe').id
    g = [g for g in range(m.ngeom) if m.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH and
         m.mesh(m.geom_dataid[g]).name == 'moving_jaw_so101_v1'][0]
    mid = m.geom_dataid[g]
    mvl = m.mesh_vert[m.mesh_vertadr[mid]:m.mesh_vertadr[mid]+m.mesh_vertnum[mid]]
    def jaw_v(qq):
        d.qpos[m.joint('gripper').qposadr[0]] = qq
        mujoco.mj_forward(m, d)
        w = mvl @ d.geom_xmat[g].reshape(3, 3).T + d.geom_xpos[g]
        return to_sp((w - d.site_xpos[sid]) @ d.site_xmat[sid].reshape(3, 3) * 1e3)
    hits = lambda qq: F(*jaw_v(qq).T).min() < 0
    if not hits(jr[0]):
        r['moving_jaw_contact_q_rad'] = None
        r['note'] = 'moving jaw never reaches the pad within its sim range: lower --pad'
        q_cl = jr[0]
    else:
        lo_q, hi_q = jr[0], jr[1]
        for _ in range(40):
            mq = (lo_q + hi_q)/2
            lo_q, hi_q = (mq, hi_q) if hits(mq) else (lo_q, mq)
        q_cl = hi_q
        v = jaw_v(q_cl - 0.002)
        hit = v[F(*v.T) < 0]
        hs = to_site(hit)
        r['moving_jaw_contact_q_rad'] = round(float(q_cl), 4)
        r['moving_jaw_contact_before_sim_limit_deg'] = round(float(np.degrees(q_cl - jr[0])), 2)
        r['moving_jaw_contact_site_x_range_mm'] = [round(float(hs[:, 0].min()), 1), round(float(hs[:, 0].max()), 1)]
        r['moving_jaw_contact_on_pad'] = bool(np.all(np.abs(hs[:, 2] - info['pad'](hs[:, 0])) < 0.3))
    # closest approach of the moving jaw to the knee/neck/dish (not the sleeve) over its whole range
    qs = np.linspace(q_cl + 0.03, jr[1], 200)       # from just above pad contact (~2 mm at the tip) to fully open
    clear = [F(*jaw_v(qq).T, only_spoon=True).min() for qq in qs]
    r['moving_jaw_min_clearance_to_knee_neck_mm'] = round(float(min(clear)), 2)
    r['at_q_rad'] = round(float(qs[int(np.argmin(clear))]), 3)
    # jaw gap when fully closed (sim limit), with no spoon
    mc = claw_meshes(jr[0])[0]['moving_jaw_so101_v1'][0]
    sel = (mc[:, 0] > -6) & (mc[:, 0] < 5) & (np.abs(mc[:, 1]) < 4)
    r['jaw_gap_at_sim_closed_limit_mm'] = round(float(mc[sel, 2].min() - JAW['top_z']), 2)
    cm = to_sp(meshes['wrist_roll_follower_so101_camera_mount'][0])
    r['camera_mount_min_levelset_mm'] = round(float(F(cm[:, 0], cm[:, 1], cm[:, 2]).min()), 2)
    # whole fixed-jaw part and the wrist-roll servo (not just the finger) must stay outside the part
    full = np.vstack([to_sp(meshes['wrist_roll_follower_so101_v1'][0]), to_sp(meshes['sts3215_03a_v1'][0])])
    r['fixed_jaw_and_servo_vertices_inside_part_without_ribs'] = int((F(*full.T, ribs=False) < -0.05).sum())
    # slide-on path: part moved forward by s along the claw axis, moving jaw fully open
    xhat = info['xhat']                                 # site x axis in the spoon frame
    mo = to_sp(claw_meshes(jr[1])[0]['moving_jaw_so101_v1'][0])
    allv = np.vstack([full, mo])
    worst = min(float(F(*(allv - s_*xhat).T, ribs=False).min()) for s_ in np.arange(0., 60., 0.5))
    r['slide_on_path_min_levelset_mm'] = round(worst, 3)
    r['slide_on_path_clear'] = worst > -0.05
    render(out, name, verts, faces, meshes, claw_meshes(q_cl)[0]['moving_jaw_so101_v1'], to_sp, info, s, axes, G, a)
    return r


def render(out, name, verts, faces, meshes, mj_closed, to_sp, info, s, axes, G, a):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.collections import PolyCollection
    from matplotlib.patches import Arc
    from skimage.measure import find_contours
    fv, ff = meshes['wrist_roll_follower_so101_v1']
    keep = lambda v, f, m: f[m[f].all(1)]
    fsp = to_sp(fv)
    ff2 = keep(fsp, ff, fv[:, 0] > -70)
    msp, mf = to_sp(mj_closed[0]), mj_closed[1]
    csp, cf = to_sp(meshes['wrist_roll_follower_so101_camera_mount'][0]), meshes['wrist_roll_follower_so101_camera_mount'][1]
    hx, hz = JAW['hinge']
    H = to_sp(np.array([[hx, 0, hz]]))[0]
    bodies = [(csp, cf, '#7aa6d6', 'camera mount'), (fsp, ff2, '#3a3f47', 'fixed jaw'),
              (msp, mf, '#e0b030', 'moving jaw (at pad contact)'), (verts, faces, '#d06a3a', 'spoon + sleeve')]

    def silhouette(ax, i, j, order):
        for k in order:
            v, f, col, lab = bodies[k]
            pc = PolyCollection(v[f][:, :, [i, j]], facecolors=col, edgecolors='none', alpha=.9, label=lab)
            ax.add_collection(pc)
        ax.set_aspect('equal'); ax.grid(alpha=.25)

    X, Y, Z = axes
    if info.get('side'):
        render_side_2d(out, name, verts, faces, meshes, mj_closed, info, s, axes, G, a, fsp, ff2, msp, mf)
    else:
        render_v2_2d(out, name, verts, faces, info, s, axes, G, a, fsp, ff2, msp, mf, H, silhouette)
    # 3D views of the part alone
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection
    from matplotlib.colors import LightSource
    cv, cf_, _, _ = marching_cubes(np.pad(G, 1, constant_values=1.), 0., spacing=(a.res,)*3, step_size=2)
    cv += np.array([X[0], Y[0], Z[0]]) - a.res
    if not info.get('side'):
        cf_ = cf_[:, ::-1]
    fig = plt.figure(figsize=(18, 5.5))
    sg = -1. if 'spoon -Y' in info.get('print_up', '') else 1.
    views = ((25, -125, 'from the sleeve end', cv), (35, -55, 'dish (concave side)', cv),
             (-35, -110, 'from below (convex side)', cv),
             (20, -70, 'print orientation: on its side', np.c_[cv[:, 0], -sg*cv[:, 2], sg*cv[:, 1]]))
    ls = LightSource(azdeg=315, altdeg=45)
    for i, (el, az, title, vv) in enumerate(views):
        ax3 = fig.add_subplot(1, 4, i+1, projection='3d')
        tri = vv[cf_]
        nn = np.cross(tri[:, 1]-tri[:, 0], tri[:, 2]-tri[:, 0])
        nn /= np.linalg.norm(nn, axis=1, keepdims=True) + 1e-12
        shade = ls.shade_normals(nn, fraction=1.)
        col = np.c_[np.outer(.35 + .65*shade, [0.85, 0.5, 0.3]), np.ones(len(shade))]
        ax3.add_collection3d(Poly3DCollection(tri, facecolors=col, edgecolors='none'))
        lo3, hi3 = vv.min(0), vv.max(0)
        ax3.set_xlim(lo3[0], hi3[0]); ax3.set_ylim(lo3[1], hi3[1]); ax3.set_zlim(lo3[2], hi3[2])
        ax3.view_init(el, az); ax3.set_box_aspect(hi3 - lo3); ax3.set_title(title); ax3.set_axis_off()
    fig.tight_layout()
    fig.savefig(out/f'{name}_3d.png', dpi=100)
    plt.close(fig)


def render_side_2d(out, name, verts, faces, meshes, mj_closed, info, s, axes, G, a, fsp, ff2, msp, mf):
    """Side-mount previews in the SITE frame (rolled claw: site +y up = camera side), + spoon-frame section."""
    import matplotlib.pyplot as plt
    from matplotlib.collections import PolyCollection
    from skimage.measure import find_contours
    to_site = info['to_site']
    fv, _ = meshes['wrist_roll_follower_so101_v1']
    cvv, cff = meshes['wrist_roll_follower_so101_camera_mount']
    keep = lambda f, m: f[m[f].all(1)]
    bodies = [(cvv, cff, '#7aa6d6', 'camera mount'), (fv, ff2, '#3a3f47', 'fixed jaw'),
              (mj_closed[0], mj_closed[1], '#e0b030', 'moving jaw (at pad contact)'),
              (to_site(verts), faces, '#d06a3a', 'spoon + sleeve')]
    fig, axs = plt.subplots(2, 2, figsize=(16, 11))
    for ax, (i, j), order, title in (
            (axs[0, 0], (0, 1), [0, 1, 2, 3], 'site x-y (view along the jaw-opening axis; rolled claw: +y = up)'),
            (axs[0, 1], (0, 2), [0, 3, 1, 2], 'site x-z (view from below the rolled claw, -y side)')):
        for k in order:
            v, f, col, lab = bodies[k]
            ax.add_collection(PolyCollection(v[f][:, :, [i, j]], facecolors=col, edgecolors='none', alpha=.85, label=lab))
        ax.plot(0, 0, 'r+', ms=14, mew=2)
        ax.set_aspect('equal'); ax.grid(alpha=.25); ax.set_xlim(-75, 110)
        ax.set_ylim(*((-45, 50) if j == 1 else (-60, 35)))
        ax.set_xlabel(f'site {"xyz"[i]} mm'); ax.set_ylabel(f'site {"xyz"[j]} mm'); ax.set_title(title)
    axs[0, 0].legend(loc='upper left', fontsize=8)
    ax = axs[1, 0]
    X, Y, Z = axes
    j0 = np.argmin(np.abs(Y))
    for cnt in find_contours(G[:, j0, :].T, 0.):
        ax.fill(X[0] + cnt[:, 1]*a.res, Z[0] + cnt[:, 0]*a.res, color='#d06a3a', alpha=.6, lw=0)
        ax.plot(X[0] + cnt[:, 1]*a.res, Z[0] + cnt[:, 0]*a.res, color='#8a3a1a', lw=.8)
    for v, f, col in ((fsp, ff2, '#3a3f47'), (msp, mf, '#c09020')):
        for sgm in section(v, f, 1, 0.):
            ax.plot(sgm[:, 0], sgm[:, 2], color=col, lw=.6)
    hp = np.array(info['conn_hull_spoon_mm'])
    ax.plot(hp[:, 0], hp[:, 2], 'k.', ms=4, label='sim connector hull vertices (projected)')
    ax.plot(0, 0, 'r+', ms=14, mew=2)
    ax.set_aspect('equal'); ax.grid(alpha=.25); ax.set_xlim(-30, 100); ax.set_ylim(-30, 30); ax.legend(fontsize=8)
    ax.set_title('section spoon Y = 0 (spoon frame: X along the neck, Z = concave side)')
    ax.set_xlabel('X mm'); ax.set_ylabel('Z mm')
    ax = axs[1, 1]
    sv = to_site(verts)
    for k, sx in enumerate((a.tie_x, -6., 3., 12.)):
        for v, f, col in ((fv, ff2, '#3a3f47'), (sv, faces, '#d06a3a'), (mj_closed[0], mj_closed[1], '#c09020')):
            for sgm in section(v, f, 0, sx):
                ax.plot(sgm[:, 1] + 32*k, sgm[:, 2], color=col, lw=1)
        ax.text(32*k - 10, 5, f'site x = {sx:.0f}', fontsize=9)
    ax.set_aspect('equal'); ax.grid(alpha=.25)
    ax.set_title('cross-sections normal to the claw axis (site y horizontal, offset 32 mm each; z vertical)')
    fig.tight_layout()
    fig.savefig(out/f'{name}.png', dpi=100)
    plt.close(fig)


def render_v2_2d(out, name, verts, faces, info, s, axes, G, a, fsp, ff2, msp, mf, H, silhouette):
    import matplotlib.pyplot as plt
    from matplotlib.patches import Arc
    from skimage.measure import find_contours
    fig, axs = plt.subplots(2, 2, figsize=(16, 11), gridspec_kw=dict(height_ratios=[1, 1]))
    ax = axs[0, 0]
    silhouette(ax, 0, 2, [0, 1, 3, 2])
    ax.add_patch(Arc((H[0], H[2]), 2*info['R_swing'], 2*info['R_swing'], theta1=-60, theta2=40, ls='--', color='k', lw=.8))
    ax.annotate('moving-jaw swing (+2 mm)', (H[0] + info['R_swing']*np.cos(.35), H[2] + info['R_swing']*np.sin(.35)),
                fontsize=8)
    ax.plot([0, 120], [0, 0], ':', c='gray', lw=.8)
    ax.plot(0, 0, 'r+', ms=14, mew=2); ax.annotate('gripperframe site', (1, 1.5), color='r', fontsize=9)
    xc = (s['neck'] + s['length']/2)*1e3
    ax.plot(xc, -s['depth']*1e3, 'kx'); ax.annotate('dish centre X=80', (xc-12, -s['depth']*1e3-5), fontsize=9)
    ax.set_xlim(-75, 115); ax.set_ylim(-48, 30)
    ax.set_title('side view (spoon frame: X along the neck, Z = concave side); claw axis is 20 deg below the neck')
    ax.set_xlabel('X mm'); ax.set_ylabel('Z mm'); ax.legend(loc='lower right', fontsize=8)
    ax = axs[0, 1]
    silhouette(ax, 0, 1, [1, 0, 3])
    ax.plot(0, 0, 'r+', ms=14, mew=2)
    ax.set_xlim(-75, 115); ax.set_ylim(-28, 85)
    ax.set_title('top view (from the concave side; moving jaw hidden)'); ax.set_xlabel('X mm'); ax.set_ylabel('Y mm')
    # section Y = 0
    ax = axs[1, 0]
    X, Y, Z = axes
    j0 = np.argmin(np.abs(Y))
    for cnt in find_contours(G[:, j0, :].T, 0.):
        ax.fill(X[0] + cnt[:, 1]*a.res, Z[0] + cnt[:, 0]*a.res, color='#d06a3a', alpha=.6, lw=0)
        ax.plot(X[0] + cnt[:, 1]*a.res, Z[0] + cnt[:, 0]*a.res, color='#8a3a1a', lw=.8)
    for v, f, col in ((fsp, ff2, '#3a3f47'), (msp, mf, '#c09020')):
        sec = section(v, f, 1, 0.)
        for sgm in sec:
            ax.plot(sgm[:, 0], sgm[:, 2], color=col, lw=.6)
    ax.plot(0, 0, 'r+', ms=14, mew=2)
    ax.set_aspect('equal'); ax.grid(alpha=.25); ax.set_xlim(-48, 40); ax.set_ylim(-34, 14)
    ax.set_title('section Y = 0: pocket around the fixed jaw (dark), moving jaw on the pad (gold)')
    ax.set_xlabel('X mm'); ax.set_ylabel('Z mm')
    # section across the sleeve at the zip-tie station, in the site frame
    ax = axs[1, 1]
    sx = a.tie_x
    for v, f, col in ((fsp, ff2, '#3a3f47'), (verts, faces, '#d06a3a')):
        vs = info['to_site'](v)
        for sgm in section(vs, f, 0, sx):
            ax.plot(sgm[:, 1], sgm[:, 2], color=col, lw=1)
    for sx2, ls in ((-5., '--'),):
        for v, f, col in ((fsp, ff2, '#3a3f47'), (verts, faces, '#d06a3a')):
            vs = info['to_site'](v)
            for sgm in section(vs, f, 0, sx2):
                ax.plot(sgm[:, 1] + 30, sgm[:, 2], color=col, lw=1, ls=ls)
    ax.text(-12, -12, f'site x = {sx:.0f} (zip-tie slots)', fontsize=9)
    ax.text(20, -12, 'site x = -5 (under the pad)', fontsize=9)
    ax.set_aspect('equal'); ax.grid(alpha=.25)
    ax.set_title('cross-sections normal to the claw axis (site frame y-z; z towards the moving jaw)')
    fig.tight_layout()
    fig.savefig(out/f'{name}.png', dpi=100)
    plt.close(fig)


def section(v, f, ai, c):
    """Plane section of a mesh (axis ai = c): list of 2-point segments."""
    T = v[f]
    sv = T[..., ai] - c
    allp = []
    cross = ((sv[:, 0]*sv[:, 1] < 0).astype(int) + (sv[:, 1]*sv[:, 2] < 0) + (sv[:, 2]*sv[:, 0] < 0)) == 2
    for tri, s_ in zip(T[cross], sv[cross]):
        pts = []
        for i, j in ((0, 1), (1, 2), (2, 0)):
            if s_[i]*s_[j] < 0:
                tt = s_[i]/(s_[i]-s_[j])
                pts.append(tri[i] + tt*(tri[j]-tri[i]))
        allp.append(np.array(pts))
    return allp


if __name__ == '__main__':
    sys.exit(main())
