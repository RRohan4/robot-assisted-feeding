#!/usr/bin/env python3
"""Print-in-place roller handle for the bowl: no bolt, no assembly. One print gives a yoke (outer shell) with a roller
already captive inside it. The roller spins on two 45-degree cone pins that stick in from the yoke's cheeks into cone
sockets in the roller's ends. The bowl arm's claw grips the roller, so when the claw lifts, the bowl pivots about the
roller axis instead of twisting in the jaw.

Mounting is left loose on purpose: the yoke's back plate is flat, with a sponge (or foam tape) between it and the bowl
wall, plus two strap slots for a zip tie / velcro strap around the bowl.

Frame (mm): x = roller axis (horizontal, tangent to the bowl wall), y = out from the bowl wall (plate back face at
y = 0), z = up when mounted.

PRINT ORIENTATION: the part's outer face (max y: cheek ends + the roller's small flat) goes on the bed, back plate on
top. Everything then prints without supports: the cones and their sockets are 45 degrees, the back plate bridges the
33 mm between the cheeks, and the cheeks chamfer at 45 degrees up to the plate. After printing, twist the roller to
break it free (the flat that touched the bed is 0.4 mm deep).

  python scripts/make_roller_handle.py     # writes outputs/roller_handle/{roller_handle.stl, preview.png}
Needs trimesh, manifold3d, shapely, rtree, scipy, matplotlib.
"""
import argparse
from pathlib import Path

import numpy as np
import trimesh
from shapely.geometry import Polygon
from trimesh.creation import box, cylinder

ROOT = Path(__file__).resolve().parents[1]
YZX = np.array([[0, 0, 1, 0], [1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 0, 1.]])   # extrusion frame (u, v, w) -> (y, z, x)
Z2X = trimesh.transformations.rotation_matrix(np.pi/2, [0, 1, 0])          # +z axis -> +x axis


def boxc(lo, hi):
    lo, hi = np.asarray(lo, float), np.asarray(hi, float)
    b = box(extents=hi - lo)
    b.apply_translation((lo + hi)/2)
    return b


def frustum_x(r0, r1, length, x0, y, direction, sections=96):
    """Cone frustum along x: radius r0 at x0, r1 at x0 + direction*length, axis at (y, z = 0)."""
    m = trimesh.creation.revolve(np.array([(0, 0), (r0, 0), (r1, length), (0, length), (0, 0)]), sections=sections)
    m.apply_transform(Z2X)
    if direction < 0:
        m.apply_transform(trimesh.transformations.reflection_matrix([0, 0, 0], [1, 0, 0]))
        m.invert() if m.volume < 0 else None
    m.apply_translation([x0, y, 0])
    return m


def bed_y(a):
    return a.axle_y + a.roller_d/2 - a.flat


def yoke(a):
    gap = a.roller_len + 2*a.side_play
    half = gap/2 + a.cheek
    H, R, t, yb = a.plate_h/2, a.cheek_h/2, a.plate_t, bed_y(a)
    yc = t + (H - R)                                                     # 45 deg chamfer from the plate to the nose
    prof = Polygon([(0, -H), (t, -H), (yc, -R), (yb, -R), (yb, R), (yc, R), (t, H), (0, H)])   # (y, z)
    parts = [boxc([-half, 0, -H], [half, t, H])]                         # back plate
    for s in (-1, 1):
        c = trimesh.creation.extrude_polygon(prof, a.cheek)
        c.apply_transform(YZX)
        c.apply_translation([gap/2 if s > 0 else -half, 0, 0])
        parts.append(c)
        # cone pin from the cheek's inner face towards the roller (starts 1 mm inside the cheek so it fuses)
        parts.append(frustum_x(a.pin_r + 1, a.pin_tip_r, a.pin_r - a.pin_tip_r + 1, s*(gap/2 + 1), a.axle_y, -s))
    body = trimesh.boolean.union(parts, engine='manifold')
    cuts = []
    for zs in (-1, 1):                                                   # strap slots through the plate
        z = zs*(H - 5)
        cuts.append(boxc([-a.slot_w/2, -1, z - a.slot_h/2], [a.slot_w/2, t + 1, z + a.slot_h/2]))
    return trimesh.boolean.difference([body] + cuts, engine='manifold')


def roller(a):
    L, r, c = a.roller_len, a.roller_d/2, a.clearance
    m = cylinder(radius=r, height=L, sections=128)
    m.apply_transform(Z2X)
    m.apply_translation([0, a.axle_y, 0])
    # cone sockets: the pin cone grown by the clearance (normal offset c on a 45 deg cone = c*sqrt2 radially)
    cuts = []
    for s in (-1, 1):
        face = s*L/2
        cuts.append(frustum_x(a.pin_r + 1 + c*np.sqrt(2) + 1, a.pin_tip_r, a.pin_r + 2 + c*np.sqrt(2) - a.pin_tip_r,
                              face + s*1, a.axle_y, -s))
    m = trimesh.boolean.difference([m] + cuts, engine='manifold')
    flat = boxc([-L, bed_y(a) - 100, -50], [L, bed_y(a), 50])             # small flat where it touches the bed
    return trimesh.boolean.intersection([m, flat], engine='manifold')


def min_gap(m1, m2, n=20000):
    pts = m2.sample(n)
    return float(np.abs(trimesh.proximity.signed_distance(m1, pts)).min())


def preview(parts, path, a):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection
    fig = plt.figure(figsize=(13, 5))
    views = [(25, 60, 'mounted (grey = bowl wall)'), (0, 0, 'side, roller axis into the page'),
             (-60, 60, 'print orientation: this face on the bed')]
    for i, (el, az, t) in enumerate(views):
        ax = fig.add_subplot(1, 3, i + 1, projection='3d')
        for m, col in parts:
            ax.add_collection3d(Poly3DCollection(m.vertices[m.faces], facecolors=col, linewidths=0, shade=True,
                                                 lightsource=matplotlib.colors.LightSource(45, 45)))
        if i < 2:
            w = a.sponge
            ax.add_collection3d(Poly3DCollection([[(-35, -w, -35), (35, -w, -35), (35, -w, 35), (-35, -w, 35)]],
                                                 facecolor='0.6', alpha=.25))
        ax.set_xlim(-35, 35); ax.set_ylim(-15, 55); ax.set_zlim(-35, 35)
        ax.set_box_aspect((70, 70, 70)); ax.view_init(el, az); ax.set_title(t, fontsize=9)
        ax.set_xlabel('x (roller axis)'); ax.set_ylabel('y (out)'); ax.set_zlabel('z (up)')
    fig.suptitle('Print-in-place bowl roller handle (blue = yoke, orange = roller)')
    fig.tight_layout()
    fig.savefig(path, dpi=130)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--roller-len', type=float, default=32., help='roller length, mm')
    p.add_argument('--roller-d', type=float, default=22., help='roller diameter, mm')
    p.add_argument('--axle-y', type=float, default=28., help='roller axis distance out from the plate back, mm '
                   '(leaves room for a jaw finger between the roller and the bowl)')
    p.add_argument('--clearance', type=float, default=.4, help='print-in-place gap on the cone pins, mm '
                   '(0.3 for a well-tuned printer, 0.5 if it fuses)')
    p.add_argument('--side-play', type=float, default=.5, help='gap between each roller end and its cheek, mm')
    p.add_argument('--pin-r', type=float, default=4., help='cone pin radius at the cheek face, mm')
    p.add_argument('--pin-tip-r', type=float, default=1., help='cone pin tip radius, mm')
    p.add_argument('--cheek', type=float, default=6., help='cheek thickness, mm')
    p.add_argument('--cheek-h', type=float, default=22., help='cheek height at the roller, mm')
    p.add_argument('--plate-h', type=float, default=44., help='back plate height, mm')
    p.add_argument('--plate-t', type=float, default=4.)
    p.add_argument('--flat', type=float, default=.4, help='flat on the roller where it sits on the bed, mm')
    p.add_argument('--slot-w', type=float, default=26., help='strap slot width, mm')
    p.add_argument('--slot-h', type=float, default=3.)
    p.add_argument('--sponge', type=float, default=5., help='sponge thickness (preview only), mm')
    p.add_argument('--out', default=str(ROOT/'outputs/roller_handle'))
    a = p.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    y, r = yoke(a), roller(a)
    assert y.is_watertight and r.is_watertight and y.volume > 0 and r.volume > 0
    if trimesh.boolean.intersection([y, r], engine='manifold').volume > 1e-3:
        raise SystemExit('roller collides with the yoke')
    g = min_gap(y, r)
    if g < .8*min(a.clearance, a.side_play):
        raise SystemExit(f'roller-yoke gap only {g:.2f} mm')
    overlap = a.pin_r - a.pin_tip_r - a.side_play                         # how far the pins reach into the roller
    for f in out.glob('*.stl'):
        f.unlink()
    trimesh.util.concatenate([y, r]).export(out/'roller_handle.stl')
    preview([(y, '#4c78a8'), (r, '#f58518')], out/'preview.png', a)
    print(f'yoke {np.round(y.extents, 1).tolist()} mm, roller {np.round(r.extents, 1).tolist()} mm; '
          f'smallest roller-yoke gap {g:.2f} mm; pins reach {overlap:.1f} mm into the roller; '
          f'roller-to-plate gap {a.axle_y - a.roller_d/2 - a.plate_t:.1f} mm')
    print(f'wrote {out}/roller_handle.stl (one file, two bodies) and preview.png')


if __name__ == '__main__':
    main()
