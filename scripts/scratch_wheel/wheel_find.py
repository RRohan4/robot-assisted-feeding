"""Find the taped wheel in the BOWL-ARM frame with SAM 2 (RealSense + ZED) and the two-camera calibration.
   python wheel_find.py TAG [--seed X Y Z]   uses outputs/cfg_probe/TAG.npz from look.py (both images + depths)
Seed: a rough arm-frame point on the wheel (default: 5 cm below the claw tip at capture time).
Writes /tmp/wheel_arm.json: table plane, wheel centre, top of the tyre, axle (radial) and tangent, all arm frame;
and outputs/cfg_probe/TAG_wheel_{realsense,zed}.jpg (mask, top point, centre)."""
import sys, json, argparse, cv2, numpy as np, torch
from pathlib import Path
ROOT = Path(__import__('os').environ.get('FEEDING_ROOT', Path.home()/'feeding')); sys.path[:0] = [str(ROOT/'src')]
from feeding import bowl_arm as BA, two_camera as tc
from PIL import Image
from transformers import Sam2Model, Sam2Processor

ap = argparse.ArgumentParser(); ap.add_argument('tag'); ap.add_argument('--seed', type=float, nargs=3)
ap.add_argument('--bowl-rs-px', type=float, nargs=2)
ap.add_argument('--bowl-zed-px', type=float, nargs=2)
ap.add_argument('--zed-px', type=float, nargs=2)
ap.add_argument('--rs-px', type=float, nargs=2, help='seed pixel on the wheel in the RealSense image')
a = ap.parse_args()
z = np.load(ROOT/f'outputs/cfg_probe/{a.tag}.npz')
cal = json.loads((BA.CALIBRATION_DIR/'realsense_bowlarm.json').read_text())
off = np.array(cal['bowl_arm_joint_offsets_deg'])
rs, zed = tc.load(); cams = dict(realsense=rs, zed=zed)
kin = BA.arm_kinematics(None, table=False)
q = z['q'].copy(); q[:5] += np.deg2rad(off)
tip = BA.tip_position(kin, q)

# table plane from RealSense depth (robust: points near the expected table height, iterated)
D = z['realsense_depth']; H, W = D.shape; v, u = np.mgrid[:H, :W]; ok = D > 0
P = rs.point(np.c_[u[ok], v[ok]], D[ok]); n, d = np.array([0, 0, 1.]), .038
for thr in (.03, .01, .005, .003):
    sel = np.abs(P @ n + d) < thr
    n, d = tc.fit_plane(P[sel])
up = n
print(f'table normal {np.round(n, 3).tolist()}, {np.degrees(np.arccos(n[2])):.1f} deg from arm z, table at z ~ {-d/n[2]:.3f} under the base')
seed = np.array(a.seed) if a.seed else tip - .05*up
proc = Sam2Processor.from_pretrained('facebook/sam2.1-hiera-large')
model = Sam2Model.from_pretrained('facebook/sam2.1-hiera-large').to('cuda')


def sam(bgr, xy):
    inp = proc(images=Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)), input_points=[[[[float(xy[0]), float(xy[1])]]]],
               input_labels=[[[1]]], return_tensors='pt').to('cuda')
    with torch.inference_mode():
        out = model(**inp, multimask_output=True)
    m = proc.post_process_masks(out.pred_masks.cpu(), inp['original_sizes'])[0][0].numpy() > 0
    return m, out.iou_scores[0, 0].float().cpu().numpy()


def pick(m, sc, lo, hi):
    frac = m.sum((1, 2))/m[0].size
    good = [i for i in np.argsort(-sc) if lo < frac[i] < hi]
    return m[good[0] if good else int(np.argmax(sc))]


masks = {}
s_rs = np.array(a.rs_px) if a.rs_px else rs.project(seed)[0][0]
m, sc = sam(z['realsense_bgr'], s_rs)
print(f'realsense: seed px {np.round(s_rs).tolist()}, masks area {m.sum((1, 2)).tolist()} score {np.round(sc, 2).tolist()}')
masks['realsense'] = pick(m, sc, 1.5e-3, 2e-2)
mk0 = masks['realsense'] & (D > 0)
c3 = np.median(rs.point(np.c_[u[mk0], v[mk0]], D[mk0]), 0)
s_z = np.array(a.zed_px) if a.zed_px else zed.project(c3)[0][0]
print('RealSense-depth centroid projects to ZED px', np.round(zed.project(c3)[0][0]).tolist())
m, sc = sam(z['zed_bgr'], s_z)
print(f'zed: seed px {np.round(s_z).tolist()}, masks area {m.sum((1, 2)).tolist()} score {np.round(sc, 2).tolist()}')
masks['zed'] = pick(m, sc, 2e-4, 4e-3)

# 3D from RealSense depth on the mask (eroded so edge pixels don't bleed into the background)
mk = cv2.erode(masks['realsense'].astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool) & (D > 0)
Pw = rs.point(np.c_[u[mk], v[mk]], D[mk])
h = Pw @ n + d
Pw, h = Pw[np.abs(h - np.median(h)) < .04], h[np.abs(h - np.median(h)) < .04]
cen_h = Pw.mean(0)
fn, _ = tc.fit_plane(Pw)                                    # the visible face -> its normal = axle (made horizontal)
ax = fn - (fn @ up)*up; ax /= np.linalg.norm(ax)
if ax @ (rs.center - cen_h) < 0: ax = -ax                   # axle points towards the RealSense
tan = np.cross(up, ax); tan /= np.linalg.norm(tan)
top_h = np.percentile(h, 98)
# ZED top: highest mask pixel column-centre cast onto the vertical plane through the wheel face
mz = masks['zed']; ys, xs = np.nonzero(mz); top_px = np.array([xs[ys <= ys.min() + 2].mean(), ys.min()])
top_z = tc.ray_plane(zed, top_px, ax, -ax @ cen_h)[0]
# RS top pixel, triangulated with the ZED top pixel (silhouette tops: approximately the same point)
ys, xs = np.nonzero(masks['realsense']); top_rs_px = np.array([xs[ys <= ys.min() + 1].mean(), ys.min()])
top_tri, gap = tc.triangulate(rs, top_rs_px, zed, top_px)
cz = np.array(np.nonzero(masks['zed'])[::-1]).mean(1); cr = np.array(np.nonzero(masks['realsense'])[::-1]).mean(1)
cen_tri, cgap = tc.triangulate(rs, cr, zed, cz)
print(f'mask centroids: RS px {np.round(cr).tolist()} ZED px {np.round(cz).tolist()} -> triangulated {np.round(cen_tri[0], 4).tolist()} '
      f'({(cen_tri[0] @ n + d)*1e3:.0f} mm up, ray gap {cgap[0]*1e3:.1f} mm); RS-depth face centroid {np.round(cen_h, 4).tolist()} ({(cen_h @ n + d)*1e3:.0f} mm up)')
print(f'wheel face points {len(Pw)}; axle (horizontal) {np.round(ax, 3).tolist()}, tangent {np.round(tan, 3).tolist()}')
print(f'tyre top height above table: RealSense depth {top_h*1e3:.0f} mm, ZED ray on face plane {(top_z @ n + d)*1e3:.0f} mm, '
      f'triangulated silhouette tops {(top_tri[0] @ n + d)*1e3:.0f} mm (ray gap {gap[0]*1e3:.1f} mm)')
r = .024
bowl = None
if a.bowl_rs_px and a.bowl_zed_px:
    mb = {}
    for name, cam, px in (('realsense', rs, a.bowl_rs_px), ('zed', zed, a.bowl_zed_px)):
        m, sc = sam(z[f'{name}_bgr'], px); mb[name] = pick(m, sc, 3e-3, .2)
    # rim top: the topmost mask pixels in each view are (approximately) the far rim; centre from the mask centroids
    cb = [np.array(np.nonzero(mb[k])[::-1]).mean(1) for k in ('realsense', 'zed')]
    bc, bg = tc.triangulate(rs, cb[0], zed, cb[1])
    bowl = bc[0]
    print(f'bowl mask centroids triangulated {np.round(bowl, 4).tolist()} ({(bowl @ n + d)*1e3:.0f} mm up, gap {bg[0]*1e3:.1f} mm); '
          f'wheel-bowl horizontal distance {np.linalg.norm((cen_tri[0]-bowl) - ((cen_tri[0]-bowl) @ n)*n)*1e3:.0f} mm')
    for name in ('realsense', 'zed'):
        masks[name + '_bowl'] = mb[name]
top = top_tri[0] if gap[0] < .008 else top_z
centre = top - r*up
centre = centre + ((cen_h - centre) @ ax)*ax * 0          # keep the triangulated position along the axle too
out = dict(frame='bowl arm base', table_normal=n.tolist(), table_offset=float(d), top=top.tolist(), centre=centre.tolist(),
           axle=ax.tolist(), tangent=tan.tolist(), face_centroid=cen_h.tolist(), top_rs_depth_h=float(top_h),
           top_zed_plane=top_z.tolist(), top_tri=top_tri[0].tolist(), tri_gap=float(gap[0]), centre_tri=cen_tri[0].tolist(), centre_tri_gap=float(cgap[0]),
           bowl_tri=None if bowl is None else bowl.tolist(), src=a.tag)
Path('/tmp/wheel_arm.json').write_text(json.dumps(out, indent=1))
print('top (arm frame)', np.round(top, 4).tolist(), f'{(top @ n + d)*1e3:.0f} mm up; centre', np.round(centre, 4).tolist())
for name, cam in cams.items():
    img = z[f'{name}_bgr'].copy(); img[masks[name]] = (.5*img[masks[name]] + [0, 0, 127]).astype(np.uint8)
    for p, col in ((top, (0, 255, 255)), (centre, (255, 255, 0)), (seed, (255, 0, 255))):
        cv2.circle(img, tuple(int(x) for x in cam.project(p)[0][0]), 4, col, -1)
    e = cam.project(np.array([centre + r*(np.cos(t)*tan + np.sin(t)*up) for t in np.linspace(0, 2*np.pi, 40)]))[0]
    cv2.polylines(img, [e.astype(np.int32)], True, (0, 255, 0), 1)
    c = np.clip(cam.project(centre)[0][0], 0, np.array(img.shape[1::-1]) - 1).astype(int); hh = 70 if name == 'realsense' else 100
    cv2.imwrite(str(ROOT/f'outputs/cfg_probe/{a.tag}_wheel_{name}.jpg'),
                cv2.resize(img[max(c[1]-hh, 0):c[1]+hh, max(c[0]-hh, 0):c[0]+hh], None, fx=3, fy=3, interpolation=cv2.INTER_CUBIC))
