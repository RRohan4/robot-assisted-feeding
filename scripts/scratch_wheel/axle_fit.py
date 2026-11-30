"""Wheel axle from both silhouettes: a disc (radius R, centre = triangulated wheel centre, refined) with normal at
azimuth/elevation; pick the one whose projections best overlap the SAM masks (IoU summed over both cameras).
   python axle_fit.py TAG --rs-px X Y --zed-px X Y     updates /tmp/wheel_arm.json: axle, centre_fit"""
import sys, json, argparse, cv2, numpy as np, torch
from pathlib import Path
ROOT = Path(__import__('os').environ.get('FEEDING_ROOT', Path.home()/'feeding')); sys.path[:0] = [str(ROOT/'src')]
from feeding import two_camera as tc
from PIL import Image
from transformers import Sam2Model, Sam2Processor
from scipy.optimize import minimize
ap = argparse.ArgumentParser(); ap.add_argument('tag'); ap.add_argument('--rs-px', type=float, nargs=2, required=True)
ap.add_argument('--zed-px', type=float, nargs=2, required=True); ap.add_argument('--r', type=float, default=.024)
a = ap.parse_args()
z = np.load(ROOT/f'outputs/cfg_probe/{a.tag}.npz'); W = json.loads(Path('/tmp/wheel_arm.json').read_text())
rs, zed = tc.load(); cams = dict(realsense=rs, zed=zed); up = np.array(W['table_normal'])
proc = Sam2Processor.from_pretrained('facebook/sam2.1-hiera-large'); model = Sam2Model.from_pretrained('facebook/sam2.1-hiera-large').to('cuda')
masks = {}
for name, px in (('realsense', a.rs_px), ('zed', a.zed_px)):
    bgr = z[f'{name}_bgr']
    inp = proc(images=Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)), input_points=[[[[float(px[0]), float(px[1])]]]],
               input_labels=[[[1]]], return_tensors='pt').to('cuda')
    with torch.inference_mode():
        out = model(**inp, multimask_output=True)
    m = proc.post_process_masks(out.pred_masks.cpu(), inp['original_sizes'])[0][0].numpy() > 0
    sc = out.iou_scores[0, 0].float().cpu().numpy(); area = m.sum((1, 2))
    i = max(range(3), key=lambda k: sc[k] - (area[k] > 8000)*10)
    masks[name] = m[i]; print(name, 'mask areas', area.tolist(), 'scores', np.round(sc, 2).tolist(), '->', i)
e1 = np.cross(up, [1., 0, 0]); e1 /= np.linalg.norm(e1); e2 = np.cross(up, e1)
t = np.linspace(0, 2*np.pi, 72, endpoint=False)


def disc_mask(cam, shape, c, nrm):
    b1 = np.cross(nrm, up if abs(nrm @ up) < .9 else e1); b1 /= np.linalg.norm(b1); b2 = np.cross(nrm, b1)
    P = c + a.r*(np.cos(t)[:, None]*b1 + np.sin(t)[:, None]*b2)
    uv = cam.project(P)[0]; m = np.zeros(shape, np.uint8)
    cv2.fillPoly(m, [np.round(uv).astype(np.int32)], 1); return m.astype(bool)


def cost(x):
    az, el, dx, dy, dz = x
    nrm = np.cos(el)*(np.cos(az)*e1 + np.sin(az)*e2) + np.sin(el)*up
    c = np.array(W['centre_tri']) + [dx, dy, dz]
    s = 0
    for name, cam in cams.items():
        M = masks[name]; D = disc_mask(cam, M.shape, c, nrm)
        s += (M & D).sum()/max((M | D).sum(), 1)
    return -s/2
best = None
for az in np.deg2rad(np.arange(0, 180, 10)):
    for el in np.deg2rad([-20, 0, 20]):
        r = minimize(cost, [az, el, 0, 0, 0], method='Nelder-Mead', options=dict(xatol=1e-4, fatol=1e-4, maxiter=400,
                     initial_simplex=None))
        if best is None or r.fun < best.fun: best = r
az, el, dx, dy, dz = best.x
nrm = np.cos(el)*(np.cos(az)*e1 + np.sin(az)*e2) + np.sin(el)*up
c = np.array(W['centre_tri']) + [dx, dy, dz]
print(f'best IoU {-best.fun:.3f}: axle {np.round(nrm, 3).tolist()} (elevation {np.degrees(el):.0f} deg), centre {np.round(c, 4).tolist()} '
      f'(moved {np.round(np.array([dx, dy, dz])*1e3, 1).tolist()} mm)')
u_old = np.array(W['centre_tri']) - np.array(W['bowl_tri']); u_old -= (u_old @ up)*up; u_old /= np.linalg.norm(u_old)
print(f'axle vs bowl-radial direction: {np.degrees(np.arccos(abs(nrm @ u_old))):.0f} deg')
W.update(axle_fit=nrm.tolist(), centre_fit=c.tolist(), axle_iou=float(-best.fun)); Path('/tmp/wheel_arm.json').write_text(json.dumps(W, indent=1))
for name, cam in cams.items():
    img = z[f'{name}_bgr'].copy(); M = masks[name]; D = disc_mask(cam, M.shape, c, nrm)
    img[M] = (.6*img[M] + [0, 0, 100]).astype(np.uint8)
    cnt, _ = cv2.findContours(D.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE); cv2.drawContours(img, cnt, -1, (0, 255, 0), 1)
    a0, a1 = cam.project(np.array([c, c + .04*nrm]))[0].astype(int); cv2.arrowedLine(img, tuple(a0), tuple(a1), (255, 255, 0), 1)
    k = a0; hh = 50 if name == 'realsense' else 60
    cv2.imwrite(str(ROOT/f'outputs/cfg_probe/axlefit_{name}.jpg'), cv2.resize(img[k[1]-hh:k[1]+hh, k[0]-hh:k[0]+hh], None, fx=4, fy=4, interpolation=cv2.INTER_CUBIC))
