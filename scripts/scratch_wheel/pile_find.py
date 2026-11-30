"""Bean pile centre in the SPOON frame: SAM mask on a RealSense frame (perception-server snap npz), back-projected with
the scoop code's camera calibration (external_camera.json).   python pile_find.py TAG X Y    (X Y = a pixel on the pile)"""
import sys, json, cv2, numpy as np, torch
from pathlib import Path
ROOT = Path(__import__('os').environ.get('FEEDING_ROOT', Path.home()/'feeding')); sys.path[:0] = [str(ROOT/'src')]
from feeding.scoop import real
from PIL import Image
from transformers import Sam2Model, Sam2Processor
tag, x, y = sys.argv[1], float(sys.argv[2]), float(sys.argv[3])
src = Path(tag) if tag.endswith('.npz') else ROOT/f'outputs/cfg_probe/{tag}.npz'
z = np.load(src)
if 'realsense_bgr' in z:
    bgr, D = z['realsense_bgr'], z['realsense_depth']
else:                                                   # a scoop_real obs.npz (RGB + depth from the same RealSense)
    bgr, D = cv2.cvtColor(z['rgb'], cv2.COLOR_RGB2BGR), z['depth']
tag = Path(tag).parent.name if tag.endswith('.npz') else tag
cal = json.loads((ROOT/'config/calibration/external_camera.json').read_text())
K, T = np.array(cal['intrinsics']), np.array(cal['T_base_camera'])
proc = Sam2Processor.from_pretrained('facebook/sam2.1-hiera-large'); model = Sam2Model.from_pretrained('facebook/sam2.1-hiera-large').to('cuda')
inp = proc(images=Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)), input_points=[[[[x, y]]]], input_labels=[[[1]]], return_tensors='pt').to('cuda')
with torch.inference_mode():
    out = model(**inp, multimask_output=True)
m = proc.post_process_masks(out.pred_masks.cpu(), inp['original_sizes'])[0][0].numpy() > 0
sc = out.iou_scores[0, 0].float().cpu().numpy(); area = m.sum((1, 2))
ok = [k for k in np.argsort(-sc) if 150 < area[k] < 6000]                # a pile, not the whole bowl
mask = m[ok[0] if ok else int(np.argmax(sc))]
v, u = np.nonzero(mask & (D > 0))                                       # mask pixels -> spoon frame
d = D[v, u]
C = np.c_[(u - K[0, 2])/K[0, 0]*d, (v - K[1, 2])/K[1, 1]*d, d]
pts = C @ T[:3, :3].T + T[:3, 3]
c = np.median(pts, 0); top = np.percentile(pts[:, 2], 90)
print(f'pile mask {mask.sum()} px (areas {area.tolist()}, scores {np.round(sc, 2).tolist()}); centre (spoon frame) '
      f'{np.round(c, 3).tolist()} m, surface ~{top*1e3:.0f} mm; extent x {np.ptp(pts[:, 0])*1e3:.0f} mm, y {np.ptp(pts[:, 1])*1e3:.0f} mm')
vis = bgr.copy(); cnt, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
cv2.drawContours(vis, cnt, -1, (0, 255, 0), 1)
Tcb = np.linalg.inv(T); cc = Tcb[:3, :3] @ c + Tcb[:3, 3]
cv2.drawMarker(vis, (int(K[0, 0]*cc[0]/cc[2] + K[0, 2]), int(K[1, 1]*cc[1]/cc[2] + K[1, 2])), (255, 0, 255), cv2.MARKER_CROSS, 12, 2)
cv2.imwrite(str(ROOT/f'outputs/cfg_probe/{tag}_pile.jpg'), cv2.resize(vis[230:420, 330:560], None, fx=3, fy=3))
Path('/tmp/pile.json').write_text(json.dumps(dict(centre=c.tolist(), surface_z=float(top), tag=tag)))
