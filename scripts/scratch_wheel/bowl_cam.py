"""Bowl tilt check from the ZED (+ RealSense): SAM bowl mask now vs a baseline capture.
   python bowl_cam.py TAG BASE_TAG --zed-px X Y --rs-px X Y   prints IoU with the baseline and how far the mask's
   bottom edge moved up at its left/right ends (px), and saves outputs/cfg_probe/TAG_bowlcmp_{zed,realsense}.jpg"""
import sys, argparse, cv2, numpy as np, torch
from pathlib import Path
ROOT = Path(__import__('os').environ.get('FEEDING_ROOT', Path.home()/'feeding'))
from PIL import Image
from transformers import Sam2Model, Sam2Processor
ap = argparse.ArgumentParser(); ap.add_argument('tag'); ap.add_argument('base')
ap.add_argument('--zed-px', type=float, nargs=2, required=True); ap.add_argument('--rs-px', type=float, nargs=2, required=True)
a = ap.parse_args()
proc = Sam2Processor.from_pretrained('facebook/sam2.1-hiera-large'); model = Sam2Model.from_pretrained('facebook/sam2.1-hiera-large').to('cuda')


def bowl(bgr, px):
    inp = proc(images=Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)), input_points=[[[[float(px[0]), float(px[1])]]]],
               input_labels=[[[1]]], return_tensors='pt').to('cuda')
    with torch.inference_mode():
        out = model(**inp, multimask_output=True)
    m = proc.post_process_masks(out.pred_masks.cpu(), inp['original_sizes'])[0][0].numpy() > 0
    sc = out.iou_scores[0, 0].float().cpu().numpy(); area = m.sum((1, 2))
    return m[max(range(3), key=lambda k: sc[k] + (area[k] > 2000))]


for name, px in (('zed', a.zed_px), ('realsense', a.rs_px)):
    A = np.load(ROOT/f'outputs/cfg_probe/{a.base}.npz')[f'{name}_bgr']; B = np.load(ROOT/f'outputs/cfg_probe/{a.tag}.npz')[f'{name}_bgr']
    ma, mb = bowl(A, px), bowl(B, px)
    iou = (ma & mb).sum()/(ma | mb).sum()
    xs = np.nonzero(ma.any(0))[0]; x0, x1 = xs.min(), xs.max(); w = x1 - x0
    def bottom(m, lo, hi):
        cols = [np.nonzero(m[:, x])[0].max() for x in range(lo, hi) if m[:, x].any()]
        return np.mean(cols) if cols else np.nan
    def top(m, lo, hi):
        cols = [np.nonzero(m[:, x])[0].min() for x in range(lo, hi) if m[:, x].any()]
        return np.mean(cols) if cols else np.nan
    L, R = (x0 + int(.15*w), x0 + int(.3*w)), (x1 - int(.3*w), x1 - int(.15*w))
    print(f'{name}: IoU vs {a.base} {iou:.3f}; bottom edge up by left {bottom(ma, *L) - bottom(mb, *L):+.1f} px, right '
          f'{bottom(ma, *R) - bottom(mb, *R):+.1f} px; rim up by left {top(ma, *L) - top(mb, *L):+.1f}, right {top(ma, *R) - top(mb, *R):+.1f} px '
          f'(bowl {w} px wide)')
    vis = B.copy(); ca, _ = cv2.findContours(ma.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    cb, _ = cv2.findContours(mb.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    cv2.drawContours(vis, ca, -1, (255, 255, 0), 1); cv2.drawContours(vis, cb, -1, (0, 255, 0), 1)
    ys, xs2 = np.nonzero(mb); c = (int(xs2.mean()), int(ys.mean())); h = int(.9*w)
    crop = vis[max(c[1]-h, 0):c[1]+h, max(c[0]-h, 0):c[0]+h]
    cv2.imwrite(str(ROOT/f'outputs/cfg_probe/{a.tag}_bowlcmp_{name}.jpg'), cv2.resize(crop, None, fx=3 if name == 'zed' else 2, fy=3 if name == 'zed' else 2))
