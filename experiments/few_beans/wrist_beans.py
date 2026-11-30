"""The bean pile in a wrist-camera frame: SAM (one encoder pass, a grid of point prompts) -> keep the textured masks
(beans: image gradient 44-145; the smooth bowl, the black spoon and the table 10-35), union them, keep the largest
blob (the pooled pile; drops the thread / rim slivers). Offline test: python wrist_beans.py RUN..."""
import json, sys, time, urllib.request
from pathlib import Path
import numpy as np, cv2


DISH_PX = (335, 195)    # a prompt inside the dish (rigid to the camera: the dish sits here in every frame, 640x480)
# the spoon's axis in the image (neck -> dish, unit): the camera is rigid to the spoon, so it is fixed. Measured Nov 29
# from the dish+neck SAM mask's long axis in runs 174012 / 174320 (both (0.18, -0.98)); the mask often lacks the neck
SPOON_AXIS = np.array([.18, -.98])/np.hypot(.18, .98)


def bean_mask(npz, min_tex=40., step=40, v_max=330, prev=None):
    """npz: a file with 'rgb' (the server reads it). Returns (pile mask, pile centroid (u, v) or None, dish centroid
    or None, dish mask or None). The dish: of SAM's masks at DISH_PX, the darkest dish-sized one (black print).
    prev: the pile mask of the previous frame (spoon moved <= ~1-4 cm since): keep the blob overlapping it, not the
    largest (Nov 29, 175705: the white thread at the bowl's edge became the largest blob after a probe).
    Masks over 15 % whitish (S < 90, V > 170: the thread; beans and the red bowl ~0) are dropped."""
    rgb = np.load(npz)['rgb']; H, W = rgb.shape[:2]
    g = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype(float)
    grad = np.hypot(cv2.Sobel(g, cv2.CV_64F, 1, 0), cv2.Sobel(g, cv2.CV_64F, 0, 1))
    pts = ';'.join([f'{DISH_PX[0]},{DISH_PX[1]}'] + [f'{u},{v}' for v in range(step//2, v_max, step) for u in range(step//2, W, step)])
    with urllib.request.urlopen(f'http://127.0.0.1:8765/segment?npz={npz}&pts={pts}', timeout=60) as r:
        ms = np.unpackbits(np.load(json.loads(r.read())['masks']), axis=-1)[..., :W].astype(bool)
    dm = [m for m in ms[0] if 3000 < m.sum() < 40000]
    dish = dmask = None
    if dm:
        m = min(dm, key=lambda m: g[m].mean())
        if g[m].mean() < 60:
            v, u = np.nonzero(m); dish, dmask = np.array([u.mean(), v.mean()]), m
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    white = (hsv[..., 1] < 90) & (hsv[..., 2] > 170)
    acc = np.zeros((H, W), bool)
    for m in ms[1:].reshape(-1, H, W):
        if not 300 < m.sum() < .25*H*W:
            continue
        core = cv2.erode(m.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
        if core.sum() > 100 and grad[core].mean() > min_tex and white[m].mean() < .15:
            acc |= m
    n, lab, st, _ = cv2.connectedComponentsWithStats(acc.astype(np.uint8))
    if n < 2:
        return acc, None, dish, dmask
    if prev is not None:                                   # the blob overlapping the last pile (grown by 60 px)
        near = cv2.dilate(prev.astype(np.uint8), np.ones((121, 121), np.uint8)) > 0
        ov = np.bincount(lab[near].ravel(), minlength=n)[1:]
        k = 1 + int(np.argmax(ov)) if ov.max() > 0 else 1 + int(np.argmax(st[1:, cv2.CC_STAT_AREA]))
    else:
        k = 1 + int(np.argmax(st[1:, cv2.CC_STAT_AREA]))
    pile = lab == k
    if pile.sum() < 1000:
        return pile, None, dish, dmask
    v, u = np.nonzero(pile)
    return pile, np.array([u.mean(), v.mean()]), dish, dmask


if __name__ == '__main__':
    root = Path(__file__).resolve().parents[2]/'outputs/few_beans/real/2026-11-29'
    for run in sys.argv[1:]:
        npz = root/run/'keyframes/hover_wrist_rgb.npz'; t = time.time()
        m, c, d, _ = bean_mask(str(npz))
        print(run, f'{time.time() - t:.1f} s', int(m.sum()), c, 'dish', d)
        img = cv2.cvtColor(np.load(npz)['rgb'], cv2.COLOR_RGB2BGR)
        img[m] = (.5*img[m] + .5*np.array([255, 255, 0])).astype(np.uint8)
        if c is not None:
            cv2.circle(img, tuple(int(x) for x in c), 6, (0, 255, 0), -1)
        if d is not None:
            cv2.circle(img, tuple(int(x) for x in d), 6, (0, 0, 255), -1)
        cv2.imwrite(f'/tmp/wbeans_{run}.jpg', img)
