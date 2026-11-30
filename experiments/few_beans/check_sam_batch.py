"""Check (no robot): the batched SAM call in real_trace.pile() gives the same masks as one request per prompt.

  python experiments/few_beans/check_sam_batch.py outputs/few_beans/real/2026-11-30/172958

Uses the running perception server (port 8765) on a COPY of the run's obs.npz (the server writes <npz>_sam.npy next to
its input). Prompts: the 12 px grid inside a 75 mm circle about the run's bowl centre, as pile() lays them over the rim.
For every prompt and each of SAM's 3 masks: IoU single vs batched. Identical masks -> pile() picks the same mask."""
import json, shutil, sys, tempfile, time, urllib.request
from pathlib import Path
import cv2
import numpy as np

run = Path(sys.argv[1]).resolve()
tmp = Path(tempfile.mkdtemp(prefix='sam_batch_')); npz = tmp/'obs.npz'; shutil.copy(run/'obs.npz', npz)
o = np.load(npz); K, T = o['intrinsics'], o['T_base_camera']; H, W = o['depth'].shape
c = np.array(json.loads((run/'run.json').read_text())['est']['center'])
Ti = np.linalg.inv(T)
px = lambda p: (lambda q: (K[0, 0]*q[0]/q[2] + K[0, 2], K[1, 1]*q[1]/q[2] + K[1, 2]))(Ti[:3, :3] @ p + Ti[:3, 3])
ring = np.array([px(c + .075*np.r_[np.cos(t), np.sin(t), 0]) for t in np.linspace(0, 2*np.pi, 72, endpoint=False)], np.int32)
E = np.zeros((H, W), np.uint8); cv2.fillPoly(E, [ring], 1)
gv, gu = np.mgrid[0:H:12, 0:W:12]; sel = E[gv, gu] > 0
pts = list(zip(gu[sel].tolist(), gv[sel].tolist()))
get = lambda q: json.loads(urllib.request.urlopen(f'http://127.0.0.1:8765/segment?npz={npz}&{q}', timeout=120).read())

t0 = time.time()
single = [np.load(get(f'u={u}&v={v}')['masks']) for u, v in pts]
t_single = time.time() - t0
t0 = time.time()
MS = np.unpackbits(np.load(get('pts=' + ';'.join(f'{u},{v}' for u, v in pts))['masks']), axis=-1, count=W).astype(bool)
t_batch = time.time() - t0

iou = np.array([[(a & b).sum()/max((a | b).sum(), 1) for a, b in zip(s, m)] for s, m in zip(single, MS)])
diff = np.array([[(a ^ b).sum() for a, b in zip(s, m)] for s, m in zip(single, MS)])
print(f'{len(pts)} prompts; one request each {t_single:.1f} s, one batched request {t_batch:.1f} s')
print(f'masks shape single {single[0].shape} x {len(single)}, batched {MS.shape}')
print(f'IoU single vs batched: min {iou.min():.4f}, median {np.median(iou):.4f}; differing pixels max {diff.max()}, '
      f'masks identical {int((diff == 0).sum())} of {diff.size}')
print('SAME' if iou.min() > .99 else 'DIFFERENT: look before using the batched call')
shutil.rmtree(tmp)
