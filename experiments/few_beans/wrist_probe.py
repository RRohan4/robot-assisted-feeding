"""Offline (scratch, Nov 29): project the spoon dish into saved 640x480 wrist frames, under two guesses of how
640x480 relates to the 1280x720 calibration: (a) scaled, (b) centre 960x720 crop scaled."""
import json, sys
from pathlib import Path
import numpy as np, cv2
sys.path[:0] = [str(Path(__file__).resolve().parents[2]/'src')]
from feeding.scoop.scene import ScoopScene, load_config
from feeding.scoop.wrist import SpoonView, spoon_model_points
ROOT = Path(__file__).resolve().parents[2]
cfg = load_config(); cfg['beans']['settle_seconds'] = .01
geo = ScoopScene(cfg, seed=0, n_beans=1, cache_dir=ROOT/'outputs/scoop_sim/placement_cache')
he = json.loads((ROOT/'config/calibration/wrist_hand_eye.json').read_text()); I = he['intrinsics']
v = SpoonView(geo.spoon, he['T_gripper_camera'], I['camera_matrix'], I['distortion_coefficients'], (1280, 720))
dish, neck = spoon_model_points(geo.spoon)
P = v.project(dish); tip = v.project(geo.spoon.tip[None])
print('dish px (1280x720) centre', P.mean(0).round(1), 'tip', tip.round(1))
for run in sys.argv[1:]:
    img = cv2.imread(str(ROOT/f'outputs/few_beans/real/2026-11-29/{run}/keyframes/1_hover_wrist.jpg'))
    for P_, col in ((P*[.5, 480/720], (0, 255, 0)), ((P - [160, 0])*2/3, (255, 0, 0))):
        h = cv2.convexHull(P_.astype(np.float32)).astype(np.int32)
        cv2.polylines(img, [h], True, col, 2)
    cv2.imwrite(f'/tmp/wprobe_{run}.jpg', img)
