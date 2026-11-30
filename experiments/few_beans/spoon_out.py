"""Spoon arm out of the bowl after an aborted trace: straight up 5 cm (orientation may relax), then the checked route
to the observe (reset) pose. Prints where it is first."""
import sys, json, yaml
from pathlib import Path
import numpy as np
ROOT = Path(__import__('os').environ.get('FEEDING_ROOT', Path.home()/'feeding')); sys.path[:0] = [str(ROOT/'src')]
from feeding.rekep.environment import ReKepSO101Env
from feeding.scoop import real
from feeding.scoop.controller import Planner
from feeding.scoop.scene import ScoopScene, load_config
from feeding.scoop.solver import SpoonIK
rc = json.loads((ROOT/'config/scoop_real.json').read_text())
cfg = load_config(); cfg['bowl_profile'] = rc.get('bowl_profile', cfg['bowl_profile']); cfg['spoon'].update(rc['spoon'])
if rc.get('fingertip_to_dish_center'):
    cfg['spoon']['neck'] = rc['fingertip_to_dish_center'] - cfg['spoon']['length']/2
cfg['bowl_center_xy'] = [.37, -.04]; cfg['beans']['settle_seconds'] = .01
geo = ScoopScene(cfg, seed=0, n_beans=1, cache_dir=ROOT/'outputs/scoop_sim/placement_cache')
env = ReKepSO101Env(yaml.safe_load((ROOT/'src/feeding/rekep/configs/config.yaml').read_text())['env'], execute=True, hardware=True)
env.reset(unfold=False)                       # connect + torque on where it is; no motion
q = np.asarray(env.get_arm_joint_positions(), float)[:5]; jaw = float(env.get_command_jaw())
jm = float(np.clip(jaw, *env.kinematics.joint_limits_rad[-1]))
ik = SpoonIK(geo.spoon, jm); ik.bounds = env.kinematics.joint_limits_rad[:5]
tip, R = ik.fk(q); home = np.asarray(env.reset_joints[:5], float)
print(f'[out] spoon arm at {np.round(np.degrees(q), 1).tolist()} deg, tip {np.round(tip*1e3).tolist()} mm; reset {np.round(np.degrees(home), 1).tolist()}', flush=True)
if np.max(np.abs(q - home)) < np.radians(3):
    print('[out] already at the reset pose'); sys.exit()
best = None
for up in (.06, .05, .04, .03):
    q_up, pe, ae = ik.solve(tip + [0, 0, up], R[:, 0], R[:, 2], q)
    if pe < .005 and ae < 15:
        best = (up, q_up, pe, ae); break
if best is None:
    raise SystemExit('[out] no pose straight above: leaving it holding; move it by hand-guided recovery')
up, q_up, pe, ae = best
path = np.array([q + f*(q_up - q) for f in np.linspace(0, 1, 11)])
print(f'[out] straight up {up*100:.0f} cm (orientation {ae:.0f} deg off)', flush=True)
env.execute_path(path, .15, jaw)
limits = env.kinematics.joint_limits_rad
model_clear = lambda qq: float(np.min(env.kinematics.clearances(np.r_[qq, jm])))
clear = real.Clearance(Planner(geo), ik)
for p in real.route(clear, env.get_arm_joint_positions(), home, limits, rc['transit_clearance'], model_clear):
    env.execute_path(np.atleast_2d(p), rc.get('travel_speed', .25), jaw)
print('[out] at the reset pose', np.round(np.degrees(env.get_arm_joint_positions()), 1).tolist(), flush=True)
