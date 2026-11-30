"""Spoon arm: move the claw straight up by DZ m, slowly, from the servos' CURRENT GOALS (no re-latch: latching to the
present pose lets the loaded arm sag). The spoon may tilt up to MAXROT deg.   python lift_spoon.py [DZ] [MAXROT]"""
import sys, yaml, numpy as np
from pathlib import Path
ROOT = Path(__import__('os').environ.get('FEEDING_ROOT', Path.home()/'feeding')); sys.path[:0] = [str(ROOT/'src')]
from feeding.rekep.environment import ReKepSO101Env
from feeding.pickup.adapters.mujoco_model import JOINT_NAMES
from feeding import bowl_arm as BA
dz = float(sys.argv[1]) if len(sys.argv) > 1 else .025
maxrot = float(sys.argv[2]) if len(sys.argv) > 2 else 8.
env = ReKepSO101Env(yaml.safe_load((ROOT/'src/feeding/rekep/configs/config.yaml').read_text())['env'], execute=True, hardware=True)
r = env.robot
r.connect(); env._limit_to_hardware()
from feeding.pickup.adapters.so101_hardware import motor_to_model
g = r.reader.robot.bus.sync_read('Goal_Position', num_retry=2)
q_goal = np.r_[motor_to_model([g[n] for n in JOINT_NAMES[:5]], r.offsets), r.jaw_to_model(g['gripper'])]
r.last = q_goal.copy(); r.enabled = True
q_meas = r.joint_positions()
print(f'[lift] goal vs measured (deg): {np.round(np.degrees(q_goal[:5] - q_meas[:5]), 1).tolist()}', flush=True)
kin = BA.TCPKinematics(env.kinematics, np.zeros(3)); lim = np.array(env.kinematics.joint_limits_rad, float)
T0 = kin.T_base_gripper(q_goal); path, pe, ae, q = [], 0., 0., q_goal[:5].copy()
for f in np.linspace(0, 1, int(dz/.004) + 2)[1:]:
    q, e, a_ = BA.ik_pose(kin, q, T0[:3, 3] + [0, 0, f*dz], T0[:3, :3], lim, q_goal[5], rot_weight=.2)
    path.append(q); pe, ae = max(pe, e), max(ae, a_)
print(f'[lift] {dz*1e3:.0f} mm up from the goal pose: IK worst {pe*1e3:.1f} mm / spoon tilts {ae:.1f} deg', flush=True)
if pe > .003 or ae > maxrot:
    sys.exit('IK off: not moving')
env.execute_path(np.array(path), .1, q_goal[5])
print(f'[lift] done; claw z {env.get_ee_pose()[2, 3]*1e3:.0f} mm', flush=True)
