"""Spoon arm: retrace a trial's scoop path BACKWARDS from the nearest waypoint to its start, then move back toward the
spoon-arm base and up, then fold to rest. Builds on the servos' current goals (no re-latch).
   python back_out.py TRIAL.json [--no-rest]"""
import sys, json, yaml, numpy as np
from pathlib import Path
ROOT = Path(__import__('os').environ.get('FEEDING_ROOT', Path.home()/'feeding')); sys.path[:0] = [str(ROOT/'src')]
from feeding.rekep.environment import ReKepSO101Env
from feeding.pickup.adapters.mujoco_model import JOINT_NAMES
from feeding.pickup.adapters.so101_hardware import motor_to_model
from feeding import bowl_arm as BA
tr = json.loads(Path(sys.argv[1]).read_text()); Q = np.asarray(tr['Q'], float)[:, :5]
env = ReKepSO101Env(yaml.safe_load((ROOT/'src/feeding/rekep/configs/config.yaml').read_text())['env'], execute=True, hardware=True)
r = env.robot; r.connect(); env._limit_to_hardware()
g = r.reader.robot.bus.sync_read('Goal_Position', num_retry=2)
q_goal = np.r_[motor_to_model([g[n] for n in JOINT_NAMES[:5]], r.offsets), r.jaw_to_model(g['gripper'])]
r.last = q_goal.copy(); r.enabled = True; jaw = q_goal[5]
k = int(np.argmin(np.max(np.abs(Q - q_goal[:5]), axis=1)))
if np.degrees(np.max(np.abs(Q[k] - q_goal[:5]))) > 5 or '--up-first' in sys.argv:   # off the path: lift out instead
    kin = BA.TCPKinematics(env.kinematics, np.zeros(3)); lim = np.array(env.kinematics.joint_limits_rad, float)
    T0 = kin.T_base_gripper(q_goal); q, up, pe, ae = q_goal[:5].copy(), [], 0., 0.
    for f in np.linspace(0, 1, 20)[1:]:
        q, e, a_ = BA.ik_pose(kin, q, T0[:3, 3] + [0, 0, f*.05], T0[:3, :3], lim, jaw, rot_weight=.2)
        up.append(q); pe, ae = max(pe, e), max(ae, a_)
    print(f'[back] off the scoop path: 5 cm straight up first (IK {pe*1e3:.1f} mm, spoon tilts {ae:.1f} deg)', flush=True)
    if pe > .003 or ae > 12:
        sys.exit('lift IK off: not moving')
    env.execute_path(np.array(up), .1, jaw)
    k = -1
if k >= 0:
    print(f'[back] nearest waypoint #{k} of {len(Q)}; retracing to #0', flush=True)
    env.execute_path(Q[k::-1], .12, jaw)
# away from the bowl arm: toward the spoon-arm base (horizontal) and up, orientation free-ish
kin = BA.TCPKinematics(env.kinematics, np.zeros(3)); lim = np.array(env.kinematics.joint_limits_rad, float)
q = env.get_command_arm(); T0 = kin.T_base_gripper(np.r_[q, jaw]); p0 = T0[:3, 3]
d = -np.r_[p0[:2], 0.]; d /= np.linalg.norm(d)
out, pe, ae = [], 0., 0.
for f in np.linspace(0, 1, 16)[1:]:
    q, e, a_ = BA.ik_pose(kin, q, p0 + f*(.06*d + [0, 0, .06]), T0[:3, :3], lim, jaw, rot_weight=.2)
    out.append(q); pe, ae = max(pe, e), max(ae, a_)
print(f'[back] 6 cm toward the base + 6 cm up: IK worst {pe*1e3:.1f} mm / {ae:.1f} deg', flush=True)
if pe < .005:
    env.execute_path(np.array(out), .12, jaw)
if '--no-rest' not in sys.argv:              # reset: up to the halfway pose (torque stays on)
    from feeding.hardware_pickup import joint_route
    q = np.r_[env.get_command_arm(), jaw]
    halfway = np.r_[env._pose(env.config['halfway_deg'])[:4], q[4], jaw]
    for point in joint_route(env.kinematics, q, halfway, .005, env.kinematics.joint_limits_rad):
        env.execute_path(point[None, :5], .15, jaw)
    print('[back] at the halfway (reset) pose', flush=True)
print(f'[back] done; claw at {np.round(env.get_ee_pose()[:3, 3]*1e3).tolist()} mm', flush=True)
