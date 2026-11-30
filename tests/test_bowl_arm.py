"""Bowl arm: joint mapping, base-calibration fit + frame composition (synthetic), calibration pose planning, and the
ReKep pivot tilt (the low-side foot stays on the table). No hardware, no camera."""
import json
from pathlib import Path

import numpy as np
import pytest

from feeding import bowl_arm as BA
from feeding import bowl_arm_calib as BC
from feeding.scoop import tilt
from feeding.scoop.bowl import Bowl

ROOT = Path(__file__).resolve().parents[1]
pytestmark = pytest.mark.skipif(not BA.MOTOR_CAL.exists(), reason='bowl-arm motor calibration not on this machine')
CAM = json.loads((ROOT/'config/calibration/external_camera.json').read_text())
T_CAM, K = np.array(CAM['T_base_camera']), np.array(CAM['intrinsics'])
XY, TZ = np.array([.32, -.085]), -.0107


def test_joint_map_round_trip_and_range():
    jm = BA.JointMap(offsets_deg=[0, 2., -3., 1., 0])
    raw = (jm.lo + jm.hi)/2 + np.array([100, -200, 150, 50, 300, 100])
    q = jm.raw_to_q(raw)
    assert np.allclose(jm.q_to_raw(q), raw, atol=.6)
    assert np.allclose(np.rad2deg(jm.raw_to_q(jm.mid)[:5]), jm.offsets)        # mid-range = the offsets
    with pytest.raises(ValueError):
        jm.q_to_raw(np.r_[q[:5] + [0, 0, 0, 3., 0], q[5]])
    lim = jm.limits(BA.arm_kinematics(None).joint_limits_rad)
    assert np.all(lim[:, 0] < lim[:, 1])


def test_frame_composition_and_table():
    T_sb = BA.yaw_T(.58, .19, .03, -116.)
    T_cb = np.linalg.inv(T_CAM) @ T_sb
    assert np.allclose(BC.compose(T_CAM, T_cb), T_sb)
    p_arm = np.array([.2, -.05, .1])
    assert np.allclose(BA.to_spoon(T_sb, p_arm)[0], (T_CAM @ T_cb @ np.r_[p_arm, 1])[:3])
    assert np.allclose(BA.to_arm(T_sb, BA.to_spoon(T_sb, p_arm))[0], p_arm)
    plane = json.loads((ROOT/'config/calibration/table_plane.json').read_text())
    n, d = np.array(plane['normal']), plane['offset']
    xy = np.array([.45, .05])
    on_table = np.r_[xy, -(d + n[:2] @ xy)/n[2]]
    t = BA.table_in_arm(T_sb)
    assert abs(t.normal @ BA.to_arm(T_sb, on_table)[0] + t.offset) < 1e-9


def _rig():
    jm = BA.JointMap()
    box = (np.array([-.1, -.2, -.05]), np.array([.3, .4, .4]))
    return BC.PoseRig(jm, BA.guess_base(jm=jm), T_CAM, K, XY, TZ + .065, TZ, .083, box)


def test_calibration_pose_planning():
    rig = _rig()
    start = rig.jm.lerobot_to_q(BA.GUESS_FLAT_DEG)[:5] - [0, .25, 0, 0, 0]
    tour, stats = BC.plan_poses(rig, start, 12, 1500)
    assert len(tour) >= 10, stats
    cur = start
    lo = min(.015, rig.clear(start))             # route.py: no closer than a start that is already closer
    for s in tour:
        assert rig.tip_height(s['q']) >= .10 - 1e-9 and rig.clear(s['q']) >= .015
        assert 40 < s['uv'][0] < 600 and 40 < s['uv'][1] < 440
        for p in s['route']:                     # every route segment stays clear in the model
            for f in np.linspace(0, 1, 21):
                assert rig.clear(cur + f*(p - cur)) >= lo - 1e-3
            cur, lo = p, .015
    P = np.array([s['tip'] for s in tour])
    assert np.ptp(P, 0).min() > .08              # spread in every direction


def test_base_fit_recovers_synthetic_pose_and_offsets():
    rig = _rig()
    start = rig.jm.lerobot_to_q(BA.GUESS_FLAT_DEG)[:5] - [0, .25, 0, 0, 0]
    tour, _ = BC.plan_poses(rig, start, 14, 1500, seed=1)
    kin = BA.arm_kinematics(None)
    Q = np.array([np.r_[s['q'], rig.jaw] for s in tour])
    T_true_sb = BA.guess_base() @ BA.yaw_T(.025, -.02, .006, 5.)
    T_true = np.linalg.inv(T_CAM) @ T_true_sb
    off = np.array([0, 3., -4., 2., 0])
    uv, z = BC.project(np.linalg.inv(T_true), K, BC.tips_for(kin, Q, off))
    rng = np.random.default_rng(0)
    T0 = np.linalg.inv(T_CAM) @ BA.guess_base()
    T_fit, off_fit, res = BC.fit_camera_bowlbase(kin, Q, uv, z, K, T0)
    # noise-free: exact up to the 5 deg offset prior's pull
    assert np.linalg.norm(BC.compose(T_CAM, T_fit)[:3, 3] - T_true_sb[:3, 3]) < .003
    assert np.allclose(off_fit[1:4], off[1:4], atol=1.) and res['median_px'] < 1.
    dm = z + rng.normal(0, .004, z.shape)
    dm[::3] = np.nan
    T_fit, off_fit, res = BC.fit_camera_bowlbase(kin, Q, uv + rng.normal(0, 1.5, uv.shape), dm, K, T0)
    g = np.r_[XY + [.06, .06], .05]                # a rim grip point: within a few mm
    assert np.linalg.norm(BA.to_spoon(BC.compose(T_CAM, T_fit), BA.to_arm(T_true_sb, g))[0] - g) < .006


def test_rekep_pivot_tilt_keeps_the_foot_on_the_table():
    from feeding.rekep import bowl_tilt as BT
    rc = json.loads((ROOT/'config/scoop_real.json').read_text())
    prof = json.loads((ROOT/rc['bowl_profile']).read_text())
    outer = tilt.load_outer(prof)
    bowl = Bowl.from_json(ROOT/rc['bowl_profile'], XY, TZ)
    T = BA.guess_base()
    facing = np.degrees(np.arctan2(*(T[:2, 3] - XY)[::-1]))      # grip the rim point facing the arm
    tcp = np.array([-.008, 0, -.012])
    arm = BT.BowlArm.load(scene=True, tcp=tcp, base_xy_yaw=(T[0, 3], T[1, 3], np.degrees(np.arctan2(T[1, 0], T[0, 0]))))
    arm.reset_joints = np.deg2rad([10, 18.6, -15.2, 42.7, 1.5])
    kp = BT.bowl_keypoints(bowl, outer, np.eye(3), bowl.center, facing + 180, TZ, pivot=True)
    assert kp.shape == (11, 3) and np.allclose(kp[10], kp[7]) and abs(kp[7][2] - TZ) < 1e-6
    assert np.hypot(*(kp[7][:2] - XY)) > .03                       # the foot ring, not the bottom centre
    r = BT.solve_tilt(arm, kp, 15., bowl.rim_radius + bowl.wall/2, closing_inward=True, pre_tilt=1.5)
    assert r['ok'], (r['grasp']['subgoal_violation'], r['tilt']['subgoal_violation'])
    assert abs(r['theta_deg'] - 15.) < 1.5
    assert abs(tilt.rel_azimuth(r['az_deg'], XY) - tilt.rel_azimuth(facing + 180, XY)) < 4.
    assert r['grasp']['closing_inward'] > 0
    kin, jaw = arm.kinematics, arm.jaw
    T0 = kin.T_base_gripper(np.r_[r['q_grasp'], jaw])
    foot = arm.to_arm(kp[7])[0]
    for q in np.vstack([r['q_grasp'], r['path']]):
        Tq = kin.T_base_gripper(np.r_[q, jaw]) @ np.linalg.inv(T0)
        f = arm.to_spoon(Tq[:3, :3] @ foot + Tq[:3, 3])[0]
        assert np.linalg.norm(f - kp[10]) < .007                    # the foot stays on its spot ...
        assert f[2] > TZ - .002                                     # ... and does not go into the table
