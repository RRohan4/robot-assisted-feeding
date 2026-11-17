#!/usr/bin/env python3
"""Automated external-camera calibration against the MuJoCo robot model.

The arm drives itself through a spread of poses, saving colour + aligned depth
+ joints at each. At the end you click the closed claw tip in every saved frame
(s skips a frame where it is hidden). The camera pose is the one that best
reprojects the MuJoCo-FK claw tips onto the clicks (the tip offset is fitted
too); it is saved to config/calibration/external_camera.json, the only output.

Only realsense_ik.py's camera setup and robot connection are reused. Its
hand-written FK/IK and T_base_cam.npy are legacy and are not produced here.

Every pose and the path to it are checked against the MuJoCo collision model.
Dry run by default (connects, plans, prints, does not move); --execute moves.
--label DIR relabels a saved run without the robot.
"""
import argparse
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
for path in (HERE, ROOT/'src', ROOT/'lerobot'/'src'):
    sys.path.insert(0, str(path))

import realsense_ik as rik  # noqa: E402
from feeding.external_camera import solve as solve_reprojection  # noqa: E402
from feeding.pickup.adapters.mujoco_model import MujocoKinematics  # noqa: E402
from feeding.pickup.adapters.so101_joint_mapping import motor_to_model  # noqa: E402

ARM = ['shoulder_pan', 'shoulder_lift', 'elbow_flex', 'wrist_flex']
CALIBRATION = ROOT/'config/calibration'
HALFWAY = np.zeros(4)                       # LeRobot calibration mid-range pose
CENTER = np.array([6.6, -36.1, 6.6, 91.7])  # sim observation pose: claw about 20 cm above the board
LOW_CENTER = np.array([0., 12., -5., 68.])    # --low: claw about 10 cm above the table, 33 cm out (camera mounted high)
LOW_MAX_HEIGHT = .17                         # --low: claw stays below this height above the table (m)
STEP = np.array([25., 15., 15., 25.])  # max perturbation per joint (deg) around the start pose
MAX_DEG_PER_TICK = .6                  # about 18 deg/s at 30 Hz


class Model:
    """MuJoCo FK/collision in the motor-degree convention realsense_ik.py uses."""
    def __init__(self):
        saved = json.loads((CALIBRATION/'wrist_hand_eye.json').read_text())
        self.offsets = saved['robot']['model_joint_offsets_deg']
        self.jaw = json.loads((CALIBRATION/'wrist_gripper_mapping.json').read_text())
        plane = json.loads((CALIBRATION/'table_plane.json').read_text())
        self.table_z = -plane['offset']/plane['normal'][2]
        self.kinematics = MujocoKinematics()

    def q(self, arm_deg, roll_deg, gripper_percent):
        jaw = self.jaw['reference_model_rad'] + (gripper_percent-self.jaw['reference_motor_percent'])*self.jaw['radians_per_percent']
        q = np.r_[motor_to_model([*arm_deg, roll_deg], self.offsets), jaw]
        q[-1] = np.clip(q[-1], *self.kinematics.joint_limits_rad[-1])  # closed jaw reads slightly past the model limit
        return q

    def safe(self, q, min_height=.05, clearance=.01):
        limits = self.kinematics.joint_limits_rad
        return (np.all(q >= limits[:, 0]) and np.all(q <= limits[:, 1])
                and self.kinematics.T_base_gripper(q)[2, 3] > self.table_z+min_height
                and np.min(self.kinematics.clearances(q)) > clearance)

    def above_table(self, a, b, roll, gripper, margin=.03):
        """Unfolding from rest starts in self-contact, so only the table is checked."""
        return all(self.kinematics.T_base_gripper(self.q(a+f*(b-a), roll, gripper))[2, 3] > self.table_z+margin
                   for f in np.linspace(0, 1, 15))

    def path_safe(self, a, b, roll, gripper):
        return all(self.safe(self.q(a+f*(b-a), roll, gripper), min_height=.03, clearance=.005)
                   for f in np.linspace(0, 1, 15))


def plan(model, start, roll, gripper, count, rng, candidates=400, max_height=None):
    """Feasible poses around start, far apart in claw position and pointing direction, as a short tour."""
    pool = []
    for _ in range(candidates):
        a = start + rng.uniform(-1, 1, 4)*STEP
        q = model.q(a, roll, gripper)
        if model.safe(q):
            T = model.kinematics.T_base_gripper(q)
            if max_height is not None and T[2, 3] > model.table_z + max_height:
                continue
            pool.append((a, np.r_[T[:3, 3], .03*T[:3, 2]]))
    seen = [np.r_[model.kinematics.T_base_gripper(model.q(start, roll, gripper))[:3, 3], 0, 0, 0]]
    chosen = []
    while pool and len(chosen) < count:
        i = int(np.argmax([min(np.linalg.norm(f-s) for s in seen) for _, f in pool]))
        a, f = pool.pop(i)
        chosen.append(a)
        seen.append(f)
    tour, current = [], start
    while chosen:
        i = int(np.argmin([np.max(np.abs(a-current)) for a in chosen]))
        current = chosen.pop(i)
        tour.append(current)
    return tour


def read_arm(robot):
    obs = robot.get_observation()
    return np.array([float(obs[f'{j}.pos']) for j in ARM]), float(obs['wrist_roll.pos']), float(obs['gripper.pos'])


def capture(pipeline, align):
    for _ in range(5):  # flush frames buffered during motion
        frames = align.process(pipeline.wait_for_frames())
    return (np.asanyarray(frames.get_color_frame().get_data()).copy(),
            np.asanyarray(frames.get_depth_frame().get_data()).copy())


def move(robot, pipeline, align, goal):
    """Linear joint interpolation at a capped speed, with the camera view as a stop window."""
    current = read_arm(robot)[0]
    ticks = max(1, int(np.ceil(np.max(np.abs(goal-current))/MAX_DEG_PER_TICK)))
    for target in np.linspace(current, goal, ticks+1)[1:]:
        robot.send_action({f'{j}.pos': float(v) for j, v in zip(ARM, target)})
        frames = pipeline.wait_for_frames()
        image = np.asanyarray(frames.get_color_frame().get_data()).copy()
        cv2.putText(image, 'Calibrating | q/Esc: STOP', (10, 25), cv2.FONT_HERSHEY_SIMPLEX, .7, (0, 0, 255), 2)
        cv2.imshow('Camera View', image)
        if cv2.waitKey(1) & 0xff in (ord('q'), 27):
            robot.send_action({f'{j}.pos': float(v) for j, v in zip(ARM, read_arm(robot)[0])})
            raise KeyboardInterrupt
    time.sleep(1.)


def label(run):
    """Click the claw tip in each saved frame; returns [(index, pixel)]. Enter accepts, s skips, z goes back."""
    poses = json.loads((run/'poses.json').read_text())['poses']
    clicks, i = {}, 0
    point = []
    cv2.namedWindow('Label claw tip')
    cv2.moveWindow('Label claw tip', 40, 40)  # WSLg can open it off-screen
    cv2.setMouseCallback('Label claw tip', lambda e, x, y, *_: point.append((x, y)) if e == cv2.EVENT_LBUTTONDOWN else None)
    while i < len(poses):
        image = cv2.imread(str(run/f'color_{i:02d}.png'))
        point.clear()
        if i in clicks:
            point.append(clicks[i])
        while True:
            canvas = image.copy()
            if point:
                cv2.drawMarker(canvas, point[-1], (0, 255, 0), cv2.MARKER_CROSS, 18, 2)
            cv2.putText(canvas, f'{i+1}/{len(poses)} click tip | Enter ok | s skip | z back | Esc quit',
                        (10, 25), cv2.FONT_HERSHEY_SIMPLEX, .55, (0, 0, 255), 2)
            cv2.imshow('Label claw tip', canvas)
            key = cv2.waitKey(20) & 0xff
            if key in (13, 10, 32) and point:
                clicks[i] = point[-1]; i += 1; break
            if key == ord('s'):
                clicks.pop(i, None); i += 1; break
            if key == ord('z') and i > 0:
                i -= 1; break
            if key == 27:
                raise KeyboardInterrupt
    cv2.destroyWindow('Label claw tip')
    return sorted(clicks.items())


def solve(run, clicks):
    record = json.loads((run/'poses.json').read_text())
    K = np.array(record['intrinsics'])
    model = Model()
    pixels, mujoco_T = [], []
    for i, (u, v) in clicks:
        pose = record['poses'][i]
        arm, roll, gripper = np.array(pose['arm_deg']), pose['roll_deg'], pose['gripper']
        pixels.append((u, v))
        mujoco_T.append(model.kinematics.T_base_gripper(model.q(arm, roll, gripper)))
    results = {}
    if len(pixels) >= 6:
        T, offset, err = solve_reprojection(pixels, mujoco_T, np.zeros(3), K)
        (CALIBRATION/'external_camera.json').write_text(json.dumps({'T_base_camera': T.tolist(),
            'tip_offset_gripperframe_m': offset.tolist(), 'intrinsics': K.tolist(),
            'reprojection_error_px': err.tolist(), 'source': str(run.relative_to(ROOT))}, indent=1)+'\n')
        results['mujoco_fk_reprojection'] = dict(points=len(pixels), median_px=float(np.median(err)), max_px=float(np.max(err)),
                                                 tip_offset_mm=(1000*offset).round(1).tolist())
        print(f'[MuJoCo FK + pixels, reprojection] {len(pixels)} pts, error median {np.median(err):.1f} px, '
              f'max {np.max(err):.1f} px, tip offset {np.round(1000*offset, 1)} mm -> saved external_camera.json', flush=True)
        for (i, _), e in zip(clicks, err):
            if e > max(4., 3*np.median(err)):
                print(f'  frame {i}: {e:.1f} px off, probably a mis-click (rerun with --label to fix)', flush=True)
        # Depth check: calibrated tip distance / measured depth at the click is the factor the ReKep config
        # applies to depth (depth_scale_correction); thin tips at the image edge read the background, so median.
        ratios = []
        for ((i, (u, v)), G) in zip(clicks, mujoco_T):
            camera = np.linalg.inv(T) @ np.r_[G[:3, :3] @ offset + G[:3, 3], 1]
            window = np.load(run/f'depth_{i:02d}.npy')[max(v-3, 0):v+4, max(u-3, 0):u+4]*record['depth_scale']
            if np.count_nonzero(window) >= 5:
                ratios.append(camera[2]/np.median(window[window > 0]))
        ratios = np.array(ratios)
        good = ratios[np.abs(ratios-np.median(ratios)) < .05]
        if len(good):
            results['depth_scale_correction'] = dict(median=float(np.median(good)), points=len(good))
            print(f'[depth check] calibrated / measured depth: median {np.median(good):.3f} over {len(good)} tips '
                  f'(config depth_scale_correction should match within ~0.01)', flush=True)
    (run/'results.json').write_text(json.dumps({'clicks': clicks, **results}, indent=1, default=float)+'\n')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--execute', action='store_true', help='Move the arm through the poses')
    parser.add_argument('--poses', type=int, default=15)
    parser.add_argument('--center', type=float, nargs=4, default=CENTER.tolist(), help='Pose (deg) to spread around')
    parser.add_argument('--low', action='store_true', help='Low, flat poses for a camera mounted high: centre '
                        f'{LOW_CENTER.tolist()}, claw kept under {LOW_MAX_HEIGHT} m above the table')
    parser.add_argument('--max-height', type=float, default=None, help='Keep the claw below this height above the table (m)')
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--label', help='Relabel and solve a saved run directory, no robot needed')
    args = parser.parse_args()
    if args.label:
        run = Path(args.label).resolve()
        solve(run, label(run))
        return

    import pyrealsense2 as rs
    pipeline = rs.pipeline()
    config = rs.config()
    config.enable_stream(rs.stream.color, 640, 480, rs.format.bgr8, 30)
    config.enable_stream(rs.stream.depth, 640, 480, rs.format.z16, 30)
    profile = pipeline.start(config)
    align = rs.align(rs.stream.color)
    i = profile.get_stream(rs.stream.color).as_video_stream_profile().get_intrinsics()
    K = np.array([[i.fx, 0, i.ppx], [0, i.fy, i.ppy], [0, 0, 1.]])
    depth_scale = profile.get_device().first_depth_sensor().get_depth_scale()
    # Hold the arm on exit instead of dropping it; cap each command step as a backstop.
    robot = rik.SO100Follower(rik.SO100FollowerConfig(port=rik.ROBOT_PORT, id=rik.ROBOT_ID,
                                                      disable_torque_on_disconnect=False, max_relative_target=5.))
    model = Model()
    run = ROOT/'outputs/realsense_ik_auto'/time.strftime('%Y%m%dT%H%M%SZ', time.gmtime())
    try:
        robot.connect()
        start, roll, gripper = read_arm(robot)
        center = LOW_CENTER if args.low and args.center == CENTER.tolist() else np.array(args.center)
        max_height = args.max_height if args.max_height is not None else (LOW_MAX_HEIGHT if args.low else None)
        for name, a in (('halfway', HALFWAY), ('center', center)):
            if not model.safe(model.q(a, roll, gripper)):
                raise SystemExit(f'{name} pose {a} fails the model check')
        if not (model.above_table(start, HALFWAY, roll, gripper) and model.path_safe(HALFWAY, center, roll, gripper)):
            raise SystemExit('Route rest -> halfway -> center is not clear in the model')
        poses = plan(model, center, roll, gripper, args.poses, np.random.default_rng(args.seed), candidates=1200,
                     max_height=max_height)
        print('Start (deg):', np.round(start, 1), '| roll', round(roll, 1), '| gripper', round(gripper, 1),
              '| route: halfway', HALFWAY, '-> center', center, flush=True)
        for n, a in enumerate(poses):
            print(f'  pose {n:2d}:', np.round(a, 1), flush=True)
        if not args.execute:
            print(f'Dry run: {len(poses)} poses planned, nothing moved. Rerun with --execute.', flush=True)
            return
        run.mkdir(parents=True)
        move(robot, pipeline, align, HALFWAY)
        move(robot, pipeline, align, center)
        saved, previous = [], center
        for n, a in enumerate(poses):
            if not model.path_safe(previous, a, roll, gripper):
                print(f'pose {n}: path not clear in the model, skipped', flush=True)
                continue
            move(robot, pipeline, align, a)
            previous = a
            arm, r, g = read_arm(robot)
            color, depth = capture(pipeline, align)
            cv2.imwrite(str(run/f'color_{len(saved):02d}.png'), color)
            np.save(run/f'depth_{len(saved):02d}.npy', depth)
            saved.append(dict(arm_deg=arm.tolist(), roll_deg=r, gripper=g))
            print(f'pose {n}: captured ({len(saved)} saved)', flush=True)
        for a in (center, HALFWAY):
            if model.path_safe(previous, a, roll, gripper):
                move(robot, pipeline, align, a)
                previous = a
        print('Holding at the halfway pose (torque stays on).', flush=True)
        (run/'poses.json').write_text(json.dumps({'intrinsics': K.tolist(), 'depth_scale': depth_scale,
                                                  'poses': saved}, indent=1)+'\n')
        print('Motion done; saved', run, '\nNow click the claw tip in each frame.', flush=True)
        solve(run, label(run))
    finally:
        pipeline.stop()
        cv2.destroyAllWindows()
        robot.disconnect()


if __name__ == '__main__':
    main()
