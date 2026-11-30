"""Robot and camera I/O; plays the role of ReKep's ReKepOGEnv (OmniGibson simulation there).

Real SO-101 + fixed external RealSense calibrated by experiments/realsense_ik_auto.py.
In a dry run (execute=False) motion and gripper calls only update a virtual joint
state and a virtual clock, so the same main loop plans every stage without moving
the arm; with hardware=False (sim) the arm is not even connected.

Keypoint tracking: ReKep re-reads keypoints every control step. The external
camera loses the object behind the gripper, so keypoints are observed once and
afterwards held keypoints follow the gripper rigidly. Keypoints that move on
their own (the face, face_tracking.py) are set again every control step.
"""
import json
import time
import warnings

import numpy as np

from ..hardware_pickup import jaw_reference_for_width
from ..paths import CALIBRATION_DIR
from ..pickup.adapters.mujoco_model import JOINT_NAMES, MujocoKinematics
from ..pickup.adapters.so101_hardware import SO101Hardware
from ..pickup.adapters.so101_joint_mapping import motor_to_model
from ..pickup.geometry import TableGeometry
from .utils import quintic


class _NoWristCamera:
    """The adapter expects a wrist camera for its stop-key preview; this rig only uses the external one."""
    is_connected = False

    def connect(self):
        self.is_connected = True

    def async_read(self):
        return np.zeros((240, 320, 3), np.uint8)

    def disconnect(self):
        self.is_connected = False


class ReKepSO101Env:
    def __init__(self, config, execute=False, hardware=True):
        assert hardware or not execute
        self.config, self.execute, self.hardware = config, execute, hardware
        self.sim_time = 0.
        load = lambda name: json.loads((CALIBRATION_DIR/name).read_text())
        saved = load('wrist_hand_eye.json')
        motors = load('wrist_motor_control.json')['motors']
        for name in JOINT_NAMES[:5]:
            motors[name] = {**motors.get(name, {}), 'Acceleration': config['servo_acceleration']}
        self.robot = SO101Hardware(_NoWristCamera(), None, config['port'], saved['robot']['id'],
                                   saved['robot']['model_joint_offsets_deg'], load('wrist_gripper_mapping.json'), motors)
        camera = load('external_camera.json')
        self.T_base_camera, self.intrinsics = np.array(camera['T_base_camera']), np.array(camera['intrinsics'])
        plane = load('table_plane.json')
        self.table_z = -plane['offset']/plane['normal'][2]  # until the support surface is observed
        self.workspace = np.array(plane['workspace_min']), np.array(plane['workspace_max'])
        self.kinematics = MujocoKinematics()
        self.keypoints = self.grasp_offsets = None
        self.object_width = .02

    # ----- lifecycle
    def reset(self, unfold=True):
        """Connect and move to the halfway pose, the planning start (ReKep resets to a home pose)."""
        if not self.hardware:  # sim: start at halfway with the jaw closed
            self.reset_joints = self._pose(self.config['halfway_deg'])
            self.q = np.r_[self.reset_joints, self.config['closed_jaw']]
            return
        self.robot.connect()
        self._limit_to_hardware()
        self.reset_joints = self._pose(self.config['halfway_deg'])
        self.q = self.robot.joint_positions()
        if self.execute:
            if any(v != 0 for v in self.robot.reader.robot.bus.sync_read('Operating_Mode', normalize=False).values()):
                raise ValueError('All motors must already be configured in position mode')
            self.robot.enable()
            self.robot.reader.robot.bus.write('Torque_Limit', 'gripper', self.config['gripper_torque_limit'],
                                              normalize=False)
        # Always plan from the halfway pose. Near rest the links are tucked together and the distance checks
        # are unreliable (a path out of a cramped pose once planned "clear" but overlapped), so leave that
        # region with this height-checked move. Keep the jaw as it is: the claw may be on the table.
        if unfold and np.max(np.abs(self.q[:4]-self.reset_joints[:4])) > np.deg2rad(5):
            self._fold(np.r_[self.reset_joints[:4], self.q[4], self.q[5]])

    def close(self):
        try:
            self.robot.close()
        except Exception:
            pass

    # ----- observation
    def get_cam_obs(self):
        import pyrealsense2 as rs
        c = self.config['camera']
        pipeline, rs_config = rs.pipeline(), rs.config()
        rs_config.enable_stream(rs.stream.color, c['width'], c['height'], rs.format.rgb8, c['fps'])
        rs_config.enable_stream(rs.stream.depth, c['width'], c['height'], rs.format.z16, c['fps'])
        profile = pipeline.start(rs_config)
        align, scale = rs.align(rs.stream.color), profile.get_device().first_depth_sensor().get_depth_scale()
        try:
            for _ in range(30):  # auto-exposure
                frames = align.process(pipeline.wait_for_frames())
            depths = []
            for _ in range(c['depth_frames']):
                frames = align.process(pipeline.wait_for_frames())
                depths.append(np.asanyarray(frames.get_depth_frame().get_data())*scale)
            rgb = np.asanyarray(frames.get_color_frame().get_data()).copy()
        finally:
            pipeline.stop()
        depth = np.stack(depths)
        depth[depth == 0] = np.nan
        with warnings.catch_warnings():  # pixels with no reading in any frame stay 0 (= no depth)
            warnings.simplefilter('ignore', RuntimeWarning)
            depth = np.nan_to_num(np.nanmedian(depth, 0))*c['depth_scale_correction']
        return dict(rgb=rgb, depth=depth, intrinsics=self.intrinsics, T_base_camera=self.T_base_camera)

    def set_planning_scene(self, scene):
        """Collision model with the observed support surface instead of the stored table plane."""
        self.table = TableGeometry(scene.surface_normal, scene.surface_offset, scene.object_height, *self.workspace)
        limits = self.kinematics.joint_limits_rad
        self.kinematics = MujocoKinematics(self.table)
        self.kinematics.joint_limits_rad = limits
        self.table_z = -scene.surface_offset/scene.surface_normal[2]
        self.object_width = scene.object_width

    def register_keypoints(self, keypoints):
        self.keypoints = np.asarray(keypoints, float)
        self.grasp_offsets = {}

    def set_keypoints(self, indices, positions):
        """Keypoints observed again (the tracked face)."""
        self.keypoints[list(indices)] = positions

    def get_keypoint_positions(self):
        return self.keypoints_at(self.get_joint_positions())

    def get_joint_positions(self):
        """Arm joints and jaw, measured (one bus read)."""
        return (self.robot.joint_positions() if self.execute else self.q).copy()

    def keypoints_at(self, q):
        """Keypoints with the held ones placed at the gripper pose of joints q."""
        positions = self.keypoints.copy()
        T = self.kinematics.T_base_gripper(q)
        for i, local in self.grasp_offsets.items():
            positions[i] = T[:3, :3] @ local + T[:3, 3]
        return positions

    def get_arm_joint_positions(self):
        return (self.robot.joint_positions() if self.execute else self.q)[:5]

    def get_jaw(self):
        return (self.robot.joint_positions() if self.execute else self.q)[5]

    def get_command_jaw(self):
        """Commanded, not measured: a stalled jaw on an object keeps squeezing at its command."""
        return self.robot.last[5] if self.execute else self.q[5]

    def get_ee_pose(self):
        return self.kinematics.T_base_gripper(np.r_[self.get_arm_joint_positions(), self.get_jaw()])

    def get_command_arm(self):
        """Last commanded arm joints (where the arm is headed; P-only servos sag a degree or two short)."""
        return (self.robot.last if self.execute else self.q)[:5].copy()

    def get_commanded_ee_pose(self):
        """From the last command, without reading the bus (safe from the face-tracking thread)."""
        return self.kinematics.T_base_gripper(self.robot.last if self.execute else self.q)

    def now(self):
        return time.monotonic() if self.execute else self.sim_time

    # ----- actions
    def execute_path(self, path, speed, jaw):
        """Follow the dense joint path with one quintic timing over its length, then wait to arrive."""
        start = np.r_[self.get_arm_joint_positions(), jaw]
        path = np.vstack([start, np.c_[path, np.full(len(path), jaw)]])
        lengths = np.r_[0, np.cumsum(np.max(np.abs(np.diff(path, axis=0)), axis=1))]
        duration = max(1.875*lengths[-1]/speed, self.config['step_seconds'])
        if not self.execute:
            self.q = path[-1].copy()
            self.sim_time += duration
            return
        # The trajectory clock runs slower while the arm lags its last command and stops at lag_stop, so a
        # lagging joint (P-only servos fall a few degrees behind at full speed) catches up instead of
        # tripping the 0.1 rad tracking bound; stopped for stall_seconds means it is stuck.
        t, rate, last, stalled = 0., 1., time.monotonic(), 0.
        while t < duration:
            now = time.monotonic()
            t, stalled = t+rate*(now-last), (stalled+now-last if rate == 0 else 0.)
            last = now
            if stalled > self.config['stall_seconds']:
                raise ValueError(f'Arm stalled on the way: {np.rad2deg(lag):.1f} deg behind its command')
            s = quintic(min(1., t/duration))*lengths[-1]
            target = np.array([np.interp(s, lengths, path[:, j]) for j in range(6)])
            if np.min(self.kinematics.clearances(target)) < 0:
                raise ValueError('Commanded pose would collide with the table or robot')
            rate, lag = self._command_lagging(target)
            self.robot.wait(self.config['step_seconds'])
        self.robot.command_joints(path[-1], max_delta_rad=.1)
        self._settle(path[-1])

    def stream(self, target, measured):
        """Command arm joints `target` (the next point along a followed path), at most stream_lead_deg ahead of
        the `measured` joints (a lagging joint waits, well inside the 0.1 rad tracking bound). Does not wait.
        Returns False, without moving, if the pose would collide with the table or the robot itself."""
        lead = np.deg2rad(self.config['stream_lead_deg'])
        q = np.r_[np.clip(target, measured-lead, measured+lead), self.get_command_jaw()]
        if np.min(self.kinematics.clearances(q)) < 0:
            return False
        if self.execute:
            self.robot.command_joints(q, max_delta_rad=.1)
        else:
            self.q = q
        return True

    def _command_lagging(self, target):
        """Command `target`; returns the speed fraction for the next step (1 while every joint is within
        lag_free_deg of its previous command, down to 0 at lag_stop_deg) and that lag (rad)."""
        previous = self.robot.last.copy()
        current = self.robot.command_joints(target, max_delta_rad=.1)
        self.last_measured, self.last_error = current, previous[:5]-current[:5]   # per joint, for the scoop's monitors
        lag = np.max(np.abs(previous[:5]-current[:5]))
        free, stop = np.deg2rad(self.config['lag_free_deg']), np.deg2rad(self.config['lag_stop_deg'])
        return float(np.clip((stop-lag)/(stop-free), 0., 1.)), lag

    def hold(self, seconds):
        if self.execute:
            self.robot.wait(seconds)
        else:
            self.sim_time += seconds

    def open_gripper(self):
        self._jaw_to(self.config['open_jaw'])
        self.grasp_offsets = {}

    def close_gripper(self, grasp_keypoint, attached=()):
        """Advance the jaw target even when the object stalls it; then attach the grasped keypoint and the
        other keypoints on the same object (`attached`) to the gripper."""
        self._jaw_to(self.config['closed_jaw'], allow_stall=True)
        if self.execute:  # the jaw trails its command; judge the grip only once it has stopped on the object
            start, last = time.monotonic(), self.get_jaw()
            while time.monotonic()-start < 2.:
                self.robot.wait(.2)
                jaw = self.get_jaw()
                if abs(jaw-last) < .005:
                    break
                last = jaw
        T = self.get_ee_pose()
        for i in {grasp_keypoint, *attached}:
            self.grasp_offsets[i] = T[:3, :3].T @ (self.keypoints[i]-T[:3, 3])

    def is_grasping(self):
        """The jaw stopped on something: at least grip_min_resistance (rad) more open than its closed command.
        Not checked against the measured width: the object can sit rotated in the jaws."""
        if not self.execute:
            return True
        jaw, command = self.get_jaw(), self.robot.last[5]
        self.last_grip = dict(jaw=float(jaw), command=float(command), resistance=float(jaw-command))
        return jaw-command >= self.config['grip_min_resistance']

    def fold_to_rest(self, open_at_halfway=False, speed=None):
        """Rise to halfway, then fold into the rest pose and release torque."""
        q = np.r_[self.get_arm_joint_positions(), self.get_command_jaw()]
        halfway = np.r_[self.reset_joints[:4], q[4], q[5]]
        from ..hardware_pickup import joint_route
        for point in joint_route(self.kinematics, q, halfway, .005, self.kinematics.joint_limits_rad):
            self.execute_path(point[None, :5], speed or self.config['travel_speed'], q[5])
        if open_at_halfway:
            self.open_gripper()
        self._fold(np.r_[self._pose(self.config['rest_deg'])[:4], q[4], self.robot.jaw_to_model(2)])
        self.release()

    def fold_in(self):
        """From nearly folded straight into the rest pose (the fold refuses to lower the gripper), jaw and
        wrist roll unchanged, then release torque."""
        q = np.r_[self.get_arm_joint_positions(), self.get_command_jaw()]
        self._fold(np.r_[self._pose(self.config['rest_deg'])[:4], q[4], q[5]])
        self.release()

    def at_rest(self, tolerance_deg=5.):
        """Folded into the rest pose (where releasing torque leaves the arm resting on itself)."""
        rest = self._pose(self.config['rest_deg'])[:4]
        return bool(np.max(np.abs(self.get_arm_joint_positions()[:4]-rest)) < np.deg2rad(tolerance_deg))

    def release(self):
        """Torque off; only call at rest."""
        if self.execute:
            self.robot.reader.robot.bus.disable_torque(num_retry=2)
            self.robot.enabled = False

    def stop(self):
        if self.execute:
            self.robot.stop()

    # ----- internals
    def _pose(self, motor_deg):
        return motor_to_model([*motor_deg, 0.], self.robot.offsets)

    def _limit_to_hardware(self):
        limits = self.kinematics.joint_limits_rad
        physical = np.deg2rad(self.robot.motor_limits+np.array(self.robot.offsets)[:, None])
        limits[:5, 0] = np.maximum(limits[:5, 0], physical[:, 0])
        limits[:5, 1] = np.minimum(limits[:5, 1], physical[:, 1])
        limits[-1, 0] = max(limits[-1, 0], self.robot.jaw_to_model(0))
        limits[-1, 1] = min(limits[-1, 1], self.robot.jaw_to_model(100))

    def _fold(self, goal):
        """Into or out of rest, which is in self-contact in the model: only gripper height is checked."""
        if not self.execute:
            self.q = goal.copy()
            return
        start = self.robot.joint_positions()
        lowest = self.kinematics.T_base_gripper(start)[2, 3]  # starting low (claw on the table) is allowed
        steps = int(np.ceil(1.875*np.max(np.abs(goal-start))/(self.config['fold_speed']*self.config['step_seconds'])))
        for f in np.linspace(0, 1, steps+1)[1:]:
            target = start + quintic(f)*(goal-start)
            height = self.kinematics.T_base_gripper(target)[2, 3]
            if height < self.table_z + .02 and height < lowest - .002:
                raise ValueError('Fold would bring the gripper closer to the table')
            lowest = min(lowest, height)
            self.robot.command_joints(target, max_delta_rad=.1)
            self.robot.wait(self.config['step_seconds'])
        self.robot.wait(1.)

    def _jaw_to(self, jaw, allow_stall=False):
        if not self.execute:
            self.q[5] = max(jaw, jaw_reference_for_width(self.kinematics, self.object_width)) if allow_stall else jaw
            return
        target = self.robot.last.copy()
        speed, step = .5, self.config['step_seconds']
        seconds = abs(jaw-target[5])/speed + .3
        for _ in range(round(seconds/step)):
            target[5] = jaw if abs(jaw-target[5]) < speed*step else target[5] + np.sign(jaw-target[5])*speed*step
            self.robot.command_joints(target, max_delta_rad=.1)
            self.robot.wait(step)
        if not allow_stall:
            self._settle(target)

    def _settle(self, goal):
        joints = slice(0, 5)
        start = time.monotonic()
        tolerance = np.deg2rad(self.config['settle_tolerance_deg'])
        last = self.robot.joint_positions()
        while np.max(np.abs((goal-last)[joints])) > tolerance:
            self.robot.wait(.02)
            now = self.robot.joint_positions()
            error = np.rad2deg(np.max(np.abs((goal-now)[joints])))
            stopped = np.rad2deg(np.max(np.abs((now-last)[joints]))) < .1
            if (stopped and error < 3.) or time.monotonic()-start > self.config['settle_timeout']:
                if error > 3.:  # P-only servos stop a degree or two short under gravity; more is wrong
                    raise ValueError(f'Arm did not settle: worst joint error {error:.1f} deg')
                return
            last = now
