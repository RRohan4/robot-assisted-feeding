"""Fixed external camera: capture backends and automatic camera-to-base calibration.

The arm visits many poses; in each, something locates the gripper tip in the
colour image (a click, or a pointing model) while forward kinematics locates
the same tip in the base frame. T_base_camera is the pose that best reprojects
the FK tips onto the located pixels. The tip's offset from `gripperframe` is
estimated jointly, so only a rough guess is needed. No depth is used, so the
fit depends only on the colour intrinsics. Rerun whenever the camera moves.
"""
from dataclasses import dataclass
import cv2
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation


@dataclass(frozen=True)
class Frame:
    rgb: np.ndarray         # HxWx3 uint8
    intrinsics: np.ndarray  # 3x3 OpenCV camera matrix


class SimExternalCamera:
    def __init__(self, sim, camera='external_cam'):
        self.sim, self.camera = sim, camera
        self.intrinsics = sim.camera_intrinsics(camera)

    def capture(self):
        return Frame(self.sim.render(self.camera), self.intrinsics)


class RealSenseCamera:
    """D400-series colour stream with factory intrinsics. Colour distortion is ignored."""
    def __init__(self, width=640, height=480, fps=30):
        import pyrealsense2 as rs
        self.pipeline = rs.pipeline()
        config = rs.config()
        config.enable_stream(rs.stream.color, width, height, rs.format.rgb8, fps)
        profile = self.pipeline.start(config)
        i = profile.get_stream(rs.stream.color).as_video_stream_profile().get_intrinsics()
        self.intrinsics = np.array([[i.fx, 0, i.ppx], [0, i.fy, i.ppy], [0, 0, 1.]])
        for _ in range(30):  # let auto-exposure settle
            self.pipeline.wait_for_frames()

    def capture(self):
        for _ in range(3):  # drop frames buffered while the arm was moving
            frames = self.pipeline.wait_for_frames()
        return Frame(np.asanyarray(frames.get_color_frame().get_data()).copy(), self.intrinsics)

    def close(self):
        self.pipeline.stop()


class ClickLocator:
    """Operator clicks the gripper tip. Enter/space accepts, s skips this pose, q aborts."""
    window = 'Click the gripper tip'

    def __call__(self, frame, predicted=None):
        image = cv2.cvtColor(frame.rgb, cv2.COLOR_RGB2BGR)
        clicked = []
        cv2.namedWindow(self.window)
        cv2.setMouseCallback(self.window, lambda event, x, y, *_: clicked.append((x, y))
                             if event == cv2.EVENT_LBUTTONDOWN else None)
        while True:
            canvas = image.copy()
            if predicted is not None:
                cv2.circle(canvas, tuple(np.round(predicted).astype(int)), 12, (0, 200, 255), 1)
            if clicked:
                cv2.drawMarker(canvas, clicked[-1], (0, 255, 0), cv2.MARKER_CROSS, 18, 2)
            cv2.putText(canvas, 'click tip | Enter accept | s skip | q quit', (10, 22),
                        cv2.FONT_HERSHEY_SIMPLEX, .55, (0, 0, 255), 2)
            cv2.imshow(self.window, canvas)
            key = cv2.waitKey(20) & 0xff
            if key in (13, 10, 32) and clicked:
                return np.array(clicked[-1], float)
            if key == ord('s'):
                return None
            if key in (ord('q'), 27):
                raise KeyboardInterrupt


def project(T_base_camera, intrinsics, points_base):
    T_camera_base = np.linalg.inv(T_base_camera)
    pc = np.atleast_2d(points_base) @ T_camera_base[:3, :3].T + T_camera_base[:3, 3]
    uv = pc @ intrinsics.T
    return uv[:, :2]/uv[:, 2:], pc[:, 2]


def solve(pixels, T_base_grippers, offset, intrinsics):
    """Jointly fit T_base_camera and the tip offset in the gripper frame by reprojection.

    The offset is observable only when the wrist orientation varies between samples.
    Returns (T_base_camera, offset, per-sample pixel errors).
    """
    uv = np.asarray(pixels, float)
    G = np.asarray(T_base_grippers)
    tips = lambda o: G[:, :3, :3] @ o + G[:, :3, 3]
    _, rvec, tvec = cv2.solvePnP(tips(np.asarray(offset, float)), uv, intrinsics, None, flags=cv2.SOLVEPNP_SQPNP)

    def residuals(x):
        R = Rotation.from_rotvec(x[:3]).as_matrix()  # camera <- base
        pc = tips(x[6:]) @ R.T + x[3:6]
        p = pc @ intrinsics.T
        return (p[:, :2]/p[:, 2:] - uv).ravel()

    fit = least_squares(residuals, np.r_[rvec.ravel(), tvec.ravel(), offset], loss='soft_l1', f_scale=3.)
    T_camera_base = np.eye(4)
    T_camera_base[:3, :3] = Rotation.from_rotvec(fit.x[:3]).as_matrix()
    T_camera_base[:3, 3] = fit.x[3:6]
    return np.linalg.inv(T_camera_base), fit.x[6:], np.linalg.norm(residuals(fit.x).reshape(-1, 2), axis=1)


class ExternalCameraCalibrator:
    """Moves the arm through poses capturing frames, then labels the tip in all of them and solves.

    Motion and labelling are separate so an operator can click every frame at the end.
    `move(q)` must execute a smooth, collision-checked motion (e.g. the pickup
    controller's `_move`) and raise ValueError if the motion is refused. Start
    with the tip in view; the first pass is a spread of poses around the start.
    """
    def __init__(self, robot, camera, kinematics, move, *, offset=(0., 0., 0.),
                 table_z=0., min_gripper_height=.05, seed=0):
        self.robot, self.camera, self.kinematics, self.move = robot, camera, kinematics, move
        self.offset = np.asarray(offset, float)
        self.table_z, self.min_height = table_z, min_gripper_height
        self.rng = np.random.default_rng(seed)
        self.samples = []
        self.estimate = None

    def feasible(self, q):
        limits = self.kinematics.joint_limits_rad
        if np.any(q < limits[:, 0]) or np.any(q > limits[:, 1]):
            return False
        if self.kinematics.T_base_gripper(q)[2, 3] < self.table_z + self.min_height:
            return False
        return np.min(self.kinematics.clearances(q)) > .01

    def tour(self, poses):
        ordered, current = [], self.robot.joint_positions()[:5]
        poses = list(poses)
        while poses:
            i = int(np.argmin([np.max(np.abs(q[:5]-current)) for q in poses]))
            current = poses[i][:5]
            ordered.append(poses.pop(i))
        return ordered

    def spread(self, count, step=(.3, .25, .25, .4, 1.), candidates=400):
        """Poses around the start, chosen far apart in tip position and wrist direction."""
        start = self.robot.joint_positions()
        pool = []
        for _ in range(candidates):
            q = start.copy()
            q[:5] += self.rng.uniform(-1, 1, 5)*step
            if self.feasible(q):
                G = self.kinematics.T_base_gripper(q)
                pool.append((q, np.r_[G[:3, 3], .03*G[:3, 2]]))
        return self.tour(self._farthest(pool, count, [start]))

    def predicted_visible(self, count, candidates=800, margin=40):
        """Spread-out poses that the current estimate says will show the tip."""
        T, offset = self.estimate
        frame = self.camera.capture()
        h, w = frame.rgb.shape[:2]
        anchors = [s['q'] for s in self.samples]
        pool = []
        for _ in range(candidates):
            q = anchors[self.rng.integers(len(anchors))].copy()
            q[:5] += self.rng.uniform(-1, 1, 5)*(.5, .4, .4, .5, 1.2)
            G = self.kinematics.T_base_gripper(q)
            tip = G[:3, :3] @ offset + G[:3, 3]
            (u, v), depth = (a[0] for a in project(T, frame.intrinsics, tip))
            if .15 < depth < 2. and margin < u < w-margin and margin < v < h-margin and self.feasible(q):
                pool.append((q, np.r_[tip, .03*G[:3, 2]]))
        return self.tour(self._farthest(pool, count, anchors))

    def _farthest(self, pool, count, existing):
        chosen = []
        seen = [np.r_[self.kinematics.T_base_gripper(a)[:3, 3], 0, 0, 0] for a in existing]
        while pool and len(chosen) < count:
            i = int(np.argmax([min(np.linalg.norm(f-s) for s in seen) for _, f in pool]))
            q, f = pool.pop(i)
            chosen.append(q)
            seen.append(f)
        return chosen

    def collect(self, poses, settle_s=.5):
        """Visit each pose and capture (joints, frame); returns to the start pose afterwards."""
        start, captures = self.robot.joint_positions(), []
        for i, q in enumerate(poses):
            try:
                self.move(q)
            except ValueError as error:
                print(f'Pose {i}: skipped ({error})', flush=True)
                continue
            self.robot.wait(settle_s)
            captures.append(dict(q=self.robot.joint_positions(), frame=self.camera.capture()))
            print(f'Pose {i}: captured', flush=True)
        self.move(start)
        return captures

    def label(self, captures, locate):
        """`locate(frame, predicted_px)` returns the tip pixel or None if it is not visible."""
        for c in captures:
            predicted = None
            if self.estimate is not None:
                T, offset = self.estimate
                G = self.kinematics.T_base_gripper(c['q'])
                predicted = project(T, c['frame'].intrinsics, G[:3, :3] @ offset + G[:3, 3])[0][0]
            pixel = locate(c['frame'], predicted)
            if pixel is not None:
                self.samples.append(dict(q=c['q'], pixel=np.asarray(pixel, float),
                                         intrinsics=c['frame'].intrinsics))

    def solve(self):
        G = [self.kinematics.T_base_gripper(s['q']) for s in self.samples]
        result = solve([s['pixel'] for s in self.samples], G, self.offset if self.estimate is None
                       else self.estimate[1], self.samples[0]['intrinsics'])
        self.estimate = result[:2]
        return result
