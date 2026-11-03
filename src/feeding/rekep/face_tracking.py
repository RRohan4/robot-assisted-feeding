"""Face keypoints for feeding, re-observed every control step (ReKep's keypoint tracking).

    6 the mouth (centre of the inner lips)
    7 the feed point, standoff in front of the mouth along the face normal made horizontal
    8 the line-up point, lineup_distance out along the same line (the start of the straight approach)

External camera (main source), in a background thread at the camera rate: MediaPipe's face mesh (landmark
pixels plus its own relative depth per landmark) is lifted to 3D and fitted (scale, rotation, translation) to
the RealSense depth at the landmarks, dropping outliers such as food in front of the mouth; the face pose is
then One Euro filtered and the face's convex hull becomes the head model for food_clearance (utils.py).

Wrist camera (fallback once the arm blocks the external view near the face): no depth, so the distance
comes from the person's eye spacing, which the external camera measures while it sees the face. Distance is
eye_spacing / (separation of the two eye rays), exact when the face looks at the camera and too far by
1/cos(head turn) otherwise. The face normal is kept from the last external view.
"""
import threading
import time
from dataclasses import dataclass, replace

import numpy as np

# MediaPipe face mesh indices; the lips are the ones mouth_tracking.py uses.
from ..mouth_tracking import CORNERS, LOWER, UPPER

EYES = (33, 263)   # outer eye corners
NOSE, CHIN = 1, 152
LIPS = (*CORNERS, *UPPER, *LOWER)


FACE_MESH = 468          # landmarks of the face mesh (the rest are irises)
FOREHEAD = 10


@dataclass
class FaceObservation:
    mouth: np.ndarray        # base frame, m
    normal: np.ndarray       # unit, out of the face
    open_ratio: float        # inner-lip gap / mouth width
    eye_distance: float      # m
    time: float
    source: str
    points: np.ndarray = None  # fitted face mesh (468, 3), base frame
    shape: np.ndarray = None   # convex hull of the face as planes (F, 4) in the face frame (face_frame)


def mouth_open_ratio(pts):
    gap = np.linalg.norm(pts[list(UPPER)] - pts[list(LOWER)], axis=1).mean()
    return float(gap/np.linalg.norm(pts[CORNERS[0]] - pts[CORNERS[1]]))


def similarity_fit(source, target):
    """Scale s, rotation R, translation t minimising |s R source + t - target|^2 (Umeyama)."""
    mu_s, mu_t = source.mean(0), target.mean(0)
    a, b = source-mu_s, target-mu_t
    U, S, Vt = np.linalg.svd(b.T @ a/len(a))
    D = np.diag([1., 1., np.sign(np.linalg.det(U @ Vt))])
    R = U @ D @ Vt
    s = np.trace(np.diag(S) @ D)/(a**2).sum(1).mean()
    return s, R, mu_t - s*R @ mu_s


def face_geometry(pts, z, depth, K, T_base_camera, t=0., min_anchors=30, outlier=.015):
    """Fitted face from landmark pixels (N, 2), MediaPipe's relative depth z (N, pixels) and depth (m).

    MediaPipe's mesh, put at the face's depth, gives the face's shape; the depth image gives where it really
    is. The mesh is fitted to the depth at landmarks away from the lips (the mouth may be open, or food in
    front of it), dropping landmarks more than `outlier` off; so the depth sets the scale and position from
    hundreds of points, and hidden parts of the face still come from the mesh. None if too few landmarks
    have depth or the result is implausible."""
    H, W = depth.shape
    uv, zr = pts[:FACE_MESH], z[:FACE_MESH]
    u, v = np.round(uv).astype(int).T
    inside = (u >= 0) & (u < W) & (v >= 0) & (v < H)
    d = np.zeros(FACE_MESH)
    d[inside] = depth[v[inside], u[inside]]
    anchor = d > 0
    anchor[list(LIPS)] = False
    if anchor.sum() < min_anchors:
        return None
    fx, fy, cx, cy = K[0, 0], K[1, 1], K[0, 2], K[1, 2]
    z0 = np.median(d[anchor]/(1 + zr[anchor]/fx))
    mesh_z = z0*(1 + zr/fx)  # MediaPipe's shape at the face's depth (camera frame)
    mesh = np.c_[(uv[:, 0]-cx)*mesh_z/fx, (uv[:, 1]-cy)*mesh_z/fy, mesh_z]
    measured = np.c_[(uv[:, 0]-cx)*d/fx, (uv[:, 1]-cy)*d/fy, d]
    keep = anchor.copy()
    for _ in range(3):
        s, R, tr = similarity_fit(mesh[keep], measured[keep])
        residual = np.linalg.norm(mesh*s @ R.T + tr - measured, axis=1)
        keep = anchor & (residual < outlier)
        if keep.sum() < min_anchors:
            return None
    fitted = (mesh*s @ R.T + tr) @ T_base_camera[:3, :3].T + T_base_camera[:3, 3]
    eyes, nose, chin = fitted[list(EYES)], fitted[NOSE], fitted[CHIN]
    eye_distance = float(np.linalg.norm(eyes[1]-eyes[0]))
    if not .04 < eye_distance < .12:  # outer eye corners are ~9 cm apart; anything else is a bad fit
        return None
    normal = np.cross(eyes[1]-eyes[0], chin-eyes.mean(0))
    normal /= np.linalg.norm(normal)
    if (nose-(eyes[0]+eyes[1]+chin)/3) @ normal < 0:  # the nose sticks out of the face
        normal = -normal
    return FaceObservation(fitted[list(LIPS)].mean(0), normal, mouth_open_ratio(pts), eye_distance, t, 'external',
                           points=fitted)


def face_rotation(face):
    """Face orientation: columns side (eye to eye), up, out (the normal)."""
    side = face.points[EYES[1]]-face.points[EYES[0]]
    side -= (side @ face.normal)*face.normal
    side /= np.linalg.norm(side)
    return np.c_[side, np.cross(face.normal, side), face.normal]


def face_frame(mouth, normal):
    """The frame food_clearance reads the head shape in: origin at the mouth, x out of the face (the normal
    made horizontal, as for the feed keypoints), z up. Columns of the rotation are its axes in the base frame."""
    out = np.r_[normal[:2], 0.]
    out /= np.linalg.norm(out)
    up = np.array([0., 0., 1.])
    return np.c_[out, np.cross(up, out), up]


def hull_planes(points, neck_drop=.10, neck_back=.03):
    """Convex hull of face points (face frame) as planes (F, 4): normal . x + offset <= 0 inside. The jaw line
    is also extruded neck_drop down and neck_back back, so food can't come in under the chin."""
    from scipy.spatial import ConvexHull
    jaw = points[points[:, 2] < -.02]
    neck = jaw + [-neck_back, 0., -neck_drop]
    return ConvexHull(np.vstack([points, neck])).equations


def default_face_shape():
    """A generic head (dry runs, and until a face is fitted): half an ellipsoid 18 cm deep, 15 cm wide and
    22 cm tall, its front at the mouth, with a nose 2 cm out."""
    a = np.linspace(-np.pi/2, np.pi/2, 13)
    side, up = np.meshgrid(a, a)
    front = np.c_[(np.cos(side)*np.cos(up)).ravel()*.09 - .09, (np.sin(side)*np.cos(up)).ravel()*.075,
                  np.sin(up).ravel()*.11 + .03]
    return hull_planes(np.vstack([front, [[.02, 0., .035]]]))


class OneEuro:
    """One Euro filter (Casiez et al. 2012) for a vector or a rotation: a low-pass whose cutoff rises with
    speed, so a still face is smoothed hard (no jitter for the arm to chase) and a moving one is followed with
    little lag. Speed is the norm of the (filtered) rate, so all components move together (a rigid face)."""

    def __init__(self, min_cutoff, beta, d_cutoff=1., rotation=False):
        self.min_cutoff, self.beta, self.d_cutoff, self.rotation = min_cutoff, beta, d_cutoff, rotation
        self.x = self.rate = self.t = None

    @staticmethod
    def _alpha(dt, cutoff):
        return 1/(1 + 1/(2*np.pi*cutoff*dt))

    def __call__(self, x, t):
        from scipy.spatial.transform import Rotation
        if self.x is None or t <= self.t:
            self.x, self.rate, self.t = x, np.zeros(3) if self.rotation else np.zeros_like(x), t
            return x
        dt, self.t = t-self.t, t
        delta = Rotation.from_matrix(self.x.T @ x).as_rotvec() if self.rotation else x-self.x
        a = self._alpha(dt, self.d_cutoff)
        self.rate = a*delta/dt + (1-a)*self.rate
        a = self._alpha(dt, self.min_cutoff + self.beta*np.linalg.norm(self.rate))
        self.x = self.x @ Rotation.from_rotvec(a*delta).as_matrix() if self.rotation else self.x + a*delta
        return self.x


def sensor_rays(camera, pts):
    """Undistorted (x/z, y/z) in the wrist camera's sensor frame, the frame T_gripper_camera maps from."""
    import cv2
    turn, shift = camera.to_rotated[:, :2], camera.to_rotated[:, 2]
    sensor = (pts-shift) @ np.linalg.inv(turn).T
    return cv2.undistortPoints(sensor.reshape(-1, 1, 2), camera.camera_matrix, camera.dist).reshape(-1, 2)


def wrist_face_geometry(pts, rays, eye_distance, normal, T_base_wrist_camera, t=0.):
    """Mouth from the wrist camera: eye_distance sets the scale. rays are sensor_rays of [eye, eye, mouth]."""
    z = eye_distance/np.linalg.norm(rays[1]-rays[0])
    mouth = T_base_wrist_camera[:3, :3] @ (z*np.r_[rays[2], 1.]) + T_base_wrist_camera[:3, 3]
    return FaceObservation(mouth, normal, mouth_open_ratio(pts), eye_distance, t, 'wrist')


class FaceTracker:
    """Background thread: external RealSense first, the wrist camera when the external view loses the face.

    latest() is One Euro filtered (face pose: mouth position and face rotation) so the solver does not chase
    landmark jitter, and carries the face's shape (hull planes in the face frame, averaged over frames).
    """

    def __init__(self, config, camera_config, intrinsics, T_base_camera, wrist=None):
        self.config, self.camera_config = config, camera_config
        self.K, self.T = intrinsics, T_base_camera
        self.wrist = wrist   # (WristCamera, T_gripper_camera, pose_fn) or None
        self._latest = self._eye_distance = self._normal = self.last_rgb = None
        self._lock, self._stop = threading.Lock(), threading.Event()
        self._error = None

    def start(self):
        from ..mouth_tracking import FaceFinder
        import pyrealsense2 as rs
        c = self.camera_config
        self._pipeline, rs_config = rs.pipeline(), rs.config()
        rs_config.enable_stream(rs.stream.color, c['width'], c['height'], rs.format.rgb8, c['fps'])
        rs_config.enable_stream(rs.stream.depth, c['width'], c['height'], rs.format.z16, c['fps'])
        profile = self._pipeline.start(rs_config)
        self._align = rs.align(rs.stream.color)
        self._scale = profile.get_device().first_depth_sensor().get_depth_scale()*c['depth_scale_correction']
        self._finder = FaceFinder(c['width'], c['height'])
        if self.wrist is not None:
            self.wrist[0].camera.connect()
            self._wrist_finder = FaceFinder(*self.wrist[0].size)
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()
        return self

    def stop(self):
        self._stop.set()
        self._thread.join(timeout=2)
        self._pipeline.stop()
        if self.wrist is not None:
            self.wrist[0].camera.disconnect()

    def latest(self):
        if self._error is not None:
            raise RuntimeError('Face tracking stopped') from self._error
        with self._lock:
            return self._latest

    def _run(self):
        try:
            while not self._stop.is_set():
                frames = self._align.process(self._pipeline.wait_for_frames())
                t = time.monotonic()
                rgb = np.asanyarray(frames.get_color_frame().get_data()).copy()
                self.last_rgb = rgb  # for live overlays (experiments/check_face_tracking.py)
                depth = np.asanyarray(frames.get_depth_frame().get_data())*self._scale
                pts = self._finder(rgb)
                face = None if pts is None else face_geometry(pts, self._finder.z, depth, self.K, self.T, t)
                if face is not None:
                    self._eye_distance, self._normal = face.eye_distance, face.normal
                elif self.wrist is not None and self._eye_distance is not None:
                    face = self._observe_wrist()
                if face is not None:
                    self._update(face)
        except Exception as error:  # surfaced by latest(), so the control loop stops
            self._error = error

    def _observe_wrist(self):
        camera, T_gripper_camera, pose_fn = self.wrist
        pts = self._wrist_finder(camera.read())
        if pts is None:
            return None
        rays = sensor_rays(camera, np.vstack([pts[list(EYES)], pts[list(LIPS)].mean(0)]))
        return wrist_face_geometry(pts, rays, self._eye_distance, self._normal, pose_fn() @ T_gripper_camera,
                                   time.monotonic())

    def _update(self, face):
        c = self.config
        with self._lock:
            old = self._latest
            if old is None or face.time-old.time >= c['lost_timeout']:  # first sight, or back after a dropout
                self._mouth = OneEuro(c['face_min_cutoff'], c['face_beta_position'])
                self._rotation = OneEuro(c['face_min_cutoff'], c['face_beta_rotation'], rotation=True)
                self._local = None
            mouth = self._mouth(face.mouth, face.time)
            if face.points is None:  # wrist camera: position only, rotation and shape kept
                self._latest = replace(face, mouth=mouth, shape=None if old is None else old.shape)
                return
            normal = self._rotation(face_rotation(face), face.time)[:, 2]
            local = (face.points-face.mouth) @ face_frame(face.mouth, face.normal)  # shape only, not pose
            a = c['face_shape_smoothing']
            self._local = local if self._local is None else a*local + (1-a)*self._local
            self._latest = replace(face, mouth=mouth, normal=normal, shape=hull_planes(self._local))


def feed_keypoints(face, config):
    """Keypoints 6 (mouth), 7 (feed point, standoff out) and 8 (line-up point, lineup_distance out), out from
    the mouth along the face normal made horizontal, so food comes in level whatever the head tilt (and the
    camera's view of it)."""
    out = np.r_[face.normal[:2], 0.]
    out /= np.linalg.norm(out)
    return np.array([face.mouth, face.mouth + config['standoff']*out, face.mouth + config['lineup_distance']*out])
