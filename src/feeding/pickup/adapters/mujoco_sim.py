"""MuJoCo scene and robot I/O. Only this adapter owns physics and rendering."""
import json
from pathlib import Path
import xml.etree.ElementTree as ET
import mujoco
import numpy as np
from ..interfaces import CameraCalibration, Observation
from .mujoco_model import PROJECT_ROOT, ROBOT_XML, JOINT_NAMES, MujocoKinematics, transform


def load_config(path=None):
    return json.loads(Path(path or PROJECT_ROOT / 'config/pickup_sim.json').read_text())


def scene_xml(config):
    root = ET.parse(ROBOT_XML).getroot()
    root.find('compiler').set('meshdir', str(ROBOT_XML.parent / 'assets'))
    visual = root.find('visual')
    ET.SubElement(visual, 'global', offwidth=str(config['width']), offheight=str(config['height']))
    world = root.find('worldbody')
    ET.SubElement(world, 'light', pos='0.1 -0.3 1.2', dir='0 0 -1', diffuse='0.8 0.8 0.8')
    ET.SubElement(world, 'light', pos='0.3 0.5 0.8', dir='0 0 -1', diffuse='0.4 0.4 0.4')
    half = config['table_half_size']
    z = config['table_top_z']
    ET.SubElement(world, 'geom', name='table', type='box',
                  pos=f'0.15 0 {z-half[2]}', size=' '.join(map(str, half)),
                  rgba='0.25 0.35 0.4 1', friction='0.8 0.005 0.0001')
    length, width, height = config['breadstick_size']
    x, y = config['breadstick_center_xy']
    bread = ET.SubElement(world, 'body', name='breadstick',
                         pos=f'{x} {y} {z+height/2+0.0001}', euler=f"0 0 {config['breadstick_yaw']}")
    ET.SubElement(bread, 'freejoint', name='breadstick_free')
    ET.SubElement(bread, 'geom', name='breadstick_geom', type='box',
                  size=f'{length/2} {width/2} {height/2}', mass=str(config['breadstick_mass']),
                  rgba=' '.join(map(str, config.get('object_rgba', [.78, .48, .18, 1.]))), friction='0.9 0.005 0.0001', condim='4')
    ET.SubElement(world, 'camera', name='overview', pos='0.65 -0.7 0.6',
                  xyaxes='0.814 0.581 0 -0.304 0.426 0.852', fovy='45')
    # A fixed calibrated RGB camera looking toward the work area.
    position = np.array([.30, -.38, .45])
    z_axis = position - np.array([.23, 0, .02])
    z_axis /= np.linalg.norm(z_axis)
    x_axis = np.cross([0., 0., 1.], z_axis)
    x_axis /= np.linalg.norm(x_axis)
    y_axis = np.cross(z_axis, x_axis)
    ET.SubElement(world, 'camera', name='external_cam', pos=' '.join(map(str, position)),
                  xyaxes=' '.join(map(str, np.r_[x_axis, y_axis])), fovy='45')
    return ET.tostring(root, encoding='unicode')


class MujocoSimulation:
    def __init__(self, config=None):
        self.config = config or load_config()
        self.model = mujoco.MjModel.from_xml_string(scene_xml(self.config))
        self.data = mujoco.MjData(self.model)
        self.kinematics = MujocoKinematics()
        self._joint_ids = np.array([self.model.joint(n).id for n in JOINT_NAMES])
        self._qadr = self.model.jnt_qposadr[self._joint_ids]
        self._act_ids = np.array([self.model.actuator(n).id for n in JOINT_NAMES])
        self._camera = self.model.camera(self.config.get('camera', 'wrist_cam')).id
        self._grasp = self.model.site('gripperframe').id
        q = self.config['observation_joints_rad']
        self.data.qpos[self._qadr] = q
        self.data.ctrl[self._act_ids] = q
        mujoco.mj_forward(self.model, self.data)
        T_base_gripper = transform(self.data.site_xpos[self._grasp], self.data.site_xmat[self._grasp])
        # MuJoCo cameras look down -Z with +Y up; shared inputs use OpenCV axes.
        R_camera_cv = self.data.cam_xmat[self._camera].reshape(3, 3) @ np.diag([1., -1., -1.])
        T_base_camera = transform(self.data.cam_xpos[self._camera], R_camera_cv)
        T_gripper_camera = np.linalg.inv(T_base_gripper) @ T_base_camera
        w, h = self.config['width'], self.config['height']
        focal = h / (2 * np.tan(np.deg2rad(self.model.cam_fovy[self._camera]) / 2))
        self.calibration = CameraCalibration(np.array([[focal, 0, w/2], [0, focal, h/2], [0, 0, 1.]]),
                                             np.zeros(5), T_gripper_camera, w, h,
                                             T_base_camera if self.config.get('camera') == 'external_cam' else None)
        self._renderer = None
        self.on_step = None
        self.advance(self.config['settle_seconds'])

    def advance(self, seconds):
        for _ in range(int(np.ceil(seconds / self.model.opt.timestep))):
            mujoco.mj_step(self.model, self.data)
            if self.on_step is not None:
                self.on_step(self)
        mujoco.mj_forward(self.model, self.data)

    def render(self, camera='wrist_cam'):
        if self._renderer is None:
            self._renderer = mujoco.Renderer(self.model, self.config['height'], self.config['width'])
        self._renderer.update_scene(self.data, camera=camera)
        return self._renderer.render().copy()

    def camera_pose(self, camera):
        """Simulator ground truth T_base_camera in OpenCV axes; for tests only."""
        cam = self.model.camera(camera).id
        return transform(self.data.cam_xpos[cam], self.data.cam_xmat[cam].reshape(3, 3) @ np.diag([1., -1., -1.]))

    def camera_intrinsics(self, camera):
        w, h = self.config['width'], self.config['height']
        focal = h / (2 * np.tan(np.deg2rad(self.model.cam_fovy[self.model.camera(camera).id]) / 2))
        return np.array([[focal, 0, w/2], [0, focal, h/2], [0, 0, 1.]])

    def observe(self):
        # Stepping is explicit: state and image are sampled at the same sim time.
        return Observation(self.render(self.config.get('camera', 'wrist_cam')),
                           self.data.qpos[self._qadr].copy(), float(self.data.time))

    def joint_positions(self):
        return self.data.qpos[self._qadr].copy()

    def wait(self, seconds):
        self.advance(seconds)

    def command_joints(self, target_rad, *, max_delta_rad):
        target = np.asarray(target_rad, dtype=float)
        # Validate once at the command boundary, rather than inside every FK call.
        limits = self.kinematics.joint_limits_rad
        actuator_limits = self.model.actuator_ctrlrange[self._act_ids]
        lower = np.maximum(limits[:, 0], actuator_limits[:, 0])
        upper = np.minimum(limits[:, 1], actuator_limits[:, 1])
        if (target.shape != (6,) or not np.isfinite(target).all()
                or np.any(target < lower) or np.any(target > upper)):
            raise ValueError('Expected six finite joint targets within model and actuator limits')
        if not np.isfinite(max_delta_rad) or not 0 < max_delta_rad <= 0.1:
            raise ValueError('Command bound must be in (0, 0.1] radians')
        measured = self.data.qpos[self._qadr]
        commanded = self.data.ctrl[self._act_ids]
        arm_tracking = np.abs(target[:5]-measured[:5])
        arm_increment = np.abs(target[:5]-commanded[:5])
        jaw_increment = abs(target[-1]-commanded[-1])
        if (np.any(arm_tracking > max_delta_rad) or np.any(arm_increment > max_delta_rad)
                or jaw_increment > max_delta_rad):
            raise ValueError('Joint command exceeds bounded increment')
        self.data.ctrl[self._act_ids] = target

    def stop(self):
        self.data.ctrl[self._act_ids] = self.data.qpos[self._qadr]

    def close(self):
        if self._renderer is not None:
            self._renderer.close()
            self._renderer = None

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()
