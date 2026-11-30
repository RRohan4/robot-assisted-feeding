"""Model-based kinematics, usable with simulated or hardware joint readings."""
import copy
from pathlib import Path
import xml.etree.ElementTree as ET
from itertools import combinations
import mujoco
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[4]
ROBOT_XML = PROJECT_ROOT / 'sim/vendor/robotstudio_so101/so101.xml'
JOINT_NAMES = ('shoulder_pan', 'shoulder_lift', 'elbow_flex', 'wrist_flex', 'wrist_roll', 'gripper')


def transform(position, rotation):
    T = np.eye(4)
    T[:3, :3] = np.asarray(rotation).reshape(3, 3)
    T[:3, 3] = position
    return T


class MujocoKinematics:
    """Independent FK data; takes only q, never simulator object state."""
    joint_names = JOINT_NAMES

    def __init__(self, table=None, obstacles=()):
        """obstacles: extra static geoms in the base frame, dicts of MuJoCo geom attributes (name, type, size, pos,
        quat as strings or sequences), e.g. keep-out volumes around things that are not in the model."""
        root = ET.parse(ROBOT_XML).getroot()
        root.find('compiler').set('meshdir', str(ROBOT_XML.parent / 'assets'))
        if table is not None:
            n = table.normal
            quat = np.array([1 + n[2], -n[1], n[0], 0.])
            quat /= np.linalg.norm(quat)
            ET.SubElement(root.find('worldbody'), 'geom', name='planning_table', type='plane',
                          size='0 0 .01', pos=' '.join(map(str, -table.offset*n)),
                          quat=' '.join(map(str, quat)))
        for ob in obstacles:
            ET.SubElement(root.find('worldbody'), 'geom', **{
                k: v if isinstance(v, str) else ' '.join(map(str, np.ravel(v))) for k, v in ob.items()})
        self.model = mujoco.MjModel.from_xml_string(ET.tostring(root, encoding='unicode'))
        # Native CCD in MuJoCo 3.8.1 can return a false zero box distance at
        # some base rotations. Use its libccd backend for planning distances.
        self.model.opt.disableflags |= mujoco.mjtDisableBit.mjDSBL_NATIVECCD
        self._data = mujoco.MjData(self.model)
        self._ids = np.array([self.model.joint(n).id for n in self.joint_names])
        self._qadr = self.model.jnt_qposadr[self._ids]
        self.joint_limits_rad = self.model.jnt_range[self._ids].copy()
        actuator_limits = np.array([self.model.actuator(n).ctrlrange for n in self.joint_names])
        self.joint_limits_rad[:, 0] = np.maximum(self.joint_limits_rad[:, 0], actuator_limits[:, 0])
        self.joint_limits_rad[:, 1] = np.minimum(self.joint_limits_rad[:, 1], actuator_limits[:, 1])
        self._site = self.model.site('gripperframe').id
        active = [i for i in range(self.model.ngeom)
                  if self.model.geom_contype[i] or self.model.geom_conaffinity[i]]
        self._pairs = []
        for a, b in combinations(active, 2):
            wa, wb = self.model.body_weldid[self.model.geom_bodyid[[a, b]]]
            if wa == wb:
                continue
            # Same exclusions as MuJoCo: welded and adjacent robot links.
            if wa and wb and (self.model.body_weldid[self.model.body_parentid[wa]] == wb
                              or self.model.body_weldid[self.model.body_parentid[wb]] == wa):
                continue
            self._pairs.append((a, b))

    def fork(self):
        """A copy with its own MjData, for use from another thread (the model is shared and only read)."""
        other = copy.copy(self)
        other._data = mujoco.MjData(self.model)
        other.joint_limits_rad = self.joint_limits_rad.copy()
        return other

    def _update(self, joints_rad):
        self._data.qpos[self._qadr] = joints_rad
        mujoco.mj_kinematics(self.model, self._data)

    def T_base_gripper(self, joints_rad):
        self._update(joints_rad)
        return transform(self._data.site_xpos[self._site], self._data.site_xmat[self._site])

    def clearances(self, joints_rad):
        """Signed robot/table and self distances; object contact is intentional."""
        self._update(joints_rad)
        return np.array([mujoco.mj_geomDistance(self.model, self._data, a, b, .03, None)
                         for a, b in self._pairs])
