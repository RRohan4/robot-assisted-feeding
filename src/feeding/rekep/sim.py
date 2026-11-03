"""Dry runs without hardware: a synthetic object scene and a scripted face.

Main(sim=True) uses these in place of the camera, Molmo and MediaPipe, so the ReKep program, the solvers and
the tracked feeding loop run end to end against the MuJoCo kinematics.
"""
import numpy as np

from .face_tracking import FaceObservation
from .keypoint_proposal import Scene


def object_scene(centre=(.25, 0.), yaw_deg=90., length=.15, diameter=.012, table_z=0., inset=.025):
    """Keypoints 0-5 laid out as keypoint_proposal.py reads them off a straight object (a breadstick)."""
    axis = np.array([np.cos(np.deg2rad(yaw_deg)), np.sin(np.deg2rad(yaw_deg)), 0.])
    top = np.array([*centre, table_z+diameter])
    if np.linalg.norm(top+length/2*axis) < np.linalg.norm(top-length/2*axis):  # end 1 nearer the base
        axis = -axis
    inset = min(inset, length/4)
    keypoints = np.array([top, top-length/2*axis, top+length/2*axis, [*centre, table_z],
                          top-(length/2-inset)*axis, top+(length/2-inset)*axis])
    return keypoints, Scene(np.array([0, 0, 1.]), -table_z, diameter, diameter, [])


class SimFaceTracker:
    """A face that sways side to side. dropouts: (start, end) seconds with no observation, as when the arm
    blocks the camera."""

    def __init__(self, clock, mouth=(.32, 0., .26), normal=(-1., 0., 0.), sway=.015, period=6., dropouts=(),
                 eye_distance=.09):
        self.clock = clock
        self.mouth, self.normal = np.array(mouth, float), np.array(normal, float)/np.linalg.norm(normal)
        self.sway, self.period, self.dropouts, self.eye_distance = sway, period, dropouts, eye_distance
        self.t0 = clock()

    def start(self):
        return self

    def stop(self):
        pass

    def mouth_at(self, t):
        side = np.cross([0, 0, 1.], self.normal)
        return self.mouth + self.sway*np.sin(2*np.pi*t/self.period)*side

    def latest(self):
        now = self.clock()
        t = now-self.t0
        if any(a <= t < b for a, b in self.dropouts):
            return None
        return FaceObservation(self.mouth_at(t), self.normal.copy(), .3, self.eye_distance, now, 'sim')
