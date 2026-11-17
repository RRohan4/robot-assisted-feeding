"""Per-waypoint IK for the spoon: SLSQP over the 5 arm joints, warm-started from the previous waypoint.

Hand-written constraints (no ReKep path solver): spoon tip at the target, spoon axis (+x) along the target
direction, spoon normal (+z) in the vertical plane of the drag (roll = 0). With 5 joints this is exactly
determined for a radial scoop: pan sets the plane, lift/elbow/wrist-flex set tip x, z and pitch.
"""
import numpy as np
from scipy.optimize import minimize

from ..pickup.adapters.mujoco_model import MujocoKinematics


class SpoonIK:
    def __init__(self, spoon, jaw=0.):
        self.k = MujocoKinematics()
        self.spoon, self.jaw = spoon, jaw
        self.bounds = self.k.joint_limits_rad[:5]
        # Hardware only: where the real tip ends up relative to the model for COMMANDED joints, measured with
        # scripts/scoop_real.py --check-center near the bowl: `radial` m short of the model along the arm's
        # pointing direction, `down` m low (servo sag). (0, 0) = trust the model (simulation).
        self.correction = (0., 0.)

    def fk(self, q5):
        """Spoon tip (world) and spoon-frame rotation (columns: axis, lateral, normal)."""
        T = self.k.T_base_gripper(np.r_[q5, self.jaw])
        R = T[:3, :3] @ self.spoon.R_mount
        tip = T[:3, 3] + T[:3, :3] @ self.spoon.mount_offset + R @ self.spoon.tip
        r, dz = self.correction
        return tip - np.array([r*np.cos(q5[0]), r*np.sin(q5[0]), dz]), R

    def solve(self, tip, axis, normal, q0):
        def cost(q):
            p, R = self.fk(q)
            e = np.r_[(p-tip)/.001, (R[:, 0]-axis)/.02, (R[:, 2]-normal)/.02]
            return e @ e + 1e-3*np.sum((q-q0)**2)
        res = minimize(cost, q0, method='SLSQP', bounds=self.bounds, options=dict(maxiter=200, ftol=1e-10))
        q = res.x
        p, R = self.fk(q)
        pos_err = float(np.linalg.norm(p-tip))
        ang_err = float(np.degrees(np.arccos(np.clip(R[:, 0] @ axis, -1, 1))))
        return q, pos_err, ang_err

    def solve_path(self, waypoints, q0, pos_tol, ang_tol_deg):
        """waypoints: list of (tip, axis, normal). Returns (Q, ok, worst_pos_err, worst_ang_err)."""
        Q, q = [], np.asarray(q0, float)
        worst_p = worst_a = 0.
        for tip, axis, normal in waypoints:
            q, pe, ae = self.solve(tip, axis, normal, q)
            if pe > pos_tol or ae > ang_tol_deg:
                # retry from a few perturbed starts before giving up
                for k in range(4):
                    q2, pe2, ae2 = self.solve(tip, axis, normal, q + np.random.default_rng(k).normal(0, .15, 5))
                    if pe2 < pe:
                        q, pe, ae = q2, pe2, ae2
            worst_p, worst_a = max(worst_p, pe), max(worst_a, ae)
            Q.append(q.copy())
            if pe > pos_tol or ae > ang_tol_deg:
                return np.array(Q), False, worst_p, worst_a
        return np.array(Q), True, worst_p, worst_a
