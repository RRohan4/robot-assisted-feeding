"""ReKep stage 4: path solver.

Finds a path from the current configuration to the sub-goal. As in ReKep, the
decision variables are the interior control points between fixed start and goal
(3 to 6 points in total, more for longer moves); the path is densely sampled
between them and scored by ReKep's weighted costs:
    collision    0.5   table and self-collision at every interior sample
    path_length  4.0   joint-space length
    path         200   this stage's path constraints at every interior sample
Held keypoints move with the gripper along the path.

Deviations: control points are joint configurations rather than 6-DoF poses
(5-joint arm, see subgoal_solver.py), so ReKep's IK cost disappears. ReKep goes
to dual_annealing when it has no previous solution; a straight line is usually
already valid here, so we refine that with SLSQP first and fall back to
dual_annealing only if the result fails the checks.
"""
import time

import numpy as np
from scipy.optimize import dual_annealing, minimize

from .utils import interpolate_path, normalize_vars, smooth_hinge, transform_keypoints, unnormalize_vars


class PathSolver:
    def __init__(self, config, env):
        self.config, self.env = config, env

    def objective(self, opt_vars, bounds, start, goal, jaw, T_start, keypoints, keypoint_movable_mask,
                  path_constraints, return_debug_dict=False):
        w = self.config['weights']
        kinematics = self.env.kinematics
        control = np.vstack([start, unnormalize_vars(opt_vars.reshape(-1, 5), bounds), goal])
        dense = interpolate_path(control, self.config['interpolate_step_rad'])
        margin = self.config['clearance']
        clearances = np.array([np.min(kinematics.clearances(np.r_[q, jaw])) for q in dense[:-1]])
        violations = []
        for q in dense[:-1]:
            T = kinematics.T_base_gripper(np.r_[q, jaw])
            moved = transform_keypoints(T @ np.linalg.inv(T_start), keypoints, keypoint_movable_mask)
            violations += [float(f(T[:3, 3], moved)) for f in path_constraints]
        debug = dict(collision_cost=w['collision']*np.sum(np.clip(margin-clearances, 0, None))/margin,
                     path_length_cost=w['path_length']*np.sum(np.linalg.norm(np.diff(control, axis=0), axis=1)),
                     path_constraint_cost=w['path']*np.sum(smooth_hinge(violations, self.config['hinge_softness'])),
                     path_violation=violations, min_clearance=float(clearances.min()) if len(clearances) else np.inf)
        cost = debug['collision_cost'] + debug['path_length_cost'] + debug['path_constraint_cost']
        debug['total_cost'] = cost
        return (cost, debug, dense) if return_debug_dict else cost

    def solve(self, start_joints, goal_joints, jaw, keypoints, keypoint_movable_mask, path_constraints,
              from_scratch=True):
        """Returns the dense joint path (start excluded, goal last) and a debug dict (with 'success').
        from_scratch=False: SLSQP from the straight line only, no dual_annealing fallback (bounded time, for
        the tracked loop, which re-solves anyway)."""
        t0 = time.time()
        kinematics = self.env.kinematics
        bounds = kinematics.joint_limits_rad[:5]
        distance = np.max(np.abs(goal_joints-start_joints))
        num_control_points = int(np.clip(np.ceil(distance/self.config['control_point_step_rad'])+1, 3, 6))
        interior = [start_joints + f*(goal_joints-start_joints) for f in np.linspace(0, 1, num_control_points)[1:-1]]
        x0 = np.clip(normalize_vars(np.array(interior), bounds), -1, 1).ravel()
        args = (bounds, start_joints, goal_joints, jaw, kinematics.T_base_gripper(np.r_[start_joints, jaw]),
                keypoints, keypoint_movable_mask, path_constraints)
        local = dict(method='SLSQP', bounds=[(-1, 1)]*len(x0), options=self.config['minimizer_options'])
        for scratch in ((False, True) if from_scratch else (False,)):
            if scratch:
                result = dual_annealing(self.objective, bounds=[(-1, 1)]*len(x0), args=args, x0=x0, seed=0,
                                        maxfun=self.config['sampling_maxfun'], no_local_search=True)
            else:
                result = minimize(self.objective, x0, args=args, **local)
            _, debug, dense = self.objective(result.x, *args, return_debug_dict=True)
            debug['success'] = bool(debug['min_clearance'] >= 0 and
                                    all(v <= self.config['constraint_tolerance'] for v in debug['path_violation']))
            if debug['success']:
                break
        debug.update(type='path_solver', from_scratch=scratch, num_control_points=num_control_points,
                     num_poses=len(dense), solve_time=time.time()-t0)
        return dense, debug
