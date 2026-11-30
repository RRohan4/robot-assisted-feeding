"""ReKep stage 3: sub-goal solver.

Finds the arm configuration at the end of a stage by minimising ReKep's weighted
sum of costs; each constraint enters as 200 * max(cost, 0):
    collision  0.8   table and self-collision (MuJoCo distances; ReKep: SDF of the scene)
    init_pose  1.0   stay near the current gripper pose (rotation weighted 1.5)
    reset_reg  0.2   stay near the halfway joint configuration
    grasp      10.0  grasp stages: approach pointing down, as ReKep, and (ours)
                     finger closing axis perpendicular to the object's long axis
    subgoal    200   this stage's sub-goal constraints
    path       200   this stage's path constraints
(ours: max(cost, 0) is rounded over hinge_softness, see utils.smooth_hinge)
Keypoints held by the gripper move with the candidate gripper pose, as in ReKep.

Deviation: ReKep optimises the 6-DoF end-effector pose and adds an IK
reachability cost. The SO-101 has 5 joints, so most 6-DoF poses are not
reachable; we optimise the joint angles directly and that cost disappears.
Optimisers as ReKep: dual_annealing with an SLSQP local search from scratch,
plain SLSQP when warm-started from the previous solution (initial_guess; the
current joints when none is given).
"""
import time

import numpy as np
from scipy.optimize import dual_annealing, minimize
from scipy.spatial.transform import Rotation

from .utils import normalize_vars, smooth_hinge, transform_keypoints, unnormalize_vars


class SubgoalSolver:
    def __init__(self, config, env):
        self.config, self.env = config, env

    def objective(self, opt_vars, bounds, jaw, T_current, keypoints, keypoint_movable_mask, goal_constraints,
                  path_constraints, is_grasp_stage, grasp_axis, reset_joints, return_debug_dict=False):
        w = self.config['weights']
        kinematics = self.env.kinematics
        q = np.r_[unnormalize_vars(opt_vars, bounds), jaw]
        T = kinematics.T_base_gripper(q)
        debug = {}
        margin = self.config['clearance']
        debug['collision_cost'] = w['collision']*np.sum(np.clip(margin-kinematics.clearances(q), 0, None))/margin
        rotation = Rotation.from_matrix(T[:3, :3].T @ T_current[:3, :3]).magnitude()
        debug['init_pose_cost'] = w['init_pose']*(np.linalg.norm(T[:3, 3]-T_current[:3, 3]) + 1.5*rotation)
        debug['reset_reg_cost'] = w['reset_reg']*np.clip(np.linalg.norm(q[:5]-reset_joints), 0, 3)
        debug['grasp_cost'] = 0.
        if is_grasp_stage:
            # Gripper-frame x is the approach direction and z the finger closing direction.
            # (an env may set grasp_down: the preferred approach direction, e.g. the bowl arm's pre-tilted grasp)
            down = getattr(self.env, 'grasp_down', None)
            down = np.array([0, 0, -1.]) if down is None else np.asarray(down, float)
            debug['grasp_cost'] = w['grasp']*(1 - T[:3, 0] @ down + abs(T[:3, 2] @ grasp_axis))
            # optional: a claw approach direction to punish (e.g. straight down, Rohan Nov 28: grip the wheel from
            # the side): grasp_avoid_weight * max(0, approach . grasp_avoid)^2
            avoid = getattr(self.env, 'grasp_avoid', None)
            if avoid is not None:
                debug['grasp_cost'] += getattr(self.env, 'grasp_avoid_weight', 50.)*max(0., float(T[:3, 0] @ avoid))**2
            close = getattr(self.env, 'grasp_close', None)    # optional preferred closing axis (signed)
            if close is not None:
                debug['grasp_cost'] += w['grasp']*(1 - T[:3, 2] @ np.asarray(close, float))
        moved = transform_keypoints(T @ np.linalg.inv(T_current), keypoints, keypoint_movable_mask)
        debug['subgoal_violation'] = [float(f(T[:3, 3], moved)) for f in goal_constraints]
        debug['path_violation'] = [float(f(T[:3, 3], moved)) for f in path_constraints]
        soft = self.config['hinge_softness']  # ReKep: max(cost, 0); rounded so the gradient does not jump
        debug['subgoal_constraint_cost'] = w['subgoal']*np.sum(smooth_hinge(debug['subgoal_violation'], soft))
        debug['path_constraint_cost'] = w['path']*np.sum(smooth_hinge(debug['path_violation'], soft))
        cost = sum(v for k, v in debug.items() if k.endswith('_cost'))
        debug['total_cost'] = cost
        return (cost, debug) if return_debug_dict else cost

    def solve(self, current_joints, jaw, keypoints, keypoint_movable_mask, goal_constraints, path_constraints,
              is_grasp_stage, grasp_axis=None, from_scratch=False, initial_guess=None):
        """Returns the five arm joints at the sub-goal and a debug dict (with 'success')."""
        start = time.time()
        kinematics = self.env.kinematics
        bounds = kinematics.joint_limits_rad[:5]
        T_current = kinematics.T_base_gripper(np.r_[current_joints, jaw])
        args = (bounds, jaw, T_current, keypoints, keypoint_movable_mask, goal_constraints, path_constraints,
                is_grasp_stage, np.zeros(3) if grasp_axis is None else grasp_axis, self.env.reset_joints)
        x0 = np.clip(normalize_vars(current_joints if initial_guess is None else initial_guess, bounds), -1, 1)
        local = dict(method='SLSQP', bounds=[(-1, 1)]*5, options=self.config['minimizer_options'])
        if from_scratch:
            result = dual_annealing(self.objective, bounds=[(-1, 1)]*5, args=args, x0=x0, seed=0,
                                    maxfun=self.config['sampling_maxfun'], minimizer_kwargs={**local, 'args': args})
        else:
            result = minimize(self.objective, x0, args=args, **local)
        joints = unnormalize_vars(result.x, bounds)
        _, debug = self.objective(result.x, *args, return_debug_dict=True)
        T = kinematics.T_base_gripper(np.r_[joints, jaw])
        tolerance = self.config['constraint_tolerance']
        debug.update(type='subgoal_solver', from_scratch=from_scratch, solve_time=time.time()-start,
                     min_clearance=float(np.min(kinematics.clearances(np.r_[joints, jaw]))),
                     grasp_axis_error=float(abs(T[:3, 2] @ grasp_axis)) if is_grasp_stage else 0.)
        debug['success'] = bool(all(v <= tolerance for v in debug['subgoal_violation'] + debug['path_violation'])
                                and debug['min_clearance'] >= 0
                                and debug['grasp_axis_error'] <= self.config['grasp_axis_tolerance'])
        return joints, debug
