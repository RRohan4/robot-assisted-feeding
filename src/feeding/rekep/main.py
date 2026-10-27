"""ReKep pipeline on the SO-101, organised like ReKep's main.py.

perform_task(instruction)
    env.reset()                        home the arm (unfold from rest)
    env.get_cam_obs()                  RGB-D from the calibrated external camera
    1 keypoint_proposer.get_keypoints  Molmo point + depth segmentation  (ReKep: SAM + DINOv2)
    2 constraint_generator.generate    ReKep-format program              (ReKep: GPT-4o)
    _execute(program)
        for each stage:
            _update_stage              grasp/release flags, open gripper for grasps, movable keypoints
            3 _get_next_subgoal        subgoal_solver.solve (+ back-off above the object for grasps)
            4 _get_next_path           path_solver.solve
            env.execute_path
            _execute_grasp_action      descend and close (grasp stages)
            _execute_release_action    open (release stages)
    env.fold_to_rest()                 ours: return to rest


Run: python scripts/rekep_pickup.py --object "purple block" [--execute]
"""
import argparse
import json
import time

import numpy as np

from ..paths import PROJECT_ROOT
from .constraint_generation import ConstraintGenerator
from .environment import ReKepSO101Env
from .keypoint_proposal import KeypointProposer
from .path_solver import PathSolver
from .subgoal_solver import SubgoalSolver
from .utils import get_config, load_functions_from_txt


class Main:
    def __init__(self, execute=False, config_path=None):
        self.config = get_config(config_path)
        np.random.seed(self.config['main']['seed'])
        self.keypoint_proposer = KeypointProposer(self.config['keypoint_proposer'])
        self.constraint_generator = ConstraintGenerator(self.config['constraint_generator'])
        self.env = ReKepSO101Env(self.config['env'], execute)
        self.subgoal_solver = SubgoalSolver(self.config['subgoal_solver'], self.env)
        self.path_solver = PathSolver(self.config['path_solver'], self.env)
        self.debug_log = []

    def perform_task(self, instruction, object_name, rekep_program_dir=None):
        run_dir = PROJECT_ROOT/self.config['main']['output_root']/time.strftime('%Y%m%dT%H%M%SZ', time.gmtime())
        run_dir.mkdir(parents=True)
        try:
            self.env.reset()
            cam_obs = self.env.get_cam_obs()
            keypoints, projected_img, scene = self.keypoint_proposer.get_keypoints(cam_obs, [object_name], run_dir)
            self.env.set_planning_scene(scene)
            print(f'Keypoints (m): {np.round(keypoints, 3).tolist()} | object {1000*scene.object_width:.0f} mm wide, '
                  f'{1000*scene.object_height:.0f} mm tall | marked image: {run_dir/"query_img.png"}', flush=True)
            if rekep_program_dir is None:
                metadata = {'instruction': instruction, 'init_keypoint_positions': keypoints,
                            'num_keypoints': len(keypoints), 'object_axis_keypoints': [1, 2]}
                rekep_program_dir = self.constraint_generator.generate(projected_img, instruction, object_name,
                                                                       metadata, run_dir)
            self._execute(rekep_program_dir, keypoints)
        except BaseException:
            self.env.stop()
            raise
        finally:
            (run_dir/'debug_log.json').write_text(json.dumps(self.debug_log, indent=1, default=float)+'\n')
            self.env.close()

    def reset_to_rest(self, lift=.06):
        """Recovery from anywhere, even with the gripper on the table: lift straight up first (opening the
        jaw there could drive it into the table), rise to halfway, open, then fold to rest."""
        try:
            self.env.reset(unfold=False)
            q, jaw = self.env.get_arm_joint_positions(), self.env.get_command_jaw()
            if self.env.get_ee_pose()[2, 3] < self.env.table_z + .08:  # near the table: lift clear first
                above = self.env.get_ee_pose()[:3, 3] + np.array([0, 0, lift])
                raised, debug = self.subgoal_solver.solve(q, jaw, np.zeros((1, 3)), np.zeros(1, bool),
                                                          [lambda ee, kp: np.linalg.norm(ee-above)], [], False)
                self._record('reset lift', debug)
                self.env.execute_path(raised[None], self.config['env']['contact_speed'], jaw)
            self.env.fold_to_rest(open_at_halfway=True, speed=self.config['env']['fold_speed'])
        except BaseException:
            self.env.stop()
            raise
        finally:
            self.env.close()

    def _execute(self, rekep_program_dir, keypoints):
        self.program_info = json.loads((rekep_program_dir/'metadata.json').read_text())
        grasp_cost = lambda i: 0. if i in self.env.grasp_offsets else 1.
        self.constraint_fns = {stage: {kind: load_functions_from_txt(
            (rekep_program_dir/f'stage{stage}_{kind}_constraints.txt').read_text(), grasp_cost)
            for kind in ('subgoal', 'path')} for stage in range(1, self.program_info['num_stages']+1)}
        self.env.register_keypoints(keypoints)
        for stage in range(1, self.program_info['num_stages']+1):
            self._update_stage(stage)
            next_subgoal = self._get_next_subgoal(from_scratch=True)
            next_path = self._get_next_path(next_subgoal)
            speed = self.config['env']['contact_speed' if self.env.grasp_offsets else 'travel_speed']
            self.env.execute_path(next_path, speed, self.env.get_command_jaw())
            if self.is_grasp_stage:
                self._execute_grasp_action()
            if self.is_release_stage:
                self._execute_release_action()
        print('All stages done' + ('' if self.env.execute else ' (dry run: planned only, nothing moved)'), flush=True)
        self.env.fold_to_rest()

    def _get_next_subgoal(self, from_scratch):
        fns = self.constraint_fns[self.stage]
        keypoints = self.env.get_keypoint_positions()
        jaw = self.env.get_command_jaw()
        subgoal, debug = self.subgoal_solver.solve(
            self.env.get_arm_joint_positions(), jaw, keypoints, self.keypoint_movable_mask,
            fns['subgoal'], fns['path'], self.is_grasp_stage, self._object_axis(keypoints), from_scratch)
        self._record(f'stage {self.stage} subgoal', debug)
        if self.is_grasp_stage:
            # ReKep backs a grasp subgoal off by grasp_depth/2 along the approach and moves forward in the
            # grasp action; we back off vertically by grasp_depth, which the descent then covers.
            above = self.env.kinematics.T_base_gripper(np.r_[subgoal, jaw])[:3, 3] \
                + self.env.table.normal*self.config['main']['grasp_depth']
            subgoal, debug = self.subgoal_solver.solve(
                subgoal, jaw, keypoints, self.keypoint_movable_mask, [lambda ee, kp: np.linalg.norm(ee-above)], [],
                True, self._object_axis(keypoints))
            self._record(f'stage {self.stage} subgoal back-off', debug)
        return subgoal

    def _get_next_path(self, next_subgoal):
        path, debug = self.path_solver.solve(
            self.env.get_arm_joint_positions(), next_subgoal, self.env.get_command_jaw(),
            self.env.get_keypoint_positions(), self.keypoint_movable_mask, self.constraint_fns[self.stage]['path'])
        self._record(f'stage {self.stage} path', debug)
        return path

    def _update_stage(self, stage):
        self.stage = stage
        self.is_grasp_stage = self.program_info['grasp_keypoints'][stage-1] != -1
        self.is_release_stage = self.program_info['release_keypoints'][stage-1] != -1
        if self.is_grasp_stage:
            self.env.open_gripper()
        self._update_keypoint_movable_mask()

    def _update_keypoint_movable_mask(self):
        """Keypoints on the grasped object move with the gripper."""
        self.keypoint_movable_mask = np.array([i in self.env.grasp_offsets
                                               for i in range(self.program_info['num_keypoints'])])

    def _execute_grasp_action(self):
        """Descend from the backed-off subgoal to the grasp height (a fraction of the object height), then close."""
        c = self.config['main']
        index = self.program_info['grasp_keypoints'][self.stage-1]
        keypoints = self.env.get_keypoint_positions()
        normal = self.env.table.normal
        # Close at a fraction of the object's height above the support surface (measured, not assumed).
        height = normal @ keypoints[index] + self.env.table.offset
        target = keypoints[index] - normal*(height - max(c['grasp_height_fraction']*height, c['grasp_min_height']))
        q, jaw, path = self.env.get_arm_joint_positions(), self.env.get_command_jaw(), []
        for height in np.arange(c['grasp_depth'], -1e-9, -c['grasp_descent_step'])[1:-1]:
            point = target + normal*height
            q, debug = self.subgoal_solver.solve(q, jaw, keypoints, self.keypoint_movable_mask,
                                                 [lambda ee, kp, p=point: np.linalg.norm(ee-p)], [],
                                                 True, self._object_axis(keypoints))
            self._record(f'stage {self.stage} grasp descent {1000*height:.0f} mm', debug)
            path.append(q)
        q, debug = self.subgoal_solver.solve(q, jaw, keypoints, self.keypoint_movable_mask,
                                             [lambda ee, kp: np.linalg.norm(ee-target)], [], True,
                                             self._object_axis(keypoints))
        self._record(f'stage {self.stage} grasp contact', debug)
        path.append(q)
        self.env.execute_path(np.array(path), self.config['env']['contact_speed'], jaw)
        self.env.close_gripper(index)
        if not self.env.is_grasping():
            raise ValueError('Grasp check failed: no resistance near the object width')
        self._update_keypoint_movable_mask()

    def _execute_release_action(self):
        self.env.open_gripper()
        self._update_keypoint_movable_mask()

    def _object_axis(self, keypoints):
        a, b = self.program_info['object_axis_keypoints']
        axis = keypoints[b]-keypoints[a]
        axis[2] = 0
        return axis/np.linalg.norm(axis)

    def _record(self, name, debug):
        self.debug_log.append({'step': name, **{k: v for k, v in debug.items() if k != 'sol'}})
        costs = {k[:-5]: round(float(v), 3) for k, v in debug.items() if k.endswith('_cost')}
        print(f'{name:28s} {"ok " if debug["success"] else "FAIL"} {debug["solve_time"]:5.2f}s  {costs}', flush=True)
        if not debug['success']:
            raise ValueError(f'{name} failed: {debug}')


def main():
    parser = argparse.ArgumentParser(description='ReKep-style pickup on the SO-101 with the external camera.')
    parser.add_argument('--object', default='purple block')
    parser.add_argument('--instruction', help='Default: "pick up the <object>"')
    parser.add_argument('--execute', action='store_true', help='Move the arm (default: plan every stage only)')
    parser.add_argument('--reset', action='store_true', help='Only open the gripper and fold the arm to rest')
    parser.add_argument('--program', help='Reuse a saved ReKep program directory instead of generating one')
    args = parser.parse_args()
    if args.reset:
        Main(execute=True).reset_to_rest()
        return
    Main(execute=args.execute).perform_task(args.instruction or f'pick up the {args.object}', args.object,
                                            None if args.program is None else PROJECT_ROOT/args.program)


if __name__ == '__main__':
    main()
