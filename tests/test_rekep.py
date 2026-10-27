import numpy as np
from feeding.pickup.adapters.mujoco_model import MujocoKinematics
from feeding.pickup.geometry import TableGeometry
from feeding.rekep.constraint_generation import ConstraintGenerator
from feeding.rekep.path_solver import PathSolver
from feeding.rekep.subgoal_solver import SubgoalSolver
from feeding.rekep.utils import get_config, load_functions_from_txt


class StubEnv:
    """Only what the solvers read from the environment."""
    def __init__(self, table):
        self.kinematics = MujocoKinematics(table)
        self.table = table
        self.reset_joints = np.deg2rad([0, -6.023, -6.485, 0, 0])
        self.grasp_offsets = {}


def test_pickup_program_plans_grasp_and_lift(tmp_path):
    config = get_config()
    normal = np.array([0, 0, 1.])
    table = TableGeometry(normal, .013, .019, np.array([-.5, -.5, -.1]), np.array([.5, .5, .6]))
    env = StubEnv(table)
    axis = np.array([np.cos(-1.38), np.sin(-1.38), 0])  # sideways block
    centre = np.array([.28, -.004, .006])
    keypoints = np.array([centre, centre-.047*axis, centre+.047*axis, centre-[0, 0, .019]])

    out = ConstraintGenerator(config['constraint_generator']).generate(
        np.zeros((4, 4, 3), np.uint8), 'pick up the block', 'block', {'num_keypoints': 4}, tmp_path)
    grasp_cost = lambda i: 0. if i in env.grasp_offsets else 1.
    fns = {s: {k: load_functions_from_txt((out/f'stage{s}_{k}_constraints.txt').read_text(), grasp_cost)
               for k in ('subgoal', 'path')} for s in (1, 2)}
    assert [len(fns[1]['subgoal']), len(fns[1]['path']), len(fns[2]['subgoal']), len(fns[2]['path'])] == [1, 0, 2, 1]

    subgoal, path = SubgoalSolver(config['subgoal_solver'], env), PathSolver(config['path_solver'], env)
    none = np.zeros(4, bool)
    grasp, debug = subgoal.solve(env.reset_joints, .5, keypoints, none, fns[1]['subgoal'], [], True, axis,
                                 from_scratch=True)
    assert debug['success'] and debug['grasp_axis_error'] < .05
    T = env.kinematics.T_base_gripper(np.r_[grasp, .5])
    assert np.linalg.norm(T[:3, 3]-keypoints[0]) < .003
    _, debug = path.solve(env.reset_joints, grasp, .5, keypoints, none, [])
    assert debug['success']

    env.grasp_offsets[0] = T[:3, :3].T @ (keypoints[0]-T[:3, 3])  # block now moves with the gripper
    held = np.array([True, False, False, False])
    lift, debug = subgoal.solve(grasp, .1, keypoints, held, fns[2]['subgoal'], fns[2]['path'], False,
                                from_scratch=True)
    assert debug['success']
    lifted = env.kinematics.T_base_gripper(np.r_[lift, .1])
    held_centre = lifted[:3, :3] @ env.grasp_offsets[0] + lifted[:3, 3]
    assert held_centre[2] > keypoints[3][2] + config['constraint_generator']['lift_height'] - .003
