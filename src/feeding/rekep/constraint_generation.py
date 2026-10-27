"""ReKep stage 2: constraint generation.

ReKep: GPT-4o sees the marked image and the instruction and writes a Python
program: num_stages, per-stage sub-goal and path constraint functions
(cost <= 0 means satisfied), grasp_keypoints and release_keypoints.

Ours: the program for "pick up <object>" is written by hand in exactly that
format, from the keypoint layout in keypoint_proposal.py. Everything after the
program text (parsing into per-stage files, metadata) is ReKep's flow, so a VLM
can replace PICKUP_PROGRAM without touching the solvers.
"""
import json
import re
from pathlib import Path

import cv2
import numpy as np

PICKUP_PROGRAM = '''\
# The task "{instruction}" has 2 stages:
# 1. grasp the {object} (keypoint 0, its top centre)
# 2. lift the {object} straight up, then release it
num_stages = 2

### stage 1 sub-goal constraints
def stage1_subgoal_constraint1(end_effector, keypoints):
    """Align the end-effector with the {object}'s top centre (keypoint 0)."""
    return np.linalg.norm(end_effector - keypoints[0])

### stage 1 path constraints
# none for a grasping stage

### stage 2 sub-goal constraints
def stage2_subgoal_constraint1(end_effector, keypoints):
    """The {object}'s centre (keypoint 0) is {lift_height} m above its starting surface point (keypoint 3)."""
    return keypoints[3][2] + {lift_height} - keypoints[0][2]

def stage2_subgoal_constraint2(end_effector, keypoints):
    """... and stays above that surface point."""
    return np.linalg.norm(keypoints[0][:2] - keypoints[3][:2]) - {lift_xy_tolerance}

### stage 2 path constraints
def stage2_path_constraint1(end_effector, keypoints):
    """Keep the {object} grasped."""
    return get_grasping_cost_by_keypoint_idx(0)

grasp_keypoints = [0, -1]
release_keypoints = [-1, 0]
'''


class ConstraintGenerator:
    def __init__(self, config):
        self.config = config

    def generate(self, img, instruction, object_name, metadata, out):
        """Writes the program and its per-stage constraint files into `out`; returns `out`."""
        out = Path(out)
        out.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(out/'query_img.png'), img)
        program = PICKUP_PROGRAM.format(instruction=instruction, object=object_name, **self.config)
        (out/'output_raw.txt').write_text(program)
        metadata = {**metadata, **self._parse_and_save_constraints(program, out)}
        (out/'metadata.json').write_text(json.dumps(metadata, indent=1, default=lambda a: np.asarray(a).tolist())+'\n')
        return out

    @staticmethod
    def _parse_and_save_constraints(program, out):
        """Split the program into stage{i}_{subgoal,path}_constraints.txt, as ReKep does with the VLM output."""
        namespace = {'np': np, 'get_grasping_cost_by_keypoint_idx': lambda i: 0.}
        exec(program, namespace)
        blocks = {}
        for block in re.split(r'(?m)^(?=def |#|\w+ = )', program):
            match = re.match(r'def stage(\d+)_(subgoal|path)_constraint\d+', block)
            if match:
                blocks.setdefault((int(match[1]), match[2]), []).append(block.rstrip()+'\n')
        for stage in range(1, namespace['num_stages']+1):
            for kind in ('subgoal', 'path'):
                (out/f'stage{stage}_{kind}_constraints.txt').write_text('\n'.join(blocks.get((stage, kind), [])))
        return {k: namespace[k] for k in ('num_stages', 'grasp_keypoints', 'release_keypoints')}
