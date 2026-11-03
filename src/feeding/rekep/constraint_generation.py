"""ReKep stage 2: constraint generation.

ReKep: GPT-4o sees the marked image and the instruction and writes a Python
program: num_stages, per-stage sub-goal and path constraint functions
(cost <= 0 means satisfied), grasp_keypoints and release_keypoints.

Ours: the programs for "pick up <object>" and "feed the <object>" are written
by hand in exactly that format, from the keypoint layout in keypoint_proposal.py
(the feed program adds the tracked face keypoints, see face_tracking.py). Everything after the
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

FEED_PROGRAM = '''\
# The task "{instruction}" has 4 stages:
# 1. grasp the {object} near one end (keypoint 4), so the other end (keypoint 2) sticks out to be bitten
# 2. lift it clear of the table
# 3. line up: bring its free end (keypoint 2) to the line-up point (keypoint 8), well out in
#    front of the mouth, level and pointing into the mouth (keypoint 6); all the repositioning happens there
# 4. approach: move the free end straight in, along line-up point -> mouth, to the feed point (keypoint 7)
# The face moves, so stages 3 and 4 are re-solved as the face is tracked.
num_stages = 4

### stage 1 sub-goal constraints
def stage1_subgoal_constraint1(end_effector, keypoints):
    \"\"\"Align the end-effector with the grip point near the {object}'s end (keypoint 4).\"\"\"
    return np.linalg.norm(end_effector - keypoints[4])

### stage 1 path constraints
# none for a grasping stage

### stage 2 sub-goal constraints
def stage2_subgoal_constraint1(end_effector, keypoints):
    \"\"\"The {object}'s centre (keypoint 0) is {lift_height} m above its starting surface point (keypoint 3).\"\"\"
    return keypoints[3][2] + {lift_height} - keypoints[0][2]

### stage 2 path constraints
def stage2_path_constraint1(end_effector, keypoints):
    \"\"\"Keep the {object} grasped.\"\"\"
    return get_grasping_cost_by_keypoint_idx(4)

### stage 3 sub-goal constraints
def stage3_subgoal_constraint1(end_effector, keypoints):
    \"\"\"The {object}'s free end (keypoint 2) is at the line-up point (keypoint 8).\"\"\"
    return np.linalg.norm(keypoints[2] - keypoints[8]) - {lineup_tolerance}

def stage3_subgoal_constraint2(end_effector, keypoints):
    \"\"\"The {object} points from its grip (keypoint 4) into the mouth, along feed point -> mouth (7 -> 6).\"\"\"
    stick = keypoints[2] - keypoints[4]
    into_mouth = keypoints[6] - keypoints[7]
    return np.cos(np.deg2rad({feed_max_angle_deg})) - stick @ into_mouth/np.linalg.norm(stick)/np.linalg.norm(into_mouth)

def stage3_subgoal_constraint3(end_effector, keypoints):
    \"\"\"The {object} is level (grip 4 to free end 2 within {feed_level_deg} deg of horizontal).\"\"\"
    stick = keypoints[2] - keypoints[4]
    return abs(stick[2])/np.linalg.norm(stick) - np.sin(np.deg2rad({feed_level_deg}))

def stage3_subgoal_constraint4(end_effector, keypoints):
    \"\"\"The {object} stays at least {feed_clearance} m from the face (smooth distance from points along the
    {object} to the fitted face, see food_clearance); weighted 10x, since getting too close matters
    most.\"\"\"
    return 10*({feed_clearance} - food_clearance(keypoints))

### stage 3 path constraints
def stage3_path_constraint1(end_effector, keypoints):
    \"\"\"Keep the {object} grasped.\"\"\"
    return get_grasping_cost_by_keypoint_idx(4)

def stage3_path_constraint2(end_effector, keypoints):
    \"\"\"All along the way, the {object} stays at least {feed_clearance} m from the head; weighted 10x.\"\"\"
    return 10*({feed_clearance} - food_clearance(keypoints))

### stage 4 sub-goal constraints
def stage4_subgoal_constraint1(end_effector, keypoints):
    \"\"\"The {object}'s free end (keypoint 2) is at the feed point (keypoint 7).\"\"\"
    return np.linalg.norm(keypoints[2] - keypoints[7]) - {feed_tolerance}

def stage4_subgoal_constraint2(end_effector, keypoints):
    \"\"\"The {object} points from its grip (keypoint 4) into the mouth, along feed point -> mouth (7 -> 6).\"\"\"
    stick = keypoints[2] - keypoints[4]
    into_mouth = keypoints[6] - keypoints[7]
    return np.cos(np.deg2rad({feed_max_angle_deg})) - stick @ into_mouth/np.linalg.norm(stick)/np.linalg.norm(into_mouth)

def stage4_subgoal_constraint3(end_effector, keypoints):
    \"\"\"The {object} is level (grip 4 to free end 2 within {feed_level_deg} deg of horizontal).\"\"\"
    stick = keypoints[2] - keypoints[4]
    return abs(stick[2])/np.linalg.norm(stick) - np.sin(np.deg2rad({feed_level_deg}))

def stage4_subgoal_constraint4(end_effector, keypoints):
    \"\"\"The {object} stays at least {feed_clearance} m from the face (smooth distance from points along the
    {object} to the fitted face, see food_clearance); weighted 10x, since getting too close matters
    most.\"\"\"
    return 10*({feed_clearance} - food_clearance(keypoints))

### stage 4 path constraints
def stage4_path_constraint1(end_effector, keypoints):
    \"\"\"Keep the {object} grasped.\"\"\"
    return get_grasping_cost_by_keypoint_idx(4)

def stage4_path_constraint3(end_effector, keypoints):
    \"\"\"All along the way, the {object} stays at least {feed_clearance} m from the head; weighted 10x.\"\"\"
    return 10*({feed_clearance} - food_clearance(keypoints))

def stage4_path_constraint2(end_effector, keypoints):
    \"\"\"Straight in: the free end (keypoint 2) stays within {corridor_radius} m of the line from the line-up
    point (keypoint 8) to the mouth (keypoint 6), so it never comes in low and rises.\"\"\"
    axis = (keypoints[6] - keypoints[8])/np.linalg.norm(keypoints[6] - keypoints[8])
    d = keypoints[2] - keypoints[8]
    return np.linalg.norm(d - (d @ axis)*axis) - {corridor_radius}

grasp_keypoints = [4, -1, -1, -1]
release_keypoints = [-1, -1, -1, -1]
# Ours, not ReKep's: stages whose keypoints move on their own (the face) and are re-solved while tracking.
tracked_stages = [3, 4]
'''

END_PICKUP_PROGRAM = '''\
# The task "{instruction}" has 2 stages (the feed program's grasp and lift, without the face):
# 1. grasp the {object} near one end (keypoint 4)
# 2. lift it straight up, then release it
num_stages = 2

### stage 1 sub-goal constraints
def stage1_subgoal_constraint1(end_effector, keypoints):
    """Align the end-effector with the grip point near the {object}'s end (keypoint 4)."""
    return np.linalg.norm(end_effector - keypoints[4])

### stage 1 path constraints
# none for a grasping stage

### stage 2 sub-goal constraints
def stage2_subgoal_constraint1(end_effector, keypoints):
    """The {object}'s centre (keypoint 0) is {lift_height} m above its starting surface point (keypoint 3)."""
    return keypoints[3][2] + {lift_height} - keypoints[0][2]

### stage 2 path constraints
def stage2_path_constraint1(end_effector, keypoints):
    """Keep the {object} grasped."""
    return get_grasping_cost_by_keypoint_idx(4)

grasp_keypoints = [4, -1]
release_keypoints = [-1, 4]
'''

PROGRAMS = {'pickup': PICKUP_PROGRAM, 'feed': FEED_PROGRAM, 'end_pickup': END_PICKUP_PROGRAM}


class ConstraintGenerator:
    def __init__(self, config):
        self.config = config

    def generate(self, img, instruction, object_name, metadata, out, task='pickup'):
        """Writes the program and its per-stage constraint files into `out`; returns `out`."""
        out = Path(out)
        out.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(out/'query_img.png'), img)
        program = PROGRAMS[task].format(instruction=instruction, object=object_name, **self.config)
        (out/'output_raw.txt').write_text(program)
        metadata = {**metadata, 'object': object_name, 'task': task, **self._parse_and_save_constraints(program, out)}
        (out/'metadata.json').write_text(json.dumps(metadata, indent=1, default=lambda a: np.asarray(a).tolist())+'\n')
        return out

    def regenerate(self, out):
        """Rewrite a run's program and constraint files from the current template (resuming a run after the
        program or its config changed); the run's keypoints and grasp are kept."""
        out = Path(out)
        metadata = json.loads((out/'metadata.json').read_text())
        task = metadata.get('task') or ('feed' if metadata.get('tracked_stages') else 'pickup')
        name = metadata.get('object') or re.search(r'grasp the (.+?) (?:near|by)', (out/'output_raw.txt').read_text())[1]
        program = PROGRAMS[task].format(instruction=metadata['instruction'], object=name, **self.config)
        (out/'output_raw.txt').write_text(program)
        metadata.update(self._parse_and_save_constraints(program, out))
        (out/'metadata.json').write_text(json.dumps(metadata, indent=1)+'\n')

    @staticmethod
    def _parse_and_save_constraints(program, out):
        """Split the program into stage{i}_{subgoal,path}_constraints.txt, as ReKep does with the VLM output."""
        namespace = {'np': np, 'get_grasping_cost_by_keypoint_idx': lambda i: 0., 'food_clearance': lambda kp, *_: 0.}
        exec(program, namespace)
        blocks = {}
        for block in re.split(r'(?m)^(?=def |#|\w+ = )', program):
            match = re.match(r'def stage(\d+)_(subgoal|path)_constraint\d+', block)
            if match:
                blocks.setdefault((int(match[1]), match[2]), []).append(block.rstrip()+'\n')
        for stage in range(1, namespace['num_stages']+1):
            for kind in ('subgoal', 'path'):
                (out/f'stage{stage}_{kind}_constraints.txt').write_text('\n'.join(blocks.get((stage, kind), [])))
        return {'tracked_stages': namespace.get('tracked_stages', []),
                **{k: namespace[k] for k in ('num_stages', 'grasp_keypoints', 'release_keypoints')}}
