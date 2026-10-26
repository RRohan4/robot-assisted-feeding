#!/usr/bin/env python3
"""Seeded placement evaluation; no evaluation logic in the shared controller."""
import argparse
from collections import Counter
import json
from pathlib import Path
import _bootstrap  # noqa: F401
from pickup_demo import run_pickup, load_config, block_config, PROJECT_ROOT
from feeding.pickup.adapters.lerobot_model import LeRobotKinematics
from feeding.pickup.geometry import TableGeometry
from feeding.pickup.optimizer import GraspOptimizer, GraspSettings
import numpy as np


def placement_reachable(config):
    """Evaluation only: test known placement geometry, without supplying a plan."""
    table = TableGeometry(np.array([0., 0., 1.]), -config['table_top_z'], config['observed_surface_height'],
                          np.array(config['workspace_min']), np.array(config['workspace_max']))
    settings = GraspSettings(contact_height=config['finger_contact_height'])
    optimizer = GraspOptimizer(LeRobotKinematics(table), table, settings)
    contact = np.r_[config['breadstick_center_xy'], config['table_top_z']+settings.contact_height]
    yaw = config['breadstick_yaw']
    axis = np.array([np.cos(yaw), np.sin(yaw), 0.])
    try:
        q = optimizer.solve(np.array(config['observation_joints_rad']),
                            contact+table.normal*settings.pregrasp_height, axis,
                            settings.open_jaw, approach_tolerance=.6)
        optimizer.solve(q, contact, axis, settings.open_jaw)
        return True
    except ValueError:
        return False


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--seed', type=int, default=7)
    parser.add_argument('--count', type=int, default=20)
    parser.add_argument('--perception', choices=['color', 'projected'], default='color')
    parser.add_argument('--object', choices=['block', 'breadstick'], default='block')
    parser.add_argument('--camera', choices=['wrist', 'external'], default='wrist')
    parser.add_argument('--output', type=Path, default=PROJECT_ROOT/'outputs/pickup/evaluation.json')
    args = parser.parse_args()
    rng = np.random.default_rng(args.seed)
    trials = []
    for i in range(args.count):
        config = load_config()
        if args.object == 'block':
            config = block_config(config)
        config['camera'] = 'external_cam' if args.camera == 'external' else 'wrist_cam'
        config['breadstick_center_xy'] = [float(rng.uniform(.21, .25)), float(rng.uniform(-.025, .025))]
        config['breadstick_yaw'] = float(rng.uniform(-.65, .65))
        result = run_pickup(config, perception=args.perception)
        result['kinematically_reachable'] = placement_reachable(config)
        trials.append(result)
        print(f"{i+1}/{args.count}: {'PASS' if result['success'] else result['reason']}", flush=True)
    report = {'seed': args.seed, 'camera': args.camera, 'perception': args.perception,
              'object': args.object, 'count': len(trials), 'successes': sum(t['success'] for t in trials),
              'reachable': sum(t['kinematically_reachable'] for t in trials),
              'failures': dict(Counter(t['reason'] for t in trials if not t['success'])), 'trials': trials}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2)+'\n')
    print(f"{report['successes']}/{report['count']} successful physical pickups. Report: {args.output}")


if __name__ == '__main__':
    main()
