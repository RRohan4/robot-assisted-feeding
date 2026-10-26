#!/usr/bin/env python3
"""Run a simulated pickup in a live viewer or record an overview video."""
import argparse
from contextlib import nullcontext
from dataclasses import asdict
import json
import os
from pathlib import Path
import sys
import time
import _bootstrap  # noqa: F401

os.environ.setdefault('MUJOCO_GL', 'glfw' if '--viewer' in sys.argv else 'egl')
import cv2
import mujoco.viewer
import numpy as np
from feeding.pickup.adapters.mujoco_sim import MujocoSimulation, load_config, PROJECT_ROOT
from feeding.pickup.adapters.lerobot_model import LeRobotKinematics
from feeding.pickup.adapters.sim_keypoints import ProjectedKeypoints
from feeding.pickup.adapters.sim_verification import PickupVerification
from feeding.pickup.geometry import TableGeometry
from feeding.pickup.optimizer import GraspSettings
from feeding.pickup.controller import PickupController
from feeding.pickup.perception import ColorKeypoints
from feeding.pickup.adapters.sim_visualization import LiveViewer


def block_config(config):
    return {**config, 'breadstick_size': [.055, .025, .025], 'breadstick_yaw': -.25,
            'observed_surface_height': .025, 'finger_contact_height': .016,
            'object_rgba': [.08, .4, .95, 1.]}


class CameraFrames:
    """Demo-only annotated observations; the detector itself has no logging."""
    def __init__(self, source, directory):
        self.source, self.directory, self.count = source, directory, 0
        directory.mkdir(parents=True, exist_ok=True)

    def pixels(self, observation):
        self.count += 1
        image = cv2.cvtColor(observation.rgb, cv2.COLOR_RGB2BGR)
        cv2.imwrite(str(self.directory/f'camera_{self.count:02}.png'), image)
        pixels = self.source.pixels(observation)
        for point, color in zip(pixels, [(0, 0, 255), (0, 255, 0), (255, 200, 0)]):
            cv2.circle(image, tuple(np.round(point).astype(int)), 4, color, 2)
        cv2.imwrite(str(self.directory/f'keypoints_{self.count:02}.png'), image)
        return pixels


def run_pickup(config, record=None, viewer=False, perception='color', debug_dir=None):
    table = TableGeometry(np.array([0., 0., 1.]), -config['table_top_z'], config['observed_surface_height'],
                          np.array(config['workspace_min']), np.array(config['workspace_max']))
    settings = GraspSettings(contact_height=config['finger_contact_height'],
                             last_observation_height=.08 if perception == 'color' else .04)
    with MujocoSimulation(config) as sim:
        verify = PickupVerification(sim)
        source = ColorKeypoints() if perception == 'color' else ProjectedKeypoints(sim)
        if debug_dir is not None:
            source = CameraFrames(source, Path(debug_dir))
        video = None
        if record:
            video = cv2.VideoWriter(str(record), cv2.VideoWriter_fourcc(*'mp4v'), 20,
                                    (config['width'], config['height']))
        display = LiveViewer(sim) if viewer else nullcontext(None)
        try:
            with display as window:
                next_frame = sim.data.time
                next_wall = time.monotonic()
                def capture(s):
                    nonlocal next_frame, next_wall
                    if s.data.time < next_frame:
                        return
                    if video:
                        video.write(cv2.cvtColor(s.render('overview'), cv2.COLOR_RGB2BGR))
                    if window:
                        if not window.is_running():
                            raise KeyboardInterrupt
                        window.update(s)
                        # Do not race to catch up after rendering or optimization takes longer.
                        time.sleep(max(0, next_wall-time.monotonic()))
                        next_wall = time.monotonic()+.05
                    next_frame += .05
                if video or window:
                    sim.on_step = capture
                result = PickupController(sim, source, LeRobotKinematics(table),
                                          table, verify, settings).run()
                report = {**asdict(result), 'placement': {'xy': config['breadstick_center_xy'],
                          'yaw_rad': config['breadstick_yaw']}, 'hold_samples': verify.samples,
                          'perception': perception, 'camera': config.get('camera', 'wrist_cam')}
                if window:
                    print('Pickup succeeded.' if result.success else f'Pickup failed: {result.reason}', flush=True)
                    print('Close the simulation window to exit.', flush=True)
                    while window.is_running():
                        sim.wait(.05)
                return report
        finally:
            if video is not None:
                video.release()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path)
    parser.add_argument('--record', action='store_true')
    parser.add_argument('--viewer', action='store_true', help='Watch the pickup in a live window')
    parser.add_argument('--object', choices=['breadstick', 'block'], default='block')
    parser.add_argument('--perception', choices=['color', 'projected'], default='color')
    parser.add_argument('--camera', choices=['wrist', 'external'], default='wrist')
    parser.add_argument('--output', type=Path, default=PROJECT_ROOT/'outputs/pickup')
    args = parser.parse_args()
    config = load_config(args.config)
    if args.object == 'block':
        config = block_config(config)
    config['camera'] = 'external_cam' if args.camera == 'external' else 'wrist_cam'
    args.output.mkdir(parents=True, exist_ok=True)
    try:
        report = run_pickup(config, args.output/'pickup.mp4' if args.record else None, args.viewer,
                            args.perception, args.output/'camera')
    except KeyboardInterrupt:
        return
    (args.output/'report.json').write_text(json.dumps(report, indent=2)+'\n')
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
