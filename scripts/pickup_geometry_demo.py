#!/usr/bin/env python3
"""Milestone 1: render the scene and show shared pixel-to-base reconstruction."""
import argparse
import json
import os
from pathlib import Path

import _bootstrap  # noqa: F401


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path)
    parser.add_argument('--output', type=Path)
    parser.add_argument('--viewer', action='store_true', help='Open interactive MuJoCo viewer (requires display)')
    args = parser.parse_args()
    # Must be chosen before importing MuJoCo / OpenGL.
    if not args.viewer:
        os.environ.setdefault('MUJOCO_GL', 'egl')
    import cv2
    import numpy as np
    from feeding.pickup.adapters.mujoco_sim import MujocoSimulation, load_config, scene_xml, PROJECT_ROOT
    from feeding.pickup.adapters.sim_keypoints import ProjectedKeypoints
    from feeding.pickup.adapters.sim_visualization import draw_reconstruction
    from feeding.pickup.geometry import TableGeometry
    from feeding.pickup.sensing import observe_target

    config = load_config(args.config)
    output = args.output or PROJECT_ROOT / 'outputs/pickup_geometry'
    output.mkdir(parents=True, exist_ok=True)
    (output/'scene.xml').write_text(scene_xml(config))
    table = TableGeometry(np.array([0., 0., 1.]), -config['table_top_z'],
                          config['observed_surface_height'],
                          np.array(config['workspace_min']), np.array(config['workspace_max']))
    with MujocoSimulation(config) as sim:
        source = ProjectedKeypoints(sim)
        observation, pixels, estimate = observe_target(sim, source, sim.kinematics, table)
        # Evaluation only: truth is never an input to observe_target or reconstruct.
        truth = source.truth_points()
        errors = np.linalg.norm(estimate.points_base-truth, axis=1)
        annotated = observation.rgb.copy()
        colors = [(255, 50, 50), (50, 255, 50), (50, 130, 255)]
        for label, point, color in zip(['endpoint A', 'endpoint B', 'grasp'], pixels, colors):
            uv = tuple(np.round(point).astype(int))
            cv2.circle(annotated, uv, 5, color, 2)
            cv2.putText(annotated, label, (uv[0]+8, uv[1]-8), cv2.FONT_HERSHEY_SIMPLEX, .4, color, 1)
        def save(name, rgb):
            cv2.imwrite(str(output/name), cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
        save('wrist_rgb.png', observation.rgb)
        save('wrist_keypoints.png', annotated)
        sim.render('overview')
        draw_reconstruction(sim._renderer.scene, estimate)
        save('overview_rays.png', sim._renderer.render())

        report = {
            'point_error_mm': (errors*1000).tolist(),
            'max_error_mm': float(errors.max()*1000),
            'pixels': pixels.tolist(),
            'reconstructed_points_base_m': estimate.points_base.tolist(),
        }
        (output/'report.json').write_text(json.dumps(report, indent=2)+'\n')
        print(f"Max reconstruction error: {report['max_error_mm']:.4f} mm")
        print(f'Artifacts: {output}')
        if args.viewer:
            import mujoco.viewer
            import time
            with mujoco.viewer.launch_passive(sim.model, sim.data) as viewer:
                viewer.cam.lookat[:] = [.18, 0, .12]
                viewer.cam.distance = .85
                viewer.cam.azimuth = 135
                viewer.cam.elevation = -30
                while viewer.is_running():
                    # Static settled snapshot: this milestone issues no task motions.
                    with viewer.lock():
                        viewer.user_scn.ngeom = 0
                        draw_reconstruction(viewer.user_scn, estimate)
                    viewer.sync()
                    time.sleep(.03)


if __name__ == '__main__':
    main()
