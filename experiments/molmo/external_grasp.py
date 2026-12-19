#!/usr/bin/env python3
"""Grasp point + yaw from the calibrated external RealSense: Molmo points, depth segments.

1. Capture colour + aligned depth (median of 10 frames).
2. Molmo2-4B on the GPU server points at the named object (one point, no endpoints).
3. Depth is back-projected into the robot base frame with external_camera.json.
4. A support plane is fitted locally (RANSAC); the object is the connected set of
   points standing on it at Molmo's pixel. PCA of its top gives the long axis.

Usage: .venv/bin/python experiments/molmo/external_grasp.py ["purple block"]
Needs SSH_AUTH_SOCK=~/.ssh/agent.sock with the GPU server key loaded.
"""
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
HOST = 'user@gpu-server'
DEPTH_SCALE_CORRECTION = 1/1.045  # D435 depth reads ~4.5% long against the colour calibration


def capture():
    import pyrealsense2 as rs
    pipeline, config = rs.pipeline(), rs.config()
    config.enable_stream(rs.stream.color, 640, 480, rs.format.bgr8, 30)
    config.enable_stream(rs.stream.depth, 640, 480, rs.format.z16, 30)
    profile = pipeline.start(config)
    align, scale = rs.align(rs.stream.color), profile.get_device().first_depth_sensor().get_depth_scale()
    try:
        for _ in range(30):
            frames = align.process(pipeline.wait_for_frames())
        depths = []
        for _ in range(10):
            frames = align.process(pipeline.wait_for_frames())
            depths.append(np.asanyarray(frames.get_depth_frame().get_data())*scale)
        image = np.asanyarray(frames.get_color_frame().get_data()).copy()
    finally:
        pipeline.stop()
    depth = np.stack(depths)
    depth[depth == 0] = np.nan
    with np.errstate(all='ignore'):
        return image, np.nan_to_num(np.nanmedian(depth, 0))*DEPTH_SCALE_CORRECTION


def molmo_point(image_path, prompt):
    env = dict(os.environ, SSH_AUTH_SOCK=os.path.expanduser('~/.ssh/agent.sock'))
    subprocess.run(['scp', '-q', str(image_path), f'{HOST}:molmo_exp/external.png'], check=True, env=env)
    out = subprocess.run(['ssh', HOST, f'cd ~/molmo_exp && .venv/bin/python point_one.py external.png "{prompt}"'],
                         check=True, env=env, capture_output=True, text=True).stdout
    result = json.loads(next(l for l in out.splitlines() if l.startswith('RESULT '))[7:])[prompt]
    if not result['points']:
        raise ValueError(f'Molmo found no point for {prompt!r}: {result["raw"]}')
    return np.array(result['points'][0]), result['seconds']


def grasp_from_depth(depth, pixel, T, K, radius=.12, min_height=.008, max_height=.08, seed=0):
    H, W = depth.shape
    v, u = np.mgrid[0:H, 0:W]
    rays = np.linalg.solve(K, np.stack([u, v, np.ones_like(u)], -1).reshape(-1, 3).T).T
    P = (rays*depth.reshape(-1, 1)) @ T[:3, :3].T + T[:3, 3]
    u0, v0 = np.round(pixel).astype(int)
    patch = depth[v0-3:v0+4, u0-3:u0+4]
    if not (patch > 0).any():
        raise ValueError('No depth at the pointed pixel')
    seed_point = P[(v0-3+np.argwhere(patch > 0)[0][0])*W + u0-3+np.argwhere(patch > 0)[0][1]]
    near = (depth.reshape(-1) > 0) & (np.linalg.norm((P-seed_point)[:, :2], axis=1) < radius) \
        & (np.abs(P[:, 2]-seed_point[2]) < .15)
    Q, rng, best = P[near], np.random.default_rng(seed), (0, None)
    for _ in range(400):  # roughly horizontal support plane with the most inliers
        a, b, c = Q[rng.choice(len(Q), 3, replace=False)]
        n = np.cross(b-a, c-a)
        if np.linalg.norm(n) < 1e-9:
            continue
        n = n/np.linalg.norm(n)*np.sign(n[2])
        if n[2] < .9:
            continue
        inliers = np.count_nonzero(np.abs((Q-a) @ n) < .004)
        if inliers > best[0]:
            best = (inliers, (n, -n @ a))
    n, offset = best[1]
    height = P @ n + offset
    mask = (near & (height > min_height) & (height < max_height)).reshape(H, W).astype(np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    _, labels = cv2.connectedComponents(mask)
    label = np.bincount(labels[v0-3:v0+4, u0-3:u0+4].ravel(), minlength=labels.max()+1)
    label[0] = 0
    if label.max() == 0:
        raise ValueError('Nothing stands above the support plane at the pointed pixel')
    component = labels == np.argmax(label)
    points, h = P[component.reshape(-1)], height[component.reshape(-1)]
    top = points[h > np.percentile(h, 40)]
    centre = top[:, :2].mean(0)
    _, s, Vt = np.linalg.svd(top[:, :2]-centre)
    axis = Vt[0]*np.sign(Vt[0][0] or 1.)
    along, across = (top[:, :2]-centre) @ axis, (top[:, :2]-centre) @ Vt[1]
    top_height = np.percentile(h, 90)
    surface_z = -(n[:2] @ centre + offset)/n[2]
    return dict(mask=component, grasp_point=np.r_[centre, surface_z+top_height], axis=np.r_[axis, 0.],
                yaw_deg=float(np.degrees(np.arctan2(axis[1], axis[0]))), height_m=float(top_height),
                length_m=float(np.ptp(np.percentile(along, [2, 98]))), width_m=float(np.ptp(np.percentile(across, [2, 98]))),
                axis_ratio=float(s[0]/s[1]), surface_normal=n, surface_offset=float(offset))


def main():
    target = sys.argv[1] if len(sys.argv) > 1 else 'purple block'
    cal = json.loads((ROOT/'config/calibration/external_camera.json').read_text())
    T, K = np.array(cal['T_base_camera']), np.array(cal['intrinsics'])
    out = ROOT/'outputs/external_grasp'/time.strftime('%Y%m%dT%H%M%SZ', time.gmtime())
    out.mkdir(parents=True)
    image, depth = capture()
    cv2.imwrite(str(out/'frame.png'), image)
    np.save(out/'depth.npy', depth)
    pixel, seconds = molmo_point(out/'frame.png', f'Point to the center of the {target}.')
    g = grasp_from_depth(depth, pixel, T, K)
    print(f'Molmo pixel {np.round(pixel)} ({seconds:.1f}s) | grasp point base (m) {np.round(g["grasp_point"], 3)} | '
          f'yaw {g["yaw_deg"]:.1f} deg | {1000*g["length_m"]:.0f} x {1000*g["width_m"]:.0f} x {1000*g["height_m"]:.0f} mm '
          f'| axis ratio {g["axis_ratio"]:.1f}', flush=True)
    vis = image.copy()
    vis[g['mask']] = (.5*vis[g['mask']] + [0, 127, 0]).astype(np.uint8)
    T_inv = np.linalg.inv(T)
    to_px = lambda p: tuple(np.round((K @ (T_inv[:3, :3] @ p + T_inv[:3, 3]))[:2] / (K @ (T_inv[:3, :3] @ p + T_inv[:3, 3]))[2]).astype(int))
    c, a = g['grasp_point'], g['axis']
    cv2.line(vis, to_px(c-.05*a), to_px(c+.05*a), (0, 0, 255), 2)
    cv2.circle(vis, to_px(c), 5, (255, 0, 0), -1)
    cv2.circle(vis, tuple(np.round(pixel).astype(int)), 8, (255, 0, 255), 2)
    cv2.imwrite(str(out/'grasp.png'), vis)
    (out/'grasp.json').write_text(json.dumps({'target': target, 'molmo_pixel': pixel.tolist(),
        **{k: (v.tolist() if isinstance(v, np.ndarray) else v) for k, v in g.items() if k != 'mask'}}, indent=1)+'\n')
    print('Saved', out, flush=True)


if __name__ == '__main__':
    main()
