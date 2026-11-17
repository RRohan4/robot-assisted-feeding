"""ReKep stage 1: keypoint proposal.

ReKep: SAM masks + DINOv2 features are clustered into candidate keypoints, which
are drawn as numbered marks for the VLM to choose from.

Ours: Molmo points at each named object (one point; it is reliable for centres,
not for ends), SAM 2 segments the object from that point (ReKep also uses SAM),
and the aligned depth turns the mask's pixels into 3D points in the robot frame
(depth pixel (u, v) is colour pixel (u, v)). Mask pixels without depth or not
standing on the locally fitted support surface are dropped, which also removes
SAM's occasional shadow or table. Without SAM (use_sam false, or it fails) the
object is the depth points standing on the surface, connected to Molmo's point.
The keypoints are read off the object's 3D shape. Per object, in order:
    0 top centre (the grasp keypoint)
    1, 2 the two ends of the long axis on the top, 1 being the end nearer the robot base
    3 the support-surface point under the centre used so we can check if we lifted off the ground
    4, 5 grip points on the top, end_grasp_inset in from ends 1 and 2 (to hold food by one end)
They are drawn as numbered marks on the image, as in ReKep.
"""
import json
import os
import subprocess
from dataclasses import dataclass

import cv2
import numpy as np


@dataclass
class Scene:
    """What the planner needs besides keypoints: the support surface and the object's size."""
    surface_normal: np.ndarray
    surface_offset: float   # surface: normal . x + offset = 0
    object_width: float
    object_height: float
    masks: list


class KeypointProposer:
    def __init__(self, config):
        self.config = config
        self.rng = np.random.default_rng(0)

    def get_keypoints(self, cam_obs, object_names, output_dir):
        """Returns keypoints (K, 3) in the robot base frame, the marked image, and the scene."""
        rgb, depth, K, T = cam_obs['rgb'], cam_obs['depth'], cam_obs['intrinsics'], cam_obs['T_base_camera']
        points = self._backproject(depth, K, T)
        keypoints, masks, scene = [], [], None
        for name in object_names:
            pixel = self._point(rgb, self.config['prompt'].format(name), output_dir)
            sam_masks = self._sam_masks(pixel, output_dir) if self.config['use_sam'] else None
            obj = self._segment(points, depth, pixel, sam_masks)
            if obj['axis_ratio'] < self.config['min_axis_ratio']:
                raise ValueError(f'{name}: long axis is ambiguous (ratio {obj["axis_ratio"]:.1f})')
            keypoints += obj['keypoints']
            masks.append(obj['mask'])
            scene = Scene(obj['normal'], obj['offset'], obj['width'], obj['height'], masks)
        keypoints = np.array(keypoints)
        return keypoints, self._project_keypoints_to_img(rgb, keypoints, masks, K, T), scene

    def _point(self, rgb, prompt, output_dir):
        """Molmo2-4B on the remote GPU; returns its first point in pixels."""
        path = output_dir/'query_img.png'
        cv2.imwrite(str(path), cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
        env = dict(os.environ, SSH_AUTH_SOCK=os.path.expanduser('~/.ssh/agent.sock'))
        host = self.config['molmo_host']
        print(f'Asking Molmo on {host.split("@")[-1]} (up to ~1 min if it has to load the model)...', flush=True)
        subprocess.run(['scp', '-q', str(path), f'{host}:molmo_exp/external.png'], check=True, env=env)
        out = subprocess.run(['ssh', host, f'{self.config["molmo_command"]} external.png "{prompt}"'],
                             check=True, env=env, capture_output=True, text=True).stdout
        result = json.loads(next(l for l in out.splitlines() if l.startswith('RESULT '))[7:])[prompt]
        (output_dir/'molmo.json').write_text(json.dumps({prompt: result}, indent=1)+'\n')
        if not result['points']:
            raise ValueError(f'Molmo found nothing for {prompt!r}: {result["raw"]}')
        return np.round(result['points'][0]).astype(int)

    def _sam_masks(self, pixel, output_dir):
        """SAM 2 candidate masks (best predicted IoU first) for Molmo's point, on the same remote GPU; the
        image is already there from _point. None if SAM fails, so the depth segmentation is used instead."""
        env = dict(os.environ, SSH_AUTH_SOCK=os.path.expanduser('~/.ssh/agent.sock'))
        host = self.config['molmo_host']
        print('Segmenting with SAM 2...', flush=True)
        try:
            out = subprocess.run(['ssh', host, f'{self.config["sam_command"]} external.png {pixel[0]} {pixel[1]} sam.npz'],
                                 check=True, env=env, capture_output=True, text=True).stdout
            subprocess.run(['scp', '-q', f'{host}:molmo_exp/sam.npz', str(output_dir/'sam.npz')], check=True, env=env)
        except subprocess.CalledProcessError as error:
            print(f'SAM failed, using depth segmentation: {error.stderr.strip()[-300:]}', flush=True)
            return None
        (output_dir/'sam.json').write_text(next(l for l in out.splitlines() if l.startswith('RESULT '))[7:]+'\n')
        return np.load(output_dir/'sam.npz')['masks']

    @staticmethod
    def _backproject(depth, K, T):
        H, W = depth.shape
        v, u = np.mgrid[0:H, 0:W]
        rays = np.linalg.solve(K, np.stack([u, v, np.ones_like(u)], -1).reshape(-1, 3).T).T
        return (rays*depth.reshape(-1, 1)) @ T[:3, :3].T + T[:3, 3]

    def _segment(self, P, depth, pixel, sam_masks=None):
        c = self.config
        H, W = depth.shape
        u0, v0 = pixel
        window = np.argwhere(depth[v0-3:v0+4, u0-3:u0+4] > 0)
        if not len(window):
            raise ValueError('No depth at the pointed pixel')
        seed = P[(v0-3+window[0][0])*W + u0-3+window[0][1]]
        near = (depth.reshape(-1) > 0) & (np.linalg.norm((P-seed)[:, :2], axis=1) < c['support_radius']) \
            & (np.abs(P[:, 2]-seed[2]) < .15)
        normal, offset = self._fit_support_plane(P[near])
        height = P @ normal + offset
        mask = None
        for candidate in [] if sam_masks is None else sam_masks:
            # Keep SAM's pixels that have depth and stand on the surface; take the best-scored candidate that is
            # mostly such pixels (not the table or a shadow) and still has enough of them.
            standing = candidate.reshape(-1) & near & (height > c['sam_min_height']) & (height < c['max_height'])
            with_depth = np.count_nonzero(candidate.reshape(-1) & (depth.reshape(-1) > 0))
            if np.count_nonzero(standing) >= 50 and np.count_nonzero(standing) > .5*with_depth:
                mask = standing.reshape(H, W)
                break
        if mask is None:
            if sam_masks is not None:
                print('No SAM mask stands on the surface, using depth segmentation', flush=True)
            mask = (near & (height > c['min_height']) & (height < c['max_height'])).reshape(H, W).astype(np.uint8)
            mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
            _, labels = cv2.connectedComponents(mask)
            votes = np.bincount(labels[v0-3:v0+4, u0-3:u0+4].ravel(), minlength=labels.max()+1)
            votes[0] = 0
            if votes.max() == 0:
                raise ValueError('Nothing stands above the support surface at the pointed pixel')
            mask = labels == np.argmax(votes)
        pts, h = P[mask.reshape(-1)], height[mask.reshape(-1)]
        top = pts[h > np.percentile(h, 40)]
        centre = top[:, :2].mean(0)
        _, s, Vt = np.linalg.svd(top[:, :2]-centre)
        axis, across = Vt[0], Vt[1]
        along = (top[:, :2]-centre) @ axis
        lo, hi = np.percentile(along, [2, 98])
        if np.linalg.norm(centre+hi*axis) < np.linalg.norm(centre+lo*axis):  # end 1 nearer the robot base
            axis, lo, hi = -axis, -hi, -lo
        inset = min(c['end_grasp_inset'], (hi-lo)/4)
        top_height = np.percentile(h, 90)
        on_surface = lambda xy: np.r_[xy, -(normal[:2] @ xy + offset)/normal[2]]
        lift = lambda xy: on_surface(xy) + normal*top_height
        return dict(mask=mask, normal=normal, offset=offset, height=float(top_height),
                    width=float(np.ptp(np.percentile((top[:, :2]-centre) @ across, [2, 98]))),
                    axis_ratio=float(s[0]/s[1]),
                    keypoints=[lift(centre), lift(centre+lo*axis), lift(centre+hi*axis), on_surface(centre),
                               lift(centre+(lo+inset)*axis), lift(centre+(hi-inset)*axis)])

    def _fit_support_plane(self, Q, iterations=400, inlier=.004):
        """RANSAC for the roughly horizontal plane with the most support points."""
        best = (0, None)
        for _ in range(iterations):
            a, b, c = Q[self.rng.choice(len(Q), 3, replace=False)]
            n = np.cross(b-a, c-a)
            if np.linalg.norm(n) < 1e-9:
                continue
            n = n/np.linalg.norm(n)*np.sign(n[2])
            if n[2] < .9:
                continue
            count = np.count_nonzero(np.abs((Q-a) @ n) < inlier)
            if count > best[0]:
                best = (count, (n, float(-n @ a)))
        return best[1]

    @staticmethod
    def _project_keypoints_to_img(rgb, keypoints, masks, K, T):
        image = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
        for m in masks:
            image[m] = (.6*image[m] + [0, 100, 0]).astype(np.uint8)
        T_inv = np.linalg.inv(T)
        for i, p in enumerate(keypoints):
            q = K @ (T_inv[:3, :3] @ p + T_inv[:3, 3])
            u, v = np.round(q[:2]/q[2]).astype(int)
            cv2.circle(image, (u, v), 9, (255, 255, 255), -1)
            cv2.circle(image, (u, v), 9, (0, 0, 255), 1)
            cv2.putText(image, str(i), (u-4, v+4), cv2.FONT_HERSHEY_SIMPLEX, .4, (0, 0, 255), 1)
        return image
