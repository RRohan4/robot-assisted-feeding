"""Hardware-side scoop perception on synthetic points (no camera, no robot)."""
import json
from pathlib import Path

import numpy as np

from feeding.scoop import real
from feeding.scoop.bowl import Bowl

ROOT = Path(__file__).resolve().parents[1]
RC = json.loads((ROOT/'config/scoop_real.json').read_text())
PROFILE = ROOT/'config/bowl_profile_2026-11-10.json'


def _scene_points(center, table_z, level, rng):
    """Rim ring, table ring and a flat bean surface over the far 60% of the bowl (camera at -y)."""
    bowl = Bowl.from_json(PROFILE, center, table_z)
    prof = json.loads(PROFILE.read_text())
    r_in, r_out = prof['rim_inner_diameter_m']/2, prof['rim_outer_diameter_m']/2
    phi = rng.uniform(0, 2*np.pi, 4000)
    rr = rng.uniform(r_in, r_out, 4000)
    rim = np.column_stack([center[0]+rr*np.cos(phi), center[1]+rr*np.sin(phi), np.full(4000, bowl.center[2])])
    rt = rng.uniform(r_out+.02, r_out+.06, 3000)
    table = np.column_stack([center[0]+rt*np.cos(phi[:3000]), center[1]+rt*np.sin(phi[:3000]), np.full(3000, table_z)])
    xy = rng.uniform(-r_in, r_in, (30000, 2))
    xy = xy[(np.hypot(*xy.T) < bowl.wall_radius(level)-.004) & (xy[:, 1] > -.2*r_in)]
    beans = np.column_stack([center[0]+xy[:, 0], center[1]+xy[:, 1], np.full(len(xy), level)])
    P = np.vstack([rim, table, beans])
    return P + rng.normal(0, .001, P.shape), bowl, r_in, r_out, prof['height_m']


def test_locate_bowl_and_depth_map():
    rng = np.random.default_rng(0)
    true_c, table_z = np.array([.412, -.015]), -.004
    level = table_z + .045
    P, bowl, r_in, r_out, height = _scene_points(true_c, table_z, level, rng)
    fit = real.locate_bowl(P, r_in, r_out, table_z+height, np.array([.40, 0.]), RC)
    assert fit['ok'], fit['why']
    assert np.hypot(*(fit['center_xy']-true_c)) < .002
    assert abs(real.table_height(P, fit['center_xy'], r_out, 0.) - table_z) < .001
    dmap, seen = real.bean_depth_map(P, bowl, camera_xy=(true_c[0], -.6))
    assert .4 < seen < .9
    mid = dmap.lookup(np.array([true_c, true_c+[0, -.05]]), 'surface')     # seen cell, unseen (levelled) cell
    assert np.all(np.abs(mid-level) < .002)


def test_locate_bowl_rejects_missing_bowl():
    rng = np.random.default_rng(1)
    P = np.column_stack([rng.uniform(.2, .6, 5000), rng.uniform(-.2, .2, 5000), rng.normal(0, .001, 5000)])
    assert not real.locate_bowl(P, .087, .09, .07, np.array([.40, 0.]), RC)['ok']


def test_route_goes_around_the_bowl_rim():
    clear = lambda q: .05 - .1*np.exp(-((q[1]-.5)/.1)**2) + (.1 if abs(q[2]) > .3 else 0.)   # a wall at q1 = .5
    limits = np.array([[-2., 2.]]*5)
    pts = real.route(clear, np.zeros(5), np.array([0, 1., 0, 0, 0]), limits, .02)
    assert len(pts) == 2 and np.allclose(pts[-1], [0, 1., 0, 0, 0])


def test_follow_climbs_when_load_stays_high():
    """Fake arm: load is high until the path has been raised two rungs; follow must climb exactly that far."""
    class Bus:
        def __init__(self, env):
            self.env = env

        def sync_read(self, reg, names, normalize=False, num_retry=1):
            high = self.env.sent[-1][1] < .019          # joint 1 encodes the rung height in this fake
            return {n: (400 if high else 50) for n in names}

    class Env:
        execute, config = True, dict(step_seconds=.002, stall_seconds=1.)

        def __init__(self):
            self.sent = []
            self.robot = type('R', (), {})()
            self.robot.reader = type('Rd', (), {})()
            self.robot.reader.robot = type('Rb', (), {})()
            self.robot.reader.robot.bus = Bus(self)
            self.robot.wait = lambda s: __import__('time').sleep(s)
            self.robot.command_joints = lambda q, max_delta_rad: self.sent.append(np.array(q))

        def _command_lagging(self, target):
            self.sent.append(np.array(target))
            return 1., 0.
    env = Env()
    base = np.zeros((200, 5))
    ladder = [base + [0, .01*i, 0, 0, 0] for i in range(5)]
    fb = dict(signal='load', threshold=250, steps=3, blend_s=.01, settle_s=.01, phases=['drag'])
    log = []
    climbed = real.follow(env, base, np.full(200, .005), 0., log, ['drag']*200, ladder, fb)
    assert climbed == 2
    assert abs(env.sent[-1][1] - .02) < 1e-9 and log[-1]['level'] == 2
