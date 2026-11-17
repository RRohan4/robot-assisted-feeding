"""Scoop simulation checks: geometry only, no bean settling (fast). Synthetic inputs are labelled as such."""
import mujoco
import numpy as np
import pytest

from feeding.scoop.controller import Planner, ScoopParams, _initial_guess, spoon_axes
from feeding.scoop.perception import DepthMap, Entry, select_entry
from feeding.scoop.scene import ScoopScene, load_config, make_bowl
from feeding.scoop.solver import SpoonIK


@pytest.fixture(scope='module')
def scene(tmp_path_factory):
    cfg = load_config()
    cfg['beans']['settle_seconds'] = .01
    return ScoopScene(cfg, seed=0, n_beans=1, cache_dir=tmp_path_factory.mktemp('beans'))


def test_bowl_collision_matches_scanned_profile(scene):
    """Vertical rays onto the box-built bowl land within 1.5 mm of the scanned inner profile (below the steep rim;
    the flat bottom disc ignores the scan's ~1 mm central dome)."""
    m, d, b = scene.model, scene.data, scene.bowl
    gid = np.zeros(1, np.int32)
    errs = []
    for rho in np.linspace(0, .075, 25):
        for phi in np.linspace(0, 2*np.pi, 6, endpoint=False):
            p = b.center + [rho*np.cos(phi), rho*np.sin(phi), .05]
            dist = mujoco.mj_ray(m, d, p, np.array([0, 0, -1.]), None, 1, -1, gid)
            assert dist > 0 and m.geom_bodyid[gid[0]] == scene.bowl_body
            errs.append(p[2] - dist - b.z_inner(rho))
    assert np.max(np.abs(errs)) < .0015


def test_spoon_frame_matches_ik_forward_kinematics(scene):
    """The simulated spoon body and the planner's kinematics agree on the tip (no touch test in sim)."""
    ik = SpoonIK(scene.spoon)
    q = np.array([.1, -.3, .4, .9, .05])
    scene.set_arm(q)
    p0, R = scene.spoon_pose()
    tip_ik, R_ik = ik.fk(q)
    assert np.allclose(p0 + R @ scene.spoon.tip, tip_ik, atol=1e-6)
    assert np.allclose(R, R_ik, atol=1e-6)


def test_ik_reaches_an_insert_pose(scene):
    ik = SpoonIK(scene.spoon)
    u = np.array([1., 0.])
    a, n, _ = spoon_axes(u, np.deg2rad(-35))
    tip = scene.bowl.center + [0, 0, -.05]
    q = _initial_guess(ik, tip, a, n, u)
    q, pos_err, ang_err = ik.solve(tip, a, n, q)
    assert pos_err < .002 and ang_err < 3


def _synthetic_map(bowl, depth_fn):
    """Synthetic bean depth map (not rendered): depth_fn(x, y) relative to the bowl centre."""
    step = .004
    n = int(np.ceil(2*bowl.rim_radius/step)) + 1
    origin = bowl.center[:2] - bowl.rim_radius
    gx, gy = np.meshgrid(origin[0]+step*np.arange(n), origin[1]+step*np.arange(n), indexing='ij')
    rho = np.hypot(gx-bowl.center[0], gy-bowl.center[1])
    inside = rho < bowl.rim_radius
    depth = np.where(inside, depth_fn(gx-bowl.center[0], gy-bowl.center[1]), np.nan)
    z_in = bowl.z_inner(np.minimum(rho, bowl.rim_radius))
    return DepthMap(origin, step, np.where(inside, z_in + depth, np.nan), depth)


def test_entry_picks_deepest_strip_and_respects_far_wall():
    cfg = load_config()
    bowl = make_bowl(cfg)
    # a deep trough along the drag direction on the -y side, shallow elsewhere
    dmap = _synthetic_map(bowl, lambda x, y: np.where(np.abs(y + .02) < .025, .03, .012)
                          * np.clip(1 - np.hypot(x, y)/.07, 0, 1)*1.6)
    e = select_entry(dmap, bowl, .04, .012, .03, cfg['scoop'])
    assert e is not None and e.p[1] - bowl.center[1] < -.005
    end = e.p + .03*e.u
    assert bowl.wall_radius(e.surface_z - .012) - np.hypot(*(end-bowl.center[:2])) >= cfg['scoop']['far_wall_clearance']


def test_entry_rejects_when_too_shallow():
    cfg = load_config()
    bowl = make_bowl(cfg)
    dmap = _synthetic_map(bowl, lambda x, y: np.full_like(x, .008))
    assert select_entry(dmap, bowl, .04, .015, .04, cfg['scoop']) is None


def test_planned_scoop_clears_bowl(scene):
    """Every planned waypoint keeps the spoon and claw points above the (inflated) bowl surface."""
    pl = Planner(scene)
    c = scene.bowl.center
    P = ScoopParams(45, .012, .04, .5, 60)
    entry = Entry(c[:2] + [-.01, 0], np.array([1., 0.]), float(scene.bowl.z_inner(0)) + .026, 0., 0)
    assert pl.insert_length(entry, P) is not None
    wps, phases, dts, _ = pl.plan(entry, P)
    for (tip, a, n), ph in zip(wps, phases):
        elev = np.arcsin(np.clip(a[2], -1, 1))
        assert pl.clamp_z(tip[:2], tip[2], entry.u, elev, lift=(ph == 'lift')) <= tip[2] + 1e-6, ph
    assert phases[0] == 'approach' and phases[-1] == 'lift' and np.all(dts > 0)


def test_reduced_scene_freezes_beans_in_place(tmp_path):
    """reduced(): frozen beans keep their pose and lose their DoF; free beans and the arm keep pose and
    velocity; reducing again from a reduced scene works (stage switching)."""
    cfg = load_config()
    cfg['beans']['settle_seconds'] = .2
    full = ScoopScene(cfg, seed=0, n_beans=12, cache_dir=tmp_path)
    full.data.qvel[full.bean_dofadr[3]:full.bean_dofadr[3]+3] = [.1, 0, 0]
    pos0 = full.bean_positions()
    active = np.zeros(12, bool)
    active[[3, 5]] = True
    red = full.reduced(active)
    assert red.model.nv == full.model.nv - 10*6 and red.n_free == 2
    np.testing.assert_allclose(red.bean_positions(), pos0, atol=1e-9)
    np.testing.assert_allclose(red.data.qvel[red.bean_dofadr[3]:red.bean_dofadr[3]+3], [.1, 0, 0])
    np.testing.assert_allclose(red.data.qpos[red.arm_qadr], full.data.qpos[full.arm_qadr])
    for _ in range(50):
        mujoco.mj_step(red.model, red.data)
    frozen = ~active
    np.testing.assert_allclose(red.bean_positions()[frozen], pos0[frozen], atol=1e-9)
    again = full.reduced(np.eye(12, dtype=bool)[5], state=red)
    np.testing.assert_allclose(again.bean_positions(), red.bean_positions(), atol=1e-9)
    assert again.n_free == 1 and again.data.time == red.data.time
