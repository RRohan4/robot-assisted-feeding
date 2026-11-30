"""Tilted bowl: geometry, 3-D rim fit, depth map, planning and the bowl-arm ReKep tilt (synthetic points; no
camera, no robot)."""
import json
from pathlib import Path

import numpy as np
import pytest

from feeding.scoop import tilt
from feeding.scoop.bowl import Bowl
from feeding.scoop.controller import ScoopParams
from feeding.scoop.scene import ScoopScene, load_config
from feeding.scoop.solver import SpoonIK

ROOT = Path(__file__).resolve().parents[1]
RC = json.loads((ROOT/'config/scoop_real.json').read_text())
PROFILE = ROOT/RC['bowl_profile']
PROF = json.loads(PROFILE.read_text())
OUTER = tilt.load_outer(PROF)
XY, TZ = np.array([.32, -.085]), -.012
CAM = np.array(json.loads((ROOT/'config/calibration/external_camera.json').read_text())['T_base_camera'])[:3, 3]


def _base():
    return Bowl.from_json(PROFILE, XY, TZ)


def _rel(theta, rel):
    return tilt.TiltedBowl.resting(_base(), OUTER, theta, tilt.abs_azimuth(rel, XY), XY, TZ)


def test_untilted_model_matches_the_flat_bowl():
    b = _base()
    tb = tilt.TiltedBowl(b, OUTER, np.eye(3), np.zeros(3), TZ)
    rng = np.random.default_rng(0)
    xy = b.center[:2] + rng.uniform(-.12, .12, (20000, 2))
    rho = np.hypot(*(xy - b.center[:2]).T)
    d = tb.floor(xy) - b.floor(xy)
    inside = rho < b.rim_radius - .006
    floor = rho < .05
    assert np.median(np.abs(d[inside])) < 3e-4 and np.percentile(np.abs(d[floor]), 99) < 1.5e-3
    # on the steep wall the 0.5 mm cells take their highest point: never less conservative than Bowl.floor
    assert np.all(d[inside] > -1.5e-3)
    # over the rim the same; outside, the model also has the outer wall (never lower than Bowl.floor's table)
    edge = np.abs(rho - (b.rim_radius + b.wall + .005)) < .001        # Bowl.floor's step from rim to table
    assert np.all(d[~inside & ~edge] > -1.5e-3)
    assert tb.theta_deg < 1e-6 and np.allclose(tb.center, b.center)


@pytest.mark.parametrize('theta,az', [(20., 110.), (35., -60.)])
def test_tilted_inner_surface_matches_a_rotated_reference(theta, az):
    """inner_z of the height field against the exact surface: bisect along each vertical line for the point whose
    bowl-frame (rho, h) lies on the scanned inner profile."""
    b = _base()
    tb = tilt.TiltedBowl.resting(b, OUTER, theta, az, XY, TZ)
    rng = np.random.default_rng(1)
    xy = tb.center[:2] + rng.uniform(-.06, .06, (300, 2))
    xy = xy[np.isfinite(tb.inner_z(xy))]

    def f(p, z):                       # > 0 above the inner surface (in the bowl's own frame)
        rho, h = tb.to_bowl(np.r_[p, z][None])
        return h[0] - np.interp(rho[0], b.inner_rh[:, 0], b.inner_rh[:, 1])
    errs = []
    for p in xy:
        lo, hi = tb.tz - .05, tb.rim_max + .05
        if f(p, lo) > 0 or f(p, hi) < 0:
            continue
        for _ in range(40):
            mid = (lo + hi)/2
            lo, hi = (lo, mid) if f(p, mid) > 0 else (mid, hi)
        rho, _ = tb.to_bowl(np.r_[p, lo][None])
        if rho[0] < b.rim_radius - .01:          # skip the steep upper wall (the field there is the cell minimum)
            errs.append(tb.inner_z(p)[0] - lo)
    errs = np.abs(errs)
    assert len(errs) > 100 and np.median(errs) < 4e-4 and np.percentile(errs, 95) < 1.5e-3
    assert abs(tb.theta_deg - theta) < 1e-6 and abs(((tb.az_deg - az + 180) % 360) - 180) < 1e-6


def test_resting_and_hinged_bowls_touch_the_table():
    for th, az in ((15., -60.), (30., 165.)):
        tb = tilt.TiltedBowl.resting(_base(), OUTER, th, az, XY, TZ)
        assert abs(tb.lowest_outer - TZ) < 1e-3
        hb = tilt.TiltedBowl.hinged(_base(), OUTER, th, az, TZ)
        assert abs(hb.lowest_outer - TZ) < 1e-3 and np.allclose(hb.R, tb.R)
        d = np.array([np.cos(np.deg2rad(az)), np.sin(np.deg2rad(az))])
        assert (tb.low_point() - tb.center[:2]) @ d > .01        # beans pool toward the low side


def _camera_points(tb, rng, beans_depth=0., n=40000):
    """What the RealSense sees: rim top, inner surface facing the camera, outer wall facing it, table, an optional
    pooled bean layer; 1 mm noise."""
    b = tb.base
    pts = []
    phi = rng.uniform(0, 2*np.pi, n)
    r = rng.uniform(b.rim_radius, b.rim_radius + b.wall, n)
    pts.append(np.column_stack([r*np.cos(phi), r*np.sin(phi), np.zeros(n)]))
    for rh, sgn in ((b.inner_rh, 1.), (OUTER, -1.)):
        k = rng.integers(1, len(rh), n)
        dr, dh = rh[k, 0] - rh[k-1, 0], rh[k, 1] - rh[k-1, 1]
        nrm2 = sgn*np.column_stack([-dh, dr])/np.hypot(dr, dh)[:, None]
        ph = rng.uniform(0, 2*np.pi, n)
        P = np.column_stack([rh[k, 0]*np.cos(ph), rh[k, 0]*np.sin(ph), rh[k, 1]])
        N = np.column_stack([nrm2[:, 0]*np.cos(ph), nrm2[:, 0]*np.sin(ph), nrm2[:, 1]])
        W, Nw = P @ tb.R.T + tb.center, N @ tb.R.T
        pts.append(((W - tb.center) @ tb.R)[np.einsum('ij,ij->i', CAM - W, Nw) > 0])
    P = np.vstack(pts) @ tb.R.T + tb.center
    t = tb.center[:2] + rng.uniform(-.2, .2, (n, 2))
    t = t[np.hypot(*(t - tb.center[:2]).T) > .13]
    P = np.vstack([P, np.column_stack([t, np.full(len(t), TZ)])])
    if beans_depth:
        g = tb.center[:2] + rng.uniform(-.09, .09, (n, 2))
        zf = tb.inner_z(g)
        level = np.nanmin(tb.Fin) + beans_depth
        k = np.isfinite(zf) & (zf < level)
        P = P[~(np.isfinite(tb.inner_z(P[:, :2])) & (P[:, 2] < level) & (P[:, 2] < tb.rim_min))]
        P = np.vstack([P, np.column_stack([g[k], np.full(k.sum(), level)])])
    return P + rng.normal(0, .001, P.shape)


@pytest.mark.parametrize('theta,rel', [(0., 0.), (15., -45.), (25., 180.), (35., 90.)])
def test_rim_fit_recovers_the_tilt(theta, rel):
    rng = np.random.default_rng(int(theta))
    tb = _rel(theta, rel)
    P = _camera_points(tb, rng)
    tb2, fit, lines = tilt.observe_tilt(P, _base(), OUTER, XY + [.02, -.015], TZ, RC)
    assert fit['ok'], fit['why']
    assert abs(fit['theta_deg'] - theta) < 1.
    assert np.linalg.norm(fit['center'] - tb.center) < .004
    if theta == 0:
        assert tb2 is None                       # flat: the runner keeps its unchanged flat path
    else:
        assert abs((fit['az_deg'] - tb.az_deg + 180) % 360 - 180) < 4.
        assert tb2 is not None and np.linalg.norm(tb2.center - tb.center) < .004
        assert 'low side' in lines[1]


def test_override_builds_a_resting_bowl():
    tb, fit, lines = tilt.observe_tilt(_camera_points(_rel(0., 0.), np.random.default_rng(3)), _base(), OUTER, XY, TZ,
                                       RC, override=(20., 180.))
    assert abs(tb.theta_deg - 20) < 1e-6 and abs(tilt.rel_azimuth(tb.az_deg + 180, tb.center[:2])) < 1.
    assert 'toward the spoon arm' in tb.describe()


def test_tilted_depth_map_finds_the_pool():
    tb = _rel(20., 180.)
    P = _camera_points(tb, np.random.default_rng(4), beans_depth=.015)
    dmap, seen = tilt.bean_depth_map_tilted(P, tb)
    assert seen > .3
    assert .010 < np.nanmax(dmap.depth) < .02
    pool = tilt.bean_pool(dmap, tb)
    assert np.hypot(*(pool - tb.low_point())) < .02


# ------------------------------------------------------------------ planning (real spoon / claw geometry)
@pytest.fixture(scope='module')
def geo(tmp_path_factory):
    cfg = load_config()
    cfg['bowl_profile'] = RC['bowl_profile']
    cfg['spoon'].update(RC['spoon'])
    cfg['scoop'].update(RC['scoop_overrides'])
    cfg['bowl_center_xy'], cfg['table_top_z'] = XY.tolist(), TZ
    cfg['beans']['settle_seconds'] = .01
    return ScoopScene(cfg, seed=0, n_beans=1, cache_dir=tmp_path_factory.mktemp('cache'))


def test_v10_scrape_plans_the_sim_wedge(geo):
    tb = _rel(15., -45.)
    pre = RC['presets']['tilt_v10']
    entry, P, plan, pl, lines = tilt.plan_tilted(tb, geo, SpoonIK(geo.spoon, 0.), ScoopParams.from_vector(pre['params']),
                                                 pre, geo.cfg, None, None, diagnose=False)
    assert plan is not None and plan[5], lines
    wps, phases, dts, info, Q, ok, pe, ae = plan
    assert info['frac_press'] > .8 and not info['pull']
    assert np.hypot(*(np.asarray(info['end']) - tb.low_point())) < .01
    # every solved pose keeps the claw/camera margin over the tilted bowl (FK, not the plan)
    ik = SpoonIK(geo.spoon, 0.)
    for q, ph in zip(Q, phases):
        tip, R = ik.fk(q)
        w = tip + pl.under @ R.T
        clr = w[:, 2] - tb.floor(w[:, :2])
        assert clr[pl.is_claw].min() > pre['tilt']['margin'] - .003


def test_uncapped_scoop_on_a_tilted_bowl(geo):
    tb = _rel(20., -45.)
    P = ScoopParams.from_vector(RC['presets']['side_base'])
    dmap = tilt.synthetic_pool_map(tb, .02)
    entry, P_used, plan, pl, lines = tilt.plan_tilted(tb, geo, SpoonIK(geo.spoon, 0.), P, {}, geo.cfg, dmap,
                                                      [.025, .02, .015, .01, .005], diagnose=False)
    # with a thin pooled layer the plain axis insertion does not clear (as on the flat bowl at 2 cm): the uncapped
    # hover scrape at the pool takes over, at the normal claw margin
    assert plan is not None and plan[5], lines
    assert plan[3].get('kind') == 'hover' and 'hover scrape' in lines[0]
    assert np.hypot(*(np.asarray(plan[3]['end']) - tb.low_point())) < .01
    assert pl.cfg['claw_margin'] == geo.cfg['scoop']['claw_margin'] and pl.cfg['wall_margin'] > 0


def test_unplannable_tilt_says_why_and_suggests_one(geo):
    tb = _rel(45., 180.)
    pre = RC['presets']['tilt_v10']
    entry, P, plan, pl, lines = tilt.plan_tilted(tb, geo, SpoonIK(geo.spoon, 0.), ScoopParams.from_vector(pre['params']),
                                                 pre, geo.cfg, None, None, max_tries=4)
    if plan is None:
        assert 'NOT PLANNABLE' in lines[0] and 'nearest plannable' in lines[-1]


# ------------------------------------------------------------------ bowl arm (ReKep)
def test_rekep_tilt_program_and_solve():
    from feeding.rekep import bowl_tilt as BT
    b = _base()
    az = tilt.abs_azimuth(180., XY)
    kp = BT.bowl_keypoints(b, OUTER, np.eye(3), b.center, az, TZ)
    assert kp.shape == (10, 3) and kp[0][2] == kp[1][2]
    hi = np.deg2rad(az + 180)
    arm = BT.BowlArm.load(base_xy_yaw=(*(XY + .28*np.array([np.cos(hi), np.sin(hi)])), np.degrees(hi) + 180))
    assert not arm.calibrated
    r = BT.solve_tilt(arm, kp, 20., b.rim_radius + b.wall/2, pre_tilt=1.5)
    assert r['meta']['num_stages'] == 2 and r['meta']['grasp_keypoints'] == [0, -1]
    assert r['ok'], (r['grasp']['subgoal_violation'], r['tilt']['subgoal_violation'])
    assert abs(r['theta_deg'] - 20.) < 2. and abs(tilt.rel_azimuth(r['az_deg'] + 180, XY)) < 3.
