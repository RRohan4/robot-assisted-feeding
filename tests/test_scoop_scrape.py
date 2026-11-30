"""Scrape planner, torque cap, wrist-camera touch-off / fill and the stop rule (no hardware, no camera)."""
import json
from pathlib import Path

import numpy as np
import pytest

from feeding.scoop import real, torque, wrist
from feeding.scoop.controller import Planner, ScoopParams, plan_scrape, scrape_planner
from feeding.scoop.scene import ScoopScene, Spoon, load_config
from feeding.scoop.solver import SpoonIK

ROOT = Path(__file__).resolve().parents[1]
RC = json.loads((ROOT/'config/scoop_real.json').read_text())


def _side_cfg():
    cfg = load_config()
    cfg['spoon'].update(RC['spoon'])
    cfg['bowl_center_xy'] = RC['bowl_xy_nominal']
    cfg['scoop'].update(RC['scoop_overrides'])
    cfg['beans']['settle_seconds'] = .01
    return cfg


@pytest.fixture(scope='module')
def geo(tmp_path_factory):
    return ScoopScene(_side_cfg(), seed=0, n_beans=1, cache_dir=tmp_path_factory.mktemp('cache'))


def _clearances(pl, wps, phases, phase):
    sp = ~pl.is_claw
    out = []
    for (tip, a, n), ph in zip(wps, phases):
        if ph == phase:
            w = tip + pl.under @ np.column_stack([a, np.cross(n, a), n]).T
            c = w[:, 2] - pl.bowl.floor(w[:, :2])
            out.append((c[sp].min(), c[~sp].min()))
    return np.array(out)


def test_config_describes_the_side_mount_spoon():
    s, sj = RC['spoon'], json.loads((ROOT/'outputs/spoon/spoon_side_drop10_bend20_neck31.json').read_text())
    assert s['neck'] == sj['params']['neck'] and s['mount_pitch_deg'] == sj['bend_deg']
    assert s['mount_roll_deg'] == sj['derived']['roll_deg'] == -90
    assert np.allclose(np.array(s['mount_offset'])*1e3, sj['derived']['mount_offset_site_mm'])
    assert s['outline']['keel_bottom_XZ_mm'] == sj['planner_outline']['keel_bottom_XZ_mm']
    sp = Spoon(s)
    assert len(sp.mount_points) == 8 + len(sj['planner_outline']['connector_hull_spoon_frame_mm'])
    assert RC.get('fingertip_to_dish_center') is None


def test_scrape_follows_the_floor_and_keeps_claw_margins(geo):
    pr = RC['presets']['side_scrape']
    pl = scrape_planner(geo, pr['press'], pr['lift_wall'], pr['scoop_overrides'])
    ik = SpoonIK(geo.spoon, 0.)
    res = plan_scrape(pl, ik, ScoopParams.from_vector(pr['params']))
    assert res is not None
    entry, P, (wps, phases, dts, info, Q, ok, pe, ae) = res
    assert ok and info['scrape_dish_mid_from_centre'] < .02
    drag = _clearances(pl, wps, phases, 'drag')
    # the dish rides the floor `press` deep for most of the drag; the claw/camera never closer than its margin
    assert np.mean(np.abs(drag[:, 0] + pr['press']) < 5e-4) > .5
    assert drag[:, 0].min() > -pr['press'] - 5e-4
    assert drag[:, 1].min() > pl.cfg['claw_margin'] - 5e-4
    lift = _clearances(pl, wps, phases, 'lift')
    assert lift[:, 0].min() > pr['lift_wall'] - 5e-4
    # the normal planner with the same scene never goes below its wall margin
    base = Planner(geo)
    assert base.cfg['wall_margin'] > 0 and not base.floor_follow


def test_probe_plan_reaches_past_the_floor(geo):
    pr = RC['presets']['side_scrape']
    pl = scrape_planner(geo, pr['press'], pr['lift_wall'], pr['scoop_overrides'])
    ik = SpoonIK(geo.spoon, 0.)
    entry, P, _ = plan_scrape(pl, ik, ScoopParams.from_vector(pr['params']))
    pp = real.probe_plan(pl, ik, entry, P, .015, .005, floor_press=pr['press'])
    assert pp is not None
    wps, phases, dts, Q, ex = pp
    assert phases[-1] == 'drag' and len(Q) == len(wps)
    assert real.model_floor_clearance(pl, ik, Q[-1]) < -pr['press'] + 5e-4   # commanded into the floor: the cap stalls it
    speeds = [np.linalg.norm(wps[i][0]-wps[i-1][0])/dts[i] for i in range(1, len(wps))
              if phases[i] != 'approach' or wps[i][0][2] < entry.surface_z + .015]   # slow from 15 mm above the surface
    assert speeds and max(speeds) <= .005 + 1e-9


def test_stop_rule_counts_consecutive_near_empty_scoops():
    s = wrist.EmptyStreak(3)
    assert [s.add(x) for x in (True, True, False, True, True)] == [False]*5
    assert s.add(True)
    s.reset()
    assert not s.add(True)
    assert not any(wrist.EmptyStreak(0).add(True) for _ in range(5))      # 0 = off


def test_torque_limit_is_the_ram_register():
    assert torque.verify_ram_register() == (48, 2)
    from lerobot.motors.feetech.tables import STS_SMS_SERIES_CONTROL_TABLE as T
    assert T['Max_Torque_Limit'][0] < T['Torque_Enable'][0] <= T['Torque_Limit'][0]


class FakeBus:
    def __init__(self, start=1000):
        self.reg = {j: start for j in torque.CAPPED}
        self.writes = []
        self.motors = {j: type('M', (), {'model': 'sts3215'})() for j in torque.CAPPED}

    def sync_read(self, name, joints, normalize=False, num_retry=0):
        if name == 'Torque_Limit':
            return {j: self.reg[j] for j in joints}
        return {j: (35 if name == 'Present_Temperature' else 100) for j in joints}

    def sync_write(self, name, values, normalize=False, num_retry=0):
        assert name == 'Torque_Limit' and not normalize
        self.reg.update(values)
        self.writes.append(dict(values))


def test_torque_cap_floor_and_exact_restore():
    bus = FakeBus(start=970)
    cap = torque.TorqueCap(bus, min_fraction=.2)
    assert cap.values(.1) == {j: 200 for j in torque.CAPPED}             # never below the gravity floor
    assert cap.set(.2) and bus.reg['elbow_flex'] == 200
    assert not cap.set(.205)                                              # < 1% change: no write
    cap.restore()
    assert bus.reg == {j: 970 for j in torque.CAPPED}                     # back to what was read, not 1000
    with pytest.raises(RuntimeError):
        torque.TorqueCap(FakeBus(start=200))                              # a run that did not restore: refuse
    assert torque.limit_breach({'elbow_flex': 4.5}, None, 4., 55).startswith('elbow_flex')
    assert torque.limit_breach({'elbow_flex': 1.}, {'elbow_flex': 60}, 4., 55).endswith('(limit 55)')
    assert torque.limit_breach({'elbow_flex': 1.}, {'elbow_flex': 40}, 4., 55) is None


class FakeEnv:
    """Arm that tracks its command except for `lag` rad on the elbow while the cap is below 100%."""
    execute = True

    def __init__(self, bus, lag=0.):
        self.config = dict(step_seconds=.002, stall_seconds=1.)
        self.bus, self.lag, self.sent = bus, lag, []
        env = self
        self.q = np.zeros(6)

        class Robot:
            last = np.zeros(6)

            def joint_positions(self):
                return env.q.copy()

            def command_joints(self, target, max_delta_rad):
                env.sent.append(np.array(target))
                self.last = np.array(target)
                env.q = np.array(target, float)
                if env.bus.reg['elbow_flex'] < 1000:
                    env.q[2] -= env.lag                                    # capped elbow sags behind its command
                return env.q.copy()

            def wait(self, s):
                pass

            def stop(self):
                pass
        self.robot = Robot()
        self.robot.reader = type('Rd', (), {})()
        self.robot.reader.robot = type('Rb', (), {})()
        self.robot.reader.robot.bus = bus

    def _command_lagging(self, target):
        prev = self.robot.last.copy()
        cur = self.robot.command_joints(target, max_delta_rad=.1)
        self.last_error = prev[:5] - cur[:5]
        return 1., float(np.max(np.abs(self.last_error)))


def _scoop_path():
    phases = ['approach']*5 + ['insert']*10 + ['drag']*20 + ['lift']*10
    Q = np.zeros((len(phases), 5))
    Q[:, 1] = np.linspace(0, .2, len(phases))
    return Q, np.r_[0., np.full(len(phases)-1, .01)], phases


def test_follow_caps_the_insert_and_drag_and_restores_before_the_lift():
    bus = FakeBus()
    env = FakeEnv(bus, lag=np.deg2rad(1.))
    cfg = dict(RC['torque_cap'], ramp_in_s=0., ramp_out_s=0.)
    sched = torque.CapSchedule(torque.TorqueCap(bus), cfg)
    Q, dts, phases = _scoop_path()
    log = []
    real.follow(env, Q, dts, 0., log, phases, cap=sched)
    capped = [r for r in log if r.get('cap') is not None and r['phase'] != 'restore']
    assert capped and {r['phase'] for r in capped} <= {'insert', 'drag'}
    assert min(r['cap'] for r in capped) == pytest.approx(.2)
    i_restore = next(i for i, r in enumerate(log) if r['phase'] == 'restore')
    assert all(r['phase'] != 'lift' for r in log[:i_restore])            # restored before any lift command
    assert bus.reg == {j: 1000 for j in torque.CAPPED} and sched.done
    assert all(r['cap'] is None for r in log[i_restore+1:] if r['phase'] == 'lift')


def test_follow_aborts_on_capped_lag_and_still_restores():
    bus = FakeBus()
    env = FakeEnv(bus, lag=np.deg2rad(6.))
    sched = torque.CapSchedule(torque.TorqueCap(bus), dict(RC['torque_cap'], ramp_in_s=0., ramp_out_s=0.))
    Q, dts, phases = _scoop_path()
    with pytest.raises(ValueError, match='Torque-cap guard'):
        real.follow(env, Q, dts, 0., [], phases, cap=sched)
    assert bus.reg == {j: 1000 for j in torque.CAPPED}


def test_follow_stops_on_touch_and_holds():
    bus = FakeBus()
    env = FakeEnv(bus)
    Q, dts, phases = _scoop_path()
    info = {}
    real.follow(env, Q, dts, 0., [], phases, stop_when=lambda ph, err: 'touch' if ph == 'drag' else None, info=info)
    assert info['stopped'] == 'touch' and phases[info['k']] == 'drag'
    assert np.allclose(env.sent[-1][:5], info['q'])                       # held where it measurably is


def test_tip_band_visibility_and_dish_coverage():
    view = wrist.SpoonView.from_calibration(Spoon(_side_cfg()['spoon']),
                                            ROOT/'config/calibration/wrist_hand_eye.json', RC['touchoff'])
    assert view.in_view and view.tip_band.sum() > 100 and not (view.tip_band & ~view.dish).any()
    H, W = view.dish.shape
    rng = np.random.default_rng(0)
    ref = np.clip(rng.normal(150, 5, (H, W, 3)), 0, 255).astype(np.uint8)          # grey printed spoon
    frame = np.clip(ref*.8, 0, 255).astype(np.uint8)                                 # darker (auto-exposure)
    assert wrist.tip_visibility(frame, ref, view, RC['touchoff']) > .99
    assert wrist.dish_coverage(frame, ref, view, RC['touchoff']) < .01
    beans = frame.copy()
    beans[view.tip_band] = (120, 25, 30)                                             # red beans over the tip
    v = wrist.tip_visibility(beans, ref, view, RC['touchoff'])
    assert v < .05
    det = wrist.TouchDetector(RC['touchoff'])
    assert not det(.99) and not det(v) and det(v)                                    # two frames in a row
    assert 0 < wrist.dish_coverage(beans, ref, view, RC['touchoff']) < .2
    assert wrist.touch_surface('pile', .040, .0, {'pile': .008}) == pytest.approx(.048)
    assert wrist.touch_surface('floor', .0, .002, {'floor': .0005}) == pytest.approx(.0015)
