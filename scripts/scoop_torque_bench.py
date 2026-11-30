#!/usr/bin/env python3
"""Bench test of the scrape's torque cap on the real SO-101, in free air. Run it before any capped scrape.

  .venv/bin/python scripts/scoop_torque_bench.py                       # dry: no connection, prints the pose and steps
  .venv/bin/python scripts/scoop_torque_bench.py --execute             # free-air steps 100 -> 50 -> 30 -> 25 -> 20 %
  .venv/bin/python scripts/scoop_torque_bench.py --execute --press-test   # + gentle press on a soft surface (asks)

What it does (spoon mounted, bowl REMOVED from under the arm):
 1. moves to the scrape pose (the mid-drag pose of the side_scrape plan for the nominal bowl), raised --rise above it,
    i.e. the same joint configuration the cap will see, in free air;
 2. steps the RAM Torque_Limit (addr 48) of shoulder lift / elbow / wrist flex through --steps, holding each --hold s,
    logging per step the tip sag (FK of the measured joints vs the 100% pose), each joint's lag behind its command,
    Present_Load and Present_Temperature;
 3. stops and restores 100% if the sag exceeds --max-sag-mm, a capped joint lags more than the config's max_error_deg,
    or a servo is hotter than max_temp_c;
 4. (--press-test, explicit confirmation) at the cap fraction, lowers the spoon at 3 mm/s onto a soft surface you place
    under it (sponge on a kitchen scale), stops at contact (capped-joint lag), presses --press-mm further, holds, asks
    for the scale reading, then restores the torque holding the measured pose and rises straight up.
The torque limit is always restored (100% = the value read back from each servo at the start). Results go to
outputs/scoop_real/bench/<date>/<time>.json. q / Esc in the preview window stops and holds.
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'src'))

from feeding.rekep.environment import ReKepSO101Env  # noqa: E402
from feeding.scoop import real, torque, wrist  # noqa: E402
from feeding.scoop.controller import ScoopParams, plan_scrape, scrape_planner  # noqa: E402
from feeding.scoop.scene import ScoopScene, load_config  # noqa: E402
from feeding.scoop.solver import SpoonIK  # noqa: E402
from feeding.pickup.adapters.mujoco_model import JOINT_NAMES  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--execute', action='store_true', help='connect and move the arm (otherwise: plan and print only)')
    ap.add_argument('--config', default=str(ROOT/'config/scoop_real.json'))
    ap.add_argument('--preset', default='side_scrape', help='scrape preset whose mid-drag pose is tested')
    ap.add_argument('--steps', default='1,0.5,0.3,0.25,0.2', help='torque-limit fractions, in order')
    ap.add_argument('--hold', type=float, default=3., help='seconds per step')
    ap.add_argument('--rise', type=float, default=.08, help='m above the mid-drag pose (free air)')
    ap.add_argument('--max-sag-mm', type=float, default=10., help='stop if the tip sags more than this')
    ap.add_argument('--press-test', action='store_true', help='also do the gentle press on a soft surface (asks first)')
    ap.add_argument('--press-mm', type=float, default=3., help='press this far past contact')
    ap.add_argument('--press-max-descent', type=float, default=.06, help='m; give up if no contact within this')
    ap.add_argument('--yes', action='store_true', help='skip the "move?" prompt (never the press confirmation)')
    a = ap.parse_args()

    rc = json.loads(Path(a.config).read_text())
    tcfg = rc['torque_cap']
    steps = [float(v) for v in a.steps.split(',')]
    if min(steps) < tcfg.get('min_fraction', .2):
        raise SystemExit(f"Steps below min_fraction {tcfg.get('min_fraction', .2)}: the arm cannot hold itself up")
    print(f'[bench] register {torque.REGISTER}: SRAM address {torque.RAM_ADDRESS}, 2 bytes (checked against the LeRobot '
          f'table: {torque.verify_ram_register()}); EEPROM {torque.EEPROM_REGISTER} is never written')

    # ---- the pose: mid-drag of the scrape plan for the nominal bowl, raised into free air
    preset = rc['presets'][a.preset]
    cfg = load_config()
    cfg['spoon'].update(rc['spoon'])
    cfg['bowl_center_xy'] = rc['bowl_xy_nominal']
    cfg['scoop'].update(rc.get('scoop_overrides', {}))
    cfg['beans']['settle_seconds'] = .01
    geo = ScoopScene(cfg, seed=0, n_beans=1, cache_dir=ROOT/'outputs/scoop_sim/placement_cache')
    env = ReKepSO101Env(yaml.safe_load((ROOT/'src/feeding/rekep/configs/config.yaml').read_text())['env'],
                        execute=a.execute, hardware=a.execute)
    out_dir = ROOT/rc['output_root']/'bench'/time.strftime('%Y-%m-%d')
    rec = dict(steps=[], args=vars(a), torque_cap=tcfg)
    cap = None
    try:
        env.reset(unfold=False)
        if a.execute and env.at_rest(tolerance_deg=env.config['near_rest_deg']):
            env.reset(unfold=True)
        jaw = real.clamp_spoon(env, torque_limit=rc.get('clamp_torque_limit', 600)) if a.execute \
            else float(env.get_command_jaw())
        ik = SpoonIK(geo.spoon, float(np.clip(jaw, *env.kinematics.joint_limits_rad[-1])))
        ik.bounds = env.kinematics.joint_limits_rad[:5]
        tc = rc.get('tip_correction', {})
        ik.correction = (tc.get('radial', 0.), tc.get('down', 0.))
        planner = scrape_planner(geo, preset.get('press', .003), preset.get('lift_wall', .004),
                                 preset.get('scoop_overrides'))
        res = plan_scrape(planner, ik, ScoopParams.from_vector(preset['params']))
        if res is None:
            raise SystemExit('No scrape plan for the nominal bowl: check bowl_xy_nominal / the spoon config')
        wps, phases = res[2][0], res[2][1]
        drag = [k for k, ph in enumerate(phases) if ph == 'drag']
        tip, ax, nrm = wps[drag[len(drag)//2]]
        q_drag = res[2][4][drag[len(drag)//2]]
        q_air, pe, ae = ik.solve(tip + [0, 0, a.rise], ax, nrm, q_drag)
        if pe > .003 or ae > 3:
            raise SystemExit(f'Free-air pose not reachable ({pe*1e3:.0f} mm / {ae:.0f} deg off): lower --rise')
        rec.update(q_air=q_air.tolist(), tip_air=(tip + [0, 0, a.rise]).tolist(), q_drag=np.asarray(q_drag).tolist())
        print(f"[bench] free-air pose: tip {np.round((tip + [0, 0, a.rise])*1e3).astype(int).tolist()} mm, joints "
              f"{np.round(np.rad2deg(q_air), 1).tolist()} deg ({a.rise*100:.0f} cm above the mid-drag pose)")
        cap = torque.TorqueCap(env.robot.reader.robot.bus if a.execute else None, tcfg['joints'],
                               tcfg.get('min_fraction', .2))
        print(f'[bench] start values {cap.full}; steps ' +
              ', '.join(f"{f*100:.0f}% -> {cap.values(f)['elbow_flex']}" for f in steps))
        if not a.execute:
            print('[bench] dry run: nothing connected or moved. Add --execute (bowl removed from under the arm).')
            return
        if not a.yes:
            input('[motion] REMOVE THE BOWL. The arm moves to the free-air pose above where the bowl was. '
                  'Enter to go, Ctrl-C to abort: ')
        bus = env.robot.reader.robot.bus
        try:
            print(f"[bench] servo Max_Temperature_Limit (EEPROM, read only): "
                  f"{bus.sync_read('Max_Temperature_Limit', list(tcfg['joints']), normalize=False)}")
        except Exception:
            pass
        clear = real.Clearance(planner, ik)
        limits = env.kinematics.joint_limits_rad
        model_clear = lambda q: float(np.min(env.kinematics.clearances(np.r_[q, ik.jaw])))
        for p in real.route(clear, env.get_arm_joint_positions(), q_air, limits, rc['transit_clearance'], model_clear):
            env.execute_path(np.atleast_2d(p), rc.get('travel_speed', .25), jaw)
        env.hold(1.)

        def sample():
            q = env.robot.joint_positions()
            st = torque.read_status(bus, tcfg['joints'])
            err = torque.joint_errors_deg(env.robot.last[:5], q[:5], JOINT_NAMES[:5], tcfg['joints'])
            return q, float(ik.fk(q[:5])[0][2]), err, st
        _, z0, _, _ = sample()
        stopped = None
        for f in steps:
            cap.set(f, force=True)
            t0, rows = time.monotonic(), []
            while time.monotonic() - t0 < a.hold:
                q, z, err, st = sample()
                sag = (z0 - z)*1e3
                rows.append(dict(t=round(time.monotonic()-t0, 3), sag_mm=round(sag, 2), err_deg=err, **st))
                why = torque.limit_breach(err, st['temp'], tcfg['max_error_deg'], tcfg['max_temp_c'])
                if sag > a.max_sag_mm:
                    why = f'sag {sag:.1f} mm > {a.max_sag_mm}'
                if why:
                    stopped = f'{f*100:.0f}%: {why}'
                    break
                env.hold(.05)
            last = rows[-1]
            rec['steps'].append(dict(fraction=f, register=cap.values(f), read_back=cap.read_back(), rows=rows,
                                     sag_mm_end=last['sag_mm'], sag_mm_max=max(r['sag_mm'] for r in rows)))
            print(f"[bench] {f*100:4.0f}%  reg {cap.values(f)['elbow_flex']:4d}  sag end {last['sag_mm']:5.1f} mm max "
                  f"{max(r['sag_mm'] for r in rows):5.1f}  lag " + ' '.join(f'{j[:5]} {v:.1f}' for j, v in last['err_deg'].items())
                  + f"  load {last['load']}  temp {last['temp']}")
            if stopped:
                print(f'[bench] STOP at {stopped}: restoring 100%')
                break
        real.hold_in_place(env, jaw)
        cap.restore()
        print(f'[bench] restored: read back {cap.read_back()} (start {cap.full})')
        env.execute_path(np.atleast_2d(q_air), .1, jaw)
        rec['stopped'] = stopped

        if a.press_test and not stopped:
            f = tcfg['fraction']
            ans = input(f'[press] Put a SOFT surface (sponge on a kitchen scale) 1-4 cm under the spoon dish. The arm will '
                        f'lower the spoon at 3 mm/s with the torque cap at {f*100:.0f}%, stop at contact and press '
                        f'{a.press_mm:.0f} mm further. Type "press" to go, anything else skips: ')
            if ans.strip().lower() == 'press':
                tare = float(input('[press] Scale reading now (g): ') or 0)
                tip0, R = ik.fk(q_air)
                path = [q_air]
                for dz in np.arange(.001, a.press_max_descent + 1e-9, .001):
                    q, pe, ae = ik.solve(tip0 - [0, 0, dz], R[:, 0], R[:, 2], path[-1])
                    if pe > .003 or ae > 3:
                        break
                    path.append(q)
                path = np.array(path)
                sched = torque.CapSchedule(cap, dict(tcfg, phases=['press']))
                lagdet, info, plog = wrist.ContactByLag(rc.get('touchoff', {})), {}, []
                real.follow(env, path, np.r_[0., np.full(len(path)-1, .001/.003)], jaw, plog, ['press']*len(path),
                            cap=sched, stop_when=lambda ph, err: 'contact' if lagdet(err) else None, info=info)
                press = dict(contact=info.get('stopped'), log=plog)
                if info.get('stopped'):
                    q_c = np.asarray(info['q'])
                    tip_c, Rc = ik.fk(q_c)
                    q_p, pe, ae = ik.solve(tip_c - [0, 0, a.press_mm/1e3], Rc[:, 0], Rc[:, 2], q_c)
                    real.follow(env, np.array([q_c, q_p]), [0., 1.], jaw, plog, ['press']*2, cap=sched)
                    t0, rows = time.monotonic(), []
                    while time.monotonic() - t0 < 2.:
                        q, z, err, st = sample()
                        rows.append(dict(t=round(time.monotonic()-t0, 3), err_deg=err, **st))
                        env.hold(.05)
                    grams = float(input('[press] Scale reading now, pressed (g): ') or 0) - tare
                    press.update(contact_tip_z=float(tip_c[2]), descended_mm=float((tip0[2]-tip_c[2])*1e3),
                                 rows=rows, scale_g=grams, force_N=grams*9.81e-3)
                    print(f'[press] contact after {press["descended_mm"]:.0f} mm; pressed {a.press_mm:.0f} mm more: '
                          f'{grams:.0f} g on the scale = {grams*9.81e-3:.1f} N; last load {rows[-1]["load"]}')
                else:
                    print('[press] no contact felt within the descent: check the lag threshold (touchoff.contact_error_deg) '
                          'against the free-air lag above')
                real.stiffen_in_place(env, sched, jaw, plog, 'press end')
                real.retreat_up(env, ik, env.get_arm_joint_positions(), jaw, rise=.03)
                print(f'[press] restored: read back {cap.read_back()}')
                rec['press'] = press
    except BaseException as e:
        if a.execute and cap is not None:
            try:
                env.robot.stop()
                cap.restore()
                print(f'[bench] {e!r}: holding, torque limit restored ({cap.read_back()})')
            except Exception as e2:
                print(f'[bench] {e!r}; could not restore the torque limit ({e2!r}): POWER-CYCLE the arm before any run')
        raise
    finally:
        if a.execute:
            out_dir.mkdir(parents=True, exist_ok=True)
            path = out_dir/f"{time.strftime('%H%M%S')}.json"
            path.write_text(json.dumps(rec, indent=1, default=str))
            print(f'[bench] log: {path.relative_to(ROOT)}')
        env.close()


if __name__ == '__main__':
    main()
