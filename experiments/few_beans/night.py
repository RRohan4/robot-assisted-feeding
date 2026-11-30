"""Batch drivers for the few-bean scoop (no rendering, simulators reused per worker): every episode is a randomised
case (tilt, tilt direction, bean count, wrong camera estimate) and up to `scoops` scoops; the score is the share of
the beans that end up carried in the dish.

    python experiments/few_beans/night.py screen --name s1 --variants s1 [--per-class 6] [--workers 10]
    python experiments/few_beans/night.py cem --name c1 --classes far_low,near_high --hours 3 [--base '{...}']
    python experiments/few_beans/night.py eval --name v1 --opts '{...}' --classes ... --per-class 12

Results: outputs/few_beans/night/<name>.jsonl (every episode) and <name>.txt (the table); the .txt ends with DONE."""
import argparse, json, sys, time
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT/'src'), str(Path(__file__).resolve().parent)]
OUT = ROOT/'outputs/few_beans/night'

# where the low side of the tilt is (deg from the radial line, 0 = far from the spoon arm) and how the bowl is held
CLASSES = dict(far_low=dict(az=(-90, 90), tilt=(8, 14), pool=30),      # pooled at 30 deg, lowered for the scoop
               far_high=dict(az=(-90, 90), tilt=(18, 30)),
               near_high=dict(az=(90, 270), tilt=(18, 30)),
               near_low=dict(az=(90, 270), tilt=(8, 14), pool=30))
BASE = dict(cap=.6, press=.005)
STIFF = dict(cap=1., press=.004, up_rate=.004)
VARIANTS = dict(
    s1=dict(base={}, stiff=STIFF, stiff_est=dict(STIFF, phi_mode='est'), steep48=dict(alpha=48.), steep48_stiff=dict(STIFF, alpha=48.),
            flat25_stiff=dict(STIFF, alpha=25.), fast=dict(speed2=.12), fast_stiff=dict(STIFF, speed2=.12),
            vfast_stiff=dict(STIFF, speed2=.25), dither=dict(dither_amp=.004, dither_s=1.5), dither_stiff=dict(STIFF, dither_amp=.004, dither_s=1.5),
            slow=dict(speed=.015), thinlip=dict(spoon_over=dict(thickness=.001)), thinlip_stiff=dict(STIFF, spoon_over=dict(thickness=.001))))
LADLE = dict(nose_hold=10., wall_stop=60., rise_max=.07, hold_s=.4)
VARIANTS['s2'] = dict(base={}, ladle=LADLE, ladle_stiff=dict(STIFF, **LADLE), ladle_w50=dict(LADLE, wall_stop=50.), ladle_w70=dict(LADLE, wall_stop=70.),
                      ladle_n0=dict(LADLE, nose_hold=0.), ladle_n20=dict(LADLE, nose_hold=20.), ladle_a48=dict(LADLE, alpha=48.),
                      ladle_hold1=dict(LADLE, hold_s=1.2), ladle_slowlift=dict(LADLE, lift1=.005, back=.012),
                      ladle_thin=dict(LADLE, spoon_over=dict(thickness=.001)), ladle_fast=dict(LADLE, speed2=.1))
VARIANTS['s2'].update(ladle_est=dict(LADLE, phi_mode='est'), ladle_est2=dict(LADLE, phi_mode='est2'), ladle_est2_stiff=dict(STIFF, phi_mode='est2', **LADLE),
                      est2=dict(phi_mode='est2'), ladle_est2_thin=dict(LADLE, phi_mode='est2', spoon_over=dict(thickness=.001)))
VARIANTS['s3'] = dict(base={}, aim=dict(aim='beans'), aim_jig=dict(aim='beans', jiggle=1.5), jig=dict(jiggle=1.5))
VARIANTS['s4'] = dict(base={}, repool=dict(repool=True), repool_jig=dict(repool=True, jiggle=1.), repool_fast=dict(repool=True, speed2=.12),
                      repool_dither=dict(repool=True, dither_amp=.004, dither_s=1.5))
CLASSES['side_low'] = dict(az=(45, 135), tilt=(8, 14), pool=30); CLASSES['side_low_r'] = dict(az=(225, 315), tilt=(8, 14), pool=30)
CLASSES['side_high'] = dict(az=(45, 135), tilt=(18, 30)); CLASSES['side_high_r'] = dict(az=(225, 315), tilt=(18, 30))
VARIANTS['s5'] = dict(front={}, auto=dict(blade='auto'), auto35=dict(blade='auto', psi_max=35.), auto65=dict(blade='auto', psi_max=65.),
                      auto_a45=dict(blade='auto', alpha=45.), auto_rp=dict(blade='auto', repool=True), front_rp=dict(repool=True))
VARIANTS['s6'] = dict(wrist={}, nowrist=dict(wrist=False), latmax50=dict(lat_max=.05), win35=dict(lat_win=.035), win35_f6=dict(lat_win=.035, fwd_win=.06),
                      gain05=dict(lat_gain=.05))
VARIANTS['s7'] = dict(base={}, thin=dict(spoon_over=dict(thickness=.001)), a48=dict(alpha=48.), aim=dict(aim='beans'))
VARIANTS['s8'] = dict(base={}, reland=dict(reland=3), reland_win=dict(reland=3, lat_win=.035), reland_hop25=dict(reland=3, hop=.025))
VARIANTS['s9'] = dict(old=dict(hover=.025, reland=0), new={}, new_win=dict(lat_win=.035), new_rp=dict(repool=True),
                      new_rp_thin=dict(repool=True, spoon_over=dict(thickness=.001)), new_rp_a48=dict(repool=True, alpha=48.))
CLASSES['far_mid'] = dict(az=(-90, 90), tilt=(14, 20), pool=30); CLASSES['far_steep'] = dict(az=(-90, 90), tilt=(20, 26), pool=30)
CLASSES['far_c'] = dict(az=(-45, 45), tilt=(8, 14), pool=30); CLASSES['far_s'] = dict(az=(45, 90), tilt=(8, 14), pool=30)
RP = dict(repool=True)
VARIANTS['s10'] = dict(ref=RP, a28=dict(RP, alpha=28.), a42=dict(RP, alpha=42.), press3=dict(RP, press=.003), press7=dict(RP, press=.007),
                       cap35=dict(RP, cap=.35), cap85=dict(RP, cap=.85), sp15=dict(RP, speed=.015), sp60=dict(RP, speed=.06),
                       back35=dict(RP, enter_back=.035), back65=dict(RP, enter_back=.065), lev5=dict(RP, level=5.), lev22=dict(RP, level=22.),
                       win35=dict(RP, lat_win=.035), latg3=dict(RP, lat_gain=.3), lift5=dict(RP, lift1=.005), nowrist=dict(RP, wrist=False))
VARIANTS['ref'] = dict(ref=RP)
VARIANTS['s11'] = dict(ref={}, lev5=dict(level=5.), levm5=dict(level=-5.), levm15=dict(level=-15.), ladle=LADLE, ladle_n0=dict(LADLE, nose_hold=0.),
                       fast=dict(speed2=.12), a28=dict(alpha=28.), a42=dict(alpha=42.), pump1=dict(pumps=1), pump2=dict(pumps=2),
                       pump2_slow=dict(pumps=2, pump_speed=.03), pump2_far=dict(pumps=2, pump_back=.025),
                       press8=dict(press=.008, cap=.9), thin=dict(spoon_over=dict(thickness=.001)), thin_pump2=dict(pumps=2, spoon_over=dict(thickness=.001)))
def tip(nh, ws, **kw):
    return dict(nose_hold=float(nh), wall_stop=float(ws), rise_max=.07, tuck_s=.8, carry=0., hold_s=.2, **kw)
VARIANTS['s12'] = dict(ref={}, tip30_62=tip(30, 62), tip40_62=tip(40, 62), tip40_55=tip(40, 55), tip40_70=tip(40, 70), tip50_62=tip(50, 62),
                       tip20_62=tip(20, 62), tip40_62_a45=tip(40, 62, alpha=45.), tip40_62_c10=dict(tip(40, 62), carry=-10.),
                       tip40_62_thin=tip(40, 62, spoon_over=dict(thickness=.001)), tip40_62_press=tip(40, 62, press=.007, cap=.85))
def fin(level, carry=-10., rock=None, **kw):
    return dict(level=float(level), tuck_s=.7, carry=float(carry), rock=rock, **kw)
VARIANTS['s13'] = dict(ref={}, tuck15=fin(15), tuck15_c20=fin(15, -20), climb0=dict(level=0.), climbm15=dict(level=-15.), tuck0=fin(0), tuckm15=fin(-15, -15),
                       rock15=fin(15, rock=40.), rock0=fin(0, rock=40.), rockm15=fin(-15, rock=40.), rock0_30=fin(0, rock=30.), rock0_50=fin(0, rock=50.),
                       rock0_slowlift=fin(0, rock=40., lift1=.005))
VARIANTS['s14'] = dict(ref={}, tuck=fin(15, -20), tuck_slow=fin(15, -20, lift1=.005), tuck_slow_c10=fin(15, -10, lift1=.005), slow=dict(lift1=.005),
                       tuck_slow_l10=fin(10, -20, lift1=.005), tuck_slow_back0=fin(15, -20, lift1=.005, back=0.))
TK = dict(tuck_s=.7, carry=-20.)
VARIANTS['s15'] = dict(ref={}, ladle=LADLE, ladle_tuck=dict(LADLE, **TK), ladle_slow=dict(LADLE, lift1=.005), ladle_tuck_slow=dict(LADLE, lift1=.005, **TK),
                       ladle_w55=dict(LADLE, wall_stop=55.), ladle_w65=dict(LADLE, wall_stop=65.), ladle_n5=dict(LADLE, nose_hold=5.), ladle_n15=dict(LADLE, nose_hold=15.),
                       ladle_hold1=dict(LADLE, hold_s=1.), ladle_press8=dict(LADLE, press=.008, cap=.9), ladle_a42=dict(LADLE, alpha=42.))
VARIANTS['s16'] = dict(ref_rp=RP, ladle_rp=dict(LADLE, **RP), ladle_rp_slow=dict(LADLE, lift1=.005, **RP), ladle_rp_win=dict(LADLE, lat_win=.035, **RP))
PSTAR = dict(LADLE, repool=True, **TK)                             # the policy as of 03:40: land + slide test, trace, ladle to the steep wall, tuck, lift; bowl arm re-pools
OLD = dict(hover=.025, reland=0)                                   # the controller as it was at midnight
VARIANTS['v_main'] = dict(old=OLD, pstar=PSTAR, pstar_thin=dict(PSTAR, spoon_over=dict(thickness=.001)))
VARIANTS['v_p'] = dict(pstar=PSTAR)
VARIANTS['s17'] = dict(ref_rp=RP, pstar=PSTAR, pstar_win=dict(PSTAR, lat_win=.035), pstar_n5=dict(PSTAR, nose_hold=5.), pstar_c10=dict(PSTAR, carry=-10.))
def ps(**kw):
    return dict(PSTAR, **kw)
VARIANTS['s18'] = dict(pstar=PSTAR, a30=ps(alpha=30.), a42=ps(alpha=42.), press3=ps(press=.003), press7=ps(press=.007, cap=.8), cap40=ps(cap=.4),
                       sp20=ps(speed=.02), sp50=ps(speed=.05), back35=ps(enter_back=.035), back65=ps(enter_back=.065),
                       n5=ps(nose_hold=5.), n15=ps(nose_hold=15.), w52=ps(wall_stop=52.), w68=ps(wall_stop=68.), hold1=ps(hold_s=1.),
                       c10=ps(carry=-10.), c30=ps(carry=-30.), win35=ps(lat_win=.035), jig=ps(jiggle=1.), aim=ps(aim='beans'))
VARIANTS['s19'] = dict(pstar=PSTAR, through=ps(through=True), through_slow=ps(through=True, speed=.02))
REAL = dict(land_alpha=55., desc_fast=.015, desc_slow=.005, move_base=True, entry_clear=.015, cap=.4)   # real_trace.py, Nov 29
VARIANTS['s21'] = dict(pstar=PSTAR, real=ps(**REAL), real_noentry=ps(**dict(REAL, entry_clear=None)), real_a45=ps(**dict(REAL, land_alpha=45.)))
VARIANTS["s21c"] = dict(pstar=PSTAR, real=ps(**REAL))
VARIANTS["s23"] = dict(real=ps(**REAL), robot=ps(**dict(REAL, back_slide=True, stall_s=1., tuck_rise=.02, press=.008, wrist=False)))
VARIANTS["s24"] = dict(robot_slow=ps(**dict(REAL, back_slide=True, stall_s=1.5, tuck_rise=.02, press=.008, wrist=False, speed=.015, back_v=.006, rim_stop=.015, exit_back=.02)))
VARIANTS["s25"] = dict(slow=VARIANTS["s24"]["robot_slow"], flatten=ps(**dict(REAL, back_slide=True, stall_s=1.5, tuck_rise=.02, press=.008, wrist=False, speed=.015, back_v=.006, rim_stop=.015, exit_back=.02, flatten=.04, alpha=20.)))
VARIANTS["s26"] = dict(flatten=VARIANTS["s25"]["flatten"], wristup=ps(**dict(REAL, back_slide=True, stall_s=1.5, press=.008, wrist=False, speed=.015, back_v=.006, rim_stop=.015, exit_back=.02, flatten=.04, alpha=20., wrist_up=35., up_rate=.004, land_centre=True, land_rim=.035)))   # Rohan Nov 29: hold the lip down through the beans, wrist up instead of the tuck
VARIANTS["s22"] = dict(real=ps(**REAL), real_back=ps(**dict(REAL, back_slide=True)))   # land mid-bowl, slide back to the near wall
VARIANTS["s20"] = dict(pstar=PSTAR, a42=ps(alpha=42.), a48=ps(alpha=48.), a42_win=ps(alpha=42., lat_win=.035), a42_back35=ps(alpha=42., enter_back=.035))
_SIMS = {}


def get_sim(n, spoon_over=None):
    from sim import FewBeanSim
    key = (n, json.dumps(spoon_over, sort_keys=True))
    if key not in _SIMS:
        _SIMS[key] = FewBeanSim(n, 0., 0., seed=0, render=False, spoon_over=spoon_over)
    return _SIMS[key]


def make_cases(classes, per_class, seed, beans=(5, 10, 20), err_scale=1.):
    import trace as T
    rng = np.random.default_rng(seed); out = []
    for c in classes:
        C = CLASSES[c]
        for k in range(per_class):
            az = float(rng.uniform(*C['az'])); az = az - 360 if az > 180 else az
            out.append(dict(cls=c, tilt=float(rng.uniform(*C['tilt'])), az=az, pool=C.get('pool'), beans=int(beans[k % len(beans)]),
                            seed=int(rng.integers(1e6)), err=[float(v*err_scale) for v in T.rand_err(rng)]))
    return out


def in_dish(sim):
    sp = sim.sc.spoon
    org, R = sim.spoon_pose()
    q = (sim.sc.bean_positions() - org) @ R
    r2 = ((q[:, 0] - sp.xc)/sp.a)**2 + (q[:, 1]/sp.b)**2
    return (r2 < 1.1) & (q[:, 2] > -sp.d*(1 - np.clip(r2, 0, 1)) + .001) & (q[:, 2] < .02)


def episode(job):
    import trace as T
    case, scoops, t0 = job['case'], job.get('scoops', 2), time.time()
    out = dict(tag=job.get('tag'), cls=case['cls'], beans=case['beans'], tilt=round(case['tilt'], 1), az=round(case['az']), caps=[], n0=0)
    try:
        o = dict(BASE, **job['opts']); spoon_over = o.pop('spoon_over', None)
        aim, jiggle, repool = o.pop('aim', 'pool'), o.pop('jiggle', 0.), o.pop('repool', False)
        rng = np.random.default_rng(case['seed'] + 17)
        sim = get_sim(case['beans'], spoon_over)
        T.place_then_tilt(case['beans'], case['tilt'], case['az'], case['seed'], pool=case.get('pool'), sim=sim, jiggle=jiggle)
        est = T.estimate(sim, case['tilt'], case['az'], case['err'])

        def inside():
            bp = sim.sc.bean_positions()
            return np.isfinite(sim.tb.inner_z(bp[:, :2])) & (bp[:, 2] < sim.tb.center[2] + .01)
        alive = inside(); out['n0'] = int(alive.sum())
        for k in range(scoops):
            if alive.sum() == 0:
                break
            tgt = None
            if aim == 'beans':                                       # coarse external-camera view of the beans: the densest group,
                B = sim.sc.bean_positions()[alive][:, :2]            # known only to ~2 cm (the same error as the bowl estimate, plus noise)
                nb = (np.linalg.norm(B[:, None] - B[None], axis=2) < .025).sum(1)
                grp = B[np.linalg.norm(B - B[np.argmax(nb)], axis=1) < .025]
                tgt = grp.mean(0) + np.array(case['err'][:2]) + rng.normal(0, .004, 2)
            bxy = None
            if o.get('entry_clear') is not None:                     # the beans as the camera sees them (SAM on the robot): truth + 3 mm noise
                bxy = sim.sc.bean_positions()[alive][:, :2] + rng.normal(0, .003, (int(alive.sum()), 2))
            r = T.Tracer(sim, est, _alive=alive.copy(), _target=tgt, _beans_xy=bxy, **o).run()
            got = in_dish(sim) & alive
            out['caps'].append(int(got.sum()))
            if k == 0:
                out.update(contact=bool(r.get('contact')), wall=bool(r.get('wall')), why=r.get('why', ''), gap=r.get('gap_med_mm'),
                           fate=r.get('fate_trace'), fate_end=r.get('fate_end'), near=r.get('near_pool'), nose=r.get('nose_down_end_deg'),
                           psi=r.get('psi_deg'), relands=r.get('relands'), touch=r.get('touch_cost'), perr=r.get('pitch_err_deg'), drag=r.get('drag_mm'),
                           lat=r.get('lat_corr_mm'), phi=r.get('phi_end_deg'), rise=r.get('rise_mm'), peak=r.get('peak_on_dish'),
                           at_wall=r.get('at_wall_on_dish'), held=r.get('after_hold_on_dish'), tuck=r.get('after_tuck_on_dish'), rock=r.get('after_rock_on_dish'))
            for i in np.nonzero(got)[0]:                             # eaten: out of the scene
                a, v = sim.sc.bean_qadr[i], sim.sc.bean_dofadr[i]
                sim.d.qpos[a:a+3] = [1.5 + .03*i, 1.5, .05]; sim.d.qvel[v:v+6] = 0
            alive &= ~got
            sim.m.actuator_forcerange[:] = sim.full_range
            sim.sc.set_arm(sim.park); sim.step_for(1.)
            if repool and k < scoops - 1:                            # the bowl arm tilts up and back down: the beans gather again
                T.pool_and_lower(sim, case['az'], case['tilt'], case.get('pool') or 30., jiggle)
            alive &= inside()
    except Exception as e:                                           # a batch must not die on one case
        out['why'] = f'{type(e).__name__}: {e}'
    out['t'] = round(time.time() - t0, 1)
    return out


def run_jobs(jobs, workers, log=None):
    import multiprocessing as mp
    res = []
    with mp.get_context('spawn').Pool(workers) as pool:
        for r in pool.imap_unordered(episode, jobs, chunksize=1):
            res.append(r)
            if log is not None:
                log.write(json.dumps(r) + '\n'); log.flush()
    return res


def score(rs):
    """Mean over episodes of (beans carried in all scoops) / (beans in the bowl)."""
    v = [sum(r['caps'])/r['n0'] for r in rs if r['n0'] > 0]
    return float(np.mean(v)) if v else 0.


def table(res, tags, classes):
    lines = [f"{'variant':<16}" + ''.join(f'{c:>11}' for c in classes) + '      all   scoop1   fate at the end of the trace (in/under/ahead/side/other)   bad']
    for t in tags:
        rs = [r for r in res if r['tag'] == t]
        row = f'{t:<16}'
        for c in classes:
            row += f"{100*score([r for r in rs if r['cls'] == c]):>10.0f}%"
        f = {k: sum((r.get('fate') or {}).get(k, 0) for r in rs) for k in ('inn', 'under', 'ahead', 'side', 'other')}
        s1 = np.mean([r['caps'][0]/r['n0'] for r in rs if r['caps'] and r['n0']]) if any(r['caps'] for r in rs) else 0.
        bad = sum(1 for r in rs if (not r.get('contact')) or not ((r.get('gap') or 99) < 8))
        row += f"  {100*score(rs):>5.0f}%  {100*s1:>5.0f}%   {f['inn']:>3}/{f['under']:>3}/{f['ahead']:>3}/{f['side']:>3}/{f['other']:>3}   {bad}/{len(rs)}"
        lines.append(row)
    return '\n'.join(lines)


# name, low, high, start
PARAMS = [('alpha', 22., 55., 35.), ('press', .001, .008, .005), ('cap', .25, 1., .6), ('speed', .015, .08, .03), ('speed2', .015, .25, .03),
          ('enter_back', .025, .06, .05), ('level', 0., 25., 15.), ('up_rate', .002, .05, .05), ('nreg', .05, .5, .3),
          ('dither_amp', 0., .006, 0.), ('lat_gain', .05, .4, .15), ('block', .002, .008, .004), ('turn', .4, 2.5, 1.2),
          ('lift1', .005, .04, .012), ('back', 0., .015, .006), ('past', .02, .07, .04)]


def to_opts(x, base):
    o = dict(base)
    for (n, lo, hi, _), v in zip(PARAMS, x):
        o[n] = float(lo + np.clip(v, 0, 1)*(hi - lo))
    return o


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('mode', choices=('screen', 'cem', 'eval'))
    ap.add_argument('--name', required=True)
    ap.add_argument('--variants', default='s1')
    ap.add_argument('--classes', default='far_low,far_high,near_high,near_low')
    ap.add_argument('--per-class', type=int, default=6)
    ap.add_argument('--scoops', type=int, default=2)
    ap.add_argument('--workers', type=int, default=10)
    ap.add_argument('--seed', type=int, default=1)
    ap.add_argument('--beans', default='5,10,20')
    ap.add_argument('--err-scale', type=float, default=1., help='camera error: 1 = up to 2 cm, 5 deg tilt, 15 deg direction, 8 mm height')
    ap.add_argument('--opts', default='{}')
    ap.add_argument('--base', default='{}')
    ap.add_argument('--hours', type=float, default=3.)
    ap.add_argument('--pop', type=int, default=20)
    ap.add_argument('--gen-cases', type=int, default=3, help='cases per class per generation')
    a = ap.parse_args()
    if a.name.startswith('s7'):
        a.beans = '1,2,3'                                            # the last few beans
    if a.name[:3] in ('s11', 's12', 's13', 's14', 's15'):
        a.beans = '1'
    OUT.mkdir(parents=True, exist_ok=True)
    classes = a.classes.split(',')
    txt = OUT/f'{a.name}.txt'
    t0 = time.time()
    with open(OUT/f'{a.name}.jsonl', 'a') as log:
        if a.mode in ('screen', 'eval'):
            V = VARIANTS[a.variants] if a.mode == 'screen' else {a.name: json.loads(a.opts)}
            cases = make_cases(classes, a.per_class, a.seed, tuple(int(v) for v in a.beans.split(',')), a.err_scale)
            jobs = [dict(tag=t, opts=o, case=c, scoops=a.scoops) for t, o in V.items() for c in cases]
            res = run_jobs(jobs, a.workers, log)
            txt.write_text(table(res, list(V), classes) + f'\n{len(jobs)} episodes, {a.scoops} scoops each, {time.time() - t0:.0f} s\nDONE\n')
            print(txt.read_text())
            return
        # ---- cross-entropy search over the controller's numbers, new random cases every generation (shared by the population)
        base = json.loads(a.base)
        lo, hi = np.array([p[1] for p in PARAMS]), np.array([p[2] for p in PARAMS])
        mu = (np.array([base.get(p[0], p[3]) for p in PARAMS]) - lo)/(hi - lo)
        sd = np.full(len(PARAMS), .22)
        rng = np.random.default_rng(a.seed); g = 0
        hist = open(OUT/f'{a.name}_gens.jsonl', 'a')
        while time.time() - t0 < a.hours*3600:
            X = np.clip(mu + sd*rng.normal(size=(a.pop, len(PARAMS))), 0, 1); X[0] = np.clip(mu, 0, 1)
            cases = make_cases(classes, a.gen_cases, int(rng.integers(1e9)))
            jobs = [dict(tag=i, opts=to_opts(X[i], base), case=c, scoops=a.scoops) for i in range(a.pop) for c in cases]
            res = run_jobs(jobs, a.workers)
            f = np.array([score([r for r in res if r['tag'] == i]) for i in range(a.pop)])
            el = np.argsort(-f)[:max(a.pop//4, 3)]
            mu = .5*mu + .5*X[el].mean(0); sd = np.maximum(.5*sd + .5*X[el].std(0), .04)
            rec = dict(gen=g, mean=float(f.mean()), best=float(f.max()), mu_score=float(f[0]), t=round(time.time() - t0),
                       opts={k: round(v, 4) for k, v in to_opts(mu, {}).items()}, sd=np.round(sd, 2).tolist())
            hist.write(json.dumps(rec) + '\n'); hist.flush()
            txt.write_text(f"gen {g}: population mean {100*f.mean():.0f}%, best {100*f.max():.0f}%, centre {100*f[0]:.0f}%  ({time.time() - t0:.0f} s)\n"
                           f"centre: {json.dumps(dict(base, **rec['opts']))}\n")
            g += 1
        final = dict(base, **{k: round(v, 4) for k, v in to_opts(mu, {}).items()})
        cases = make_cases(classes, 10, 4242)
        res = run_jobs([dict(tag='cem', opts=final, case=c, scoops=a.scoops) for c in cases] +
                       [dict(tag='start', opts=base, case=c, scoops=a.scoops) for c in cases], a.workers, log)
        txt.write_text(f'{g} generations\nfinal: {json.dumps(final)}\n' + table(res, ['start', 'cem'], classes) + '\nDONE\n')


if __name__ == '__main__':
    main()
