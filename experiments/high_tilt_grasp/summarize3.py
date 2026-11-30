"""python summarize3.py outputs/high_tilt_grasp/TAG.jsonl [N]"""
import json, sys
rows = []
for l in open(sys.argv[1]):
    try: rows.append(json.loads(l))
    except Exception: pass
N = int(sys.argv[2]) if len(sys.argv) > 2 else 20
print(f'{len(rows)} placements')
fac = sorted({round(r['facing']) for r in rows}); sh = sorted({(r['dx'], r['dy']) for r in rows})
print('max exact tilt; rows = facing deg, cols = bowl shift (dx,dy) m')
print('facing ' + ''.join(f'{f"{dx:+.2f},{dy:+.2f}":>12}' for dx, dy in sh))
M = {(round(r['facing']), r['dx'], r['dy']): r['max_tilt'] for r in rows}
for f in fac:
    print(f'{f:>6} ' + ''.join(f'{M.get((f, dx, dy), float("nan")):>12.1f}' for dx, dy in sh))
G = [(r, s, gr) for r in rows for s, v in r['signs'].items() for gr in v['grasps']]
print('\nbest grasps:')
for r, s, gr in sorted(G, key=lambda t: -t[2]['max_tilt'])[:N]:
    print(f'az {r["az"]:5.0f} shift ({r["dx"]:+.2f},{r["dy"]:+.2f}) facing {r["facing"]:6.1f} bowl {r["bowl"][:2]} sign {s:>2}: '
          f'{gr["max_tilt"]:5.1f} deg  approach {gr["approach_from_down"]:5.1f} from down, axle err {gr["axle_err_deg"]}, '
          f'grasp q {gr["q"]} -> {gr["q_end"]}, roll {gr["roll_travel"]:+.0f}, jaw turn {gr["jaw_turn_end"]}')
