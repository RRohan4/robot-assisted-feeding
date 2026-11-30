"""python summarize2.py outputs/high_tilt_grasp/TAG.jsonl"""
import json, sys
rows = []
for l in open(sys.argv[1]):
    try: rows.append(json.loads(l))
    except Exception: pass
print(f'{len(rows)} placements')
for r in sorted(rows, key=lambda r: (r['dx'], r['dy'], r['facing'])):
    s = ' | '.join(f'sign {k:>2}: {v["max_tilt"] if v["max_tilt"] is not None else "-":>5} '
                   + (f'grasp appr {v["grasp"]["approach_from_down"]:5.1f} q {v["grasp"]["q"]} roll travel {v["wrist_roll_travel_deg"]:+.0f}' if v.get('grasp') else '')
                   for k, v in r['signs'].items())
    print(f'shift ({r["dx"]:+.2f},{r["dy"]:+.2f}) bowl {r["bowl"][:2]} facing {r["facing"]:6.1f}: max {r["max_tilt"]:5.1f}  {s}')
