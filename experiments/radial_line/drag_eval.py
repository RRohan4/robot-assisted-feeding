"""Pickup check for the low-side directions from pool_line.py: the few-bean controller night.PSTAR (its trace IS the
radial outward drag, aimed sideways onto the pool from the wrist camera) at fixed low-side directions az (deg from the
radial line, 0 = far side), pooled at --pool then lowered to --tilt (+-2 deg).

    python experiments/radial_line/drag_eval.py --name d1 --az 0,45,90,-90 [--per-class 12] [--workers 10]
Writes outputs/few_beans/night/<name>.txt|jsonl (night.py's table: share of beans carried over --scoops scoops)."""
import argparse, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT/'experiments/few_beans'), str(ROOT/'src')]
import night


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--name', required=True)
    ap.add_argument('--az', default='0,45,90,-90')
    ap.add_argument('--tilt', type=float, default=12.)
    ap.add_argument('--pool', type=float, default=30.)
    ap.add_argument('--per-class', type=int, default=12)
    ap.add_argument('--scoops', type=int, default=3)
    ap.add_argument('--workers', type=int, default=10)
    ap.add_argument('--beans', default='3,5,10,20')
    ap.add_argument('--opts', default='')
    a, rest = ap.parse_known_args()
    classes = []
    for az in a.az.split(','):
        c = f'az{az}'
        night.CLASSES[c] = dict(az=(float(az) - 1e-3, float(az) + 1e-3), tilt=(a.tilt - 2, a.tilt + 2), pool=a.pool or None)
        classes.append(c)
    import json
    sys.argv = [sys.argv[0], 'eval', '--name', a.name, '--classes', ','.join(classes), '--per-class', str(a.per_class),
                '--scoops', str(a.scoops), '--workers', str(a.workers), '--beans', a.beans,
                '--opts', a.opts or json.dumps(night.PSTAR)] + rest
    night.main()


if __name__ == '__main__':
    main()
