"""Gripper temperature watch while the bowl arm holds the wheel BETWEEN commands (grip_arm's own check only runs
during its moves). Every few s (shares the bus via BowlArmIO's lock): print jaw temp / load / jaw %; at >= --max C on
two reads in a row: stop the squeeze (jaw goal = its present position: no opening, no snap) and exit 2.
  python hold_watch.py [--max 60] [--every 3]     (run in tmux 'hwatch'; log /tmp/hold_watch.log)"""
import argparse, sys, time
from pathlib import Path
ROOT = Path(__import__('os').environ.get('FEEDING_ROOT', Path.home()/'feeding')); sys.path[:0] = [str(ROOT/'src')]
from feeding import bowl_arm as BA
ap = argparse.ArgumentParser(); ap.add_argument('--max', type=int, default=60); ap.add_argument('--every', type=float, default=3.)
a = ap.parse_args()
jm = BA.JointMap(); g = int(jm.ids[5]); hot = 0
while True:
    try:
        with BA.BowlArmIO(jm, write=True) as io:
            t, ld, pos, st = io._read(63, g, 1), io._read(60, g) & 1023, io._read(56, g), io._read(65, g, 1)
            hot = hot + 1 if t >= a.max else 0
            print(f'{time.strftime("%H:%M:%S")} jaw {t} C load {ld} pos {pos} status {st}', flush=True)
            if hot >= 2:
                io._write(42, g, pos)
                print(f'[hold_watch] {t} C >= {a.max}: squeeze stopped (goal = present {pos})', flush=True)
                sys.exit(2)
    except RuntimeError as e:
        print('read failed:', e, flush=True)
    time.sleep(a.every)
