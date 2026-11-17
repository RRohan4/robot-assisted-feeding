#!/usr/bin/env python3
"""Clamp the spoon in the claw and hold it (torque stays on after the script exits).

  .venv/bin/python scripts/scoop_mount.py            # unfold to halfway, open, wait for the spoon, clamp, hold
  .venv/bin/python scripts/scoop_mount.py --release  # open the jaw (take the spoon), then fold to rest

Start with the arm folded at rest or at the halfway pose, WITHOUT the spoon. q / Esc in the preview stops.
"""
import argparse
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'src'))

from feeding.rekep.environment import ReKepSO101Env  # noqa: E402
from feeding.scoop.real import clamp_spoon  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--release', action='store_true')
    ap.add_argument('--home', action='store_true', help='spoon stays clamped: just raise the arm to the halfway pose')
    ap.add_argument('--reclamp', action='store_true', help='spoon already between the jaws: just squeeze fully')
    a = ap.parse_args()
    env = ReKepSO101Env(yaml.safe_load((ROOT/'src/feeding/rekep/configs/config.yaml').read_text())['env'], execute=True)
    try:
        if a.release:
            env.reset(unfold=False)
            input('Hold the spoon, then press Enter to open the jaw: ')
            env.open_gripper()
            input('Spoon removed? Press Enter to fold the arm to rest: ')
            env.fold_to_rest()
            return
        env.reset(unfold=not a.reclamp)            # rest (or wherever it stopped) -> halfway
        if a.home:
            clamp_spoon(env)
            print('At the halfway pose, spoon clamped; torque stays on.')
            return
        if not a.reclamp:
            env.open_gripper()
            input('Put the spoon handle between the jaws (dish up, pushed back as far as it goes), then press Enter: ')
        jaw = clamp_spoon(env)
        print(f'Clamped: jaw stopped {env.get_jaw()-jaw:.2f} rad short of fully closed '
              '(0 means it closed on nothing). Holding at the halfway pose; torque stays on.')
    finally:
        env.close()


if __name__ == '__main__':
    main()
