"""Gordon et al. (CoRL 2023) k=11 medoid actions -> our forward-scoop parameters.

Source: personalrobotics/corl23_towards_general_food_acquisition, data_original/kmedoids_centers_k_11.csv
(BSD-3), copied to config/gordon_kmedoids_centers_k_11.csv. Schema (scripts/extract_actions.py):
  Pre_Grasp_Initial_Utensil_Transform_Translation: utensil start, 10 cm back along the motion at contact,
      in the food frame (z up) -> entry tilt alpha = elevation of that offset
  Grasp_In_Food_Twist (approach frame, +x away from the utensil; angular in the forktip frame, z along the
      handle) * Grasp_Duration -> drag = |linear xy|, insert depth = -linear z, in-food pitch = |angular xy|,
      roll = |angular z|
  Extraction_Out_Of_Food_Twist * Extraction_Duration -> extraction pitch / roll
final_pitch = in-food + extraction pitch; pitch_timing = in-food share. Lateral motion and roll are dropped
(5-DoF forward scoop); medoids where they dominate are flagged rather than forced.
"""
import csv

import numpy as np

from ..pickup.adapters.mujoco_model import PROJECT_ROOT


def load_medoids(path=None):
    rows = list(csv.DictReader(open(path or PROJECT_ROOT/'config/gordon_kmedoids_centers_k_11.csv')))
    out = []
    for r in rows:
        f = {k: float(v) for k, v in r.items() if k}
        g = lambda name: f[name]
        tx, ty, tz = (g(f'Pre_Grasp_Initial_Utensil_Transform_Translation_{a}') for a in 'XYZ')
        Tg, Te = g('Grasp_Duration'), g('Extraction_Duration')
        lin = np.array([g(f'Grasp_In_Food_Twist_Linear_{a}') for a in 'XYZ'])*Tg
        ang = np.array([g(f'Grasp_In_Food_Twist_Angular_{a}') for a in 'XYZ'])*Tg
        ext = np.array([g(f'Extraction_Out_Of_Food_Twist_Angular_{a}') for a in 'XYZ'])*Te
        pitch_in, pitch_out = np.hypot(*ang[:2]), np.hypot(*ext[:2])
        roll = abs(ang[2]) + abs(ext[2])
        drag = np.hypot(*lin[:2])
        m = dict(id=int(g('Cluster ID')),
                 alpha_deg=float(np.degrees(np.arctan2(tz, np.hypot(tx, ty)))),
                 insert_depth=float(max(-lin[2], 0.)),
                 sweep_len=float(drag),
                 lateral_frac=float(abs(lin[1])/drag) if drag > 1e-6 else 0.,
                 pitch_timing=float(pitch_in/(pitch_in+pitch_out)) if pitch_in+pitch_out > 1e-9 else 0.,
                 final_pitch_deg=float(np.degrees(pitch_in+pitch_out)),
                 roll_deg=float(np.degrees(roll)))
        flags = []
        if m['roll_deg'] > m['final_pitch_deg']:
            flags.append('roll-dominant')
        if m['lateral_frac'] > .5:
            flags.append('mostly-lateral')
        if m['sweep_len'] < .005:
            flags.append('no-drag')
        m['flags'] = flags
        out.append(m)
    return out


def to_params(m, bounds, level=False):
    """Clip a medoid into the search bounds; level=True raises final pitch to at least the entry tilt (a fork
    need not end level; a spoon must, to hold beans)."""
    x = [m['alpha_deg'], m['insert_depth'], m['sweep_len'], m['pitch_timing'], m['final_pitch_deg']]
    if level:
        x[4] = max(x[4], x[0] + 5.)
    return [float(np.clip(v, lo, hi)) for v, (lo, hi) in zip(x, bounds)]
