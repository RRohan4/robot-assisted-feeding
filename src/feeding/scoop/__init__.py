"""Simulated spoon scooping of dry beans from the scanned bowl (v1: deterministic, no learned parts).

bowl.py        scanned bowl profile -> z_inner(rho), wall radius, static collision boxes
scene.py       MuJoCo scene: SO-101 + rigid spoon + bowl + beans + depth camera; bean settling
perception.py  depth + segmentation render -> bean depth map -> entry selection
solver.py      per-waypoint SLSQP IK over the 5 arm joints (warm-started)
controller.py  scoop phases (insert, drag, lift, hold), execution, scoring
gordon.py      Gordon et al. (CoRL 2023) k=11 medoid actions mapped to our scoop parameters
"""
