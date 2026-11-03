"""ReKep (Huang et al., 2024) on the SO-101, one file per ReKep stage; main.py runs them in order.

    ReKep file / stage                 ours
    keypoint_proposal.py  (1)          Molmo point + depth segmentation instead of SAM + DINOv2
    constraint_generation.py (2)       hand-written program in ReKep's format instead of GPT-4o
    subgoal_solver.py     (3)          ReKep's costs and weights, over joint angles (5-DoF arm)
    path_solver.py        (4)          ReKep's control-point path costs, over joint angles
    environment.py                     real SO-101 + external RealSense instead of OmniGibson
    main.py                            ReKep's stage loop, planned once per stage; tracked stages (the face
                                       when feeding) re-solve every control period, as ReKep does
    face_tracking.py                   ours: MediaPipe face + depth -> mouth/feed-point keypoints
    sim.py                             ours: synthetic object + scripted face for runs without hardware
    configs/config.yaml                every tunable number
"""
