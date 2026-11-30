"""Re-solve a bowl-arm dual-camera run with the clicked point = the MODEL's fixed-jaw tip, not the spoon-arm TIP_OFFSET.
   python resolve_tip.py <dual_camera_calib args...>     e.g. --solve RUN --sigma-depth-zed inf [--no-save]"""
import sys, numpy as np
from pathlib import Path
ROOT = Path(__import__('os').environ.get('FEEDING_ROOT', Path.home()/'feeding')); sys.path[:0] = [str(ROOT/s) for s in ('src', 'experiments')]
from feeding import bowl_arm as BA, bowl_arm_calib as BC, camera_calib as cc
TIP = np.array([.005, .0002, -.021])      # end of the fixed finger (fixed_jaw_box3 / sph_tip1), gripper frame
BA.TIP_OFFSET[:] = TIP; cc.TIP_OFFSET_GRIPPERFRAME_M[:] = TIP
BA.tip_position.__defaults__ = (BA.TIP_OFFSET,)
BC.tips_for.__defaults__ = (np.zeros(5), BA.TIP_OFFSET)
import dual_camera_calib as D
sys.argv = ['dual_camera_calib.py'] + sys.argv[1:]
D.main()
