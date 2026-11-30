"""Where the claw REALLY is, from the ArUco tag on the gripper seen by both cameras, vs where the arm model puts it at
the measured joints.  python tag_check.py SNAP.npz [SNAP2.npz ...]   (snapshots with q stored)
Prints the tag centre (triangulated, bowl-arm frame), the same point in the gripper frame through the model (it is a
fixed point on the gripper, so it should not change from pose to pose: its spread IS the model/calibration error)."""
import json, sys
from pathlib import Path
import cv2, numpy as np
ROOT = Path.home()/'feeding'
sys.path[:0] = [str(ROOT/'src')]
from feeding import bowl_arm as BA, two_camera as tc
from cv2 import aruco

DICTS = ['DICT_4X4_50', 'DICT_4X4_250', 'DICT_5X5_50', 'DICT_5X5_250', 'DICT_6X6_50', 'DICT_6X6_250', 'DICT_APRILTAG_36h11',
         'DICT_ARUCO_ORIGINAL', 'DICT_7X7_50']


def find_tag(bgr, near_uv, scale=4, half=90):
    """Tag corners (4, 2) in full-image pixels near near_uv, or None. Searches an upscaled crop with every dictionary."""
    x0, y0 = max(int(near_uv[0]) - half, 0), max(int(near_uv[1]) - half, 0)
    crop = cv2.resize(bgr[y0:y0 + 2*half, x0:x0 + 2*half], None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    par = aruco.DetectorParameters(); par.adaptiveThreshWinSizeMin, par.adaptiveThreshWinSizeMax, par.adaptiveThreshWinSizeStep = 5, 75, 10
    par.cornerRefinementMethod = aruco.CORNER_REFINE_SUBPIX
    for n in DICTS:
        c, ids, _ = aruco.ArucoDetector(aruco.getPredefinedDictionary(getattr(aruco, n)), par).detectMarkers(gray)
        if ids is not None and len(ids):
            return c[0][0]/scale + [x0, y0], n, int(np.ravel(ids)[0])
    return None


def tag_point(z, jm, kin, cams):
    """(tag centre in the arm frame from the cameras, the same in the gripper frame through the model, gap m)."""
    q = z['q'].astype(float).copy(); q[:5] += np.deg2rad(jm.offsets)
    T = kin.T_base_gripper(q)
    guess = T[:3, 3] + T[:3, :3] @ np.array([-.075, 0, .0])
    uv = []
    for name, cam in zip(('realsense', 'zed'), cams):
        r = find_tag(z[f'{name}_bgr'], cam.project(guess)[0][0])
        if r is None:
            return None
        uv.append(r[0].mean(0))
    X, gap = tc.triangulate(cams[0], np.array([uv[0]]), cams[1], np.array([uv[1]]))
    return X[0], T[:3, :3].T @ (X[0] - T[:3, 3]), float(gap[0]), T


if __name__ == '__main__':
    jm = BA.JointMap(offsets_deg=np.array(json.loads((BA.CALIBRATION_DIR/'realsense_bowlarm.json').read_text())['bowl_arm_joint_offsets_deg']))
    kin = BA.arm_kinematics(None, table=False)
    cams = tc.load()
    for p in sys.argv[1:]:
        z = np.load(p)
        r = tag_point(z, jm, kin, cams)
        qd = np.round(np.degrees(z['q'][:5]) + jm.offsets, 1).tolist()
        if r is None:
            print(f'{Path(p).stem}: tag not found; q {qd}'); continue
        X, g, gap, T = r
        print(f'{Path(p).stem}: q {qd} tag (arm frame) {np.round(X*1e3).tolist()} mm, ray gap {gap*1e3:.1f} mm; in the gripper frame {np.round(g*1e3, 1).tolist()} mm')
