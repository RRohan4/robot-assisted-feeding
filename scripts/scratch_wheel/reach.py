import sys, numpy as np; sys.path.insert(0, "src")
from feeding import bowl_arm as BA
from scipy.spatial.transform import Rotation
base = BA.load_base(); T = np.asarray(base["T"]); jm = BA.JointMap(offsets_deg=base["offsets_deg"])
kin0 = BA.arm_kinematics(None, table=False); lim = jm.limits(kin0.joint_limits_rad)
ax = np.array([-.989, .149, 0.]); ax /= np.linalg.norm(ax)
down = T[:3, :3].T @ [0, 0, -1.]
jaw = float(np.clip(jm.jaw_pct_to_rad(75), *lim[5]))
w0 = np.array([.414, .128, .018])
print("base xy", np.round(T[:2, 3], 3).tolist(), "pan limits deg", np.round(np.degrees(lim[0]), 0).tolist())
res = []
for dx in (-.04, 0, .04, .08):
    for dy in (-.12, -.08, -.04, 0):
        w = w0 + [dx, dy, 0]
        best = None
        for sign in (1, -1):
            z = T[:3, :3].T @ (sign*ax)
            for lean in np.deg2rad([0, 15, -15, 30, -30]):
                x = Rotation.from_rotvec(z*lean).as_matrix() @ down; y = np.cross(z, x); R = np.c_[x, y, z]
                tcp = np.array([-.011, 0., -.0195 + .002 + .018])
                kin = BA.TCPKinematics(BA.arm_kinematics(None, table=False), tcp); kin.joint_limits_rad = lim
                p = BA.to_arm(T, w + [0, 0, .032])[0]
                for seed in (np.r_[0, -.3, .5, 1.2, 0], np.r_[1., -.3, .5, 1.2, 0], np.r_[-1., -.3, .5, 1.2, 0]):
                    q, pe, ae = BA.ik_pose(kin, seed, p, R, lim, jaw)
                    qp, pe2, ae2 = BA.ik_pose(kin, q, p + .04*(-down), R, lim, jaw)
                    m = np.degrees(np.min(np.c_[q - lim[:5, 0], lim[:5, 1] - q]))
                    sc = max(pe, pe2)*1e3 + max(ae, ae2)*.3 - min(m, 10)*.2
                    if best is None or sc < best[0]:
                        best = (sc, pe, ae, pe2, m, np.degrees(q))
        res.append((dx, dy, best))
        print(f"move wheel by dx {dx*100:+.0f} cm, dy {dy*100:+.0f} cm: grasp IK {best[1]*1e3:.1f} mm/{best[2]:.0f} deg, hover {best[3]*1e3:.1f} mm, "
              f"joint-limit margin {best[4]:.0f} deg, q {np.round(best[5], 0).tolist()}", flush=True)
