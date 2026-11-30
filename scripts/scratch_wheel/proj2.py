import sys, json, numpy as np, cv2; sys.path.insert(0, "src")
from feeding import bowl_arm as BA
cal = json.load(open("config/calibration/external_camera.json")); Tc = np.array(cal["T_base_camera"]); K = np.array(cal["intrinsics"])
base = BA.load_base(); T = np.asarray(base["T"]); jm = BA.JointMap(offsets_deg=base["offsets_deg"])
with BA.BowlArmIO(jm) as r: q = r.q()
kin = BA.arm_kinematics(None, table=False)
kin._update(q)
def px(p):
    c = np.linalg.inv(Tc) @ np.r_[p, 1]; return int(K[0, 0]*c[0]/c[2] + K[0, 2]), int(K[1, 1]*c[1]/c[2] + K[1, 2])
img = cv2.imread("outputs/cfg_probe/jaw15_full.jpg")
for j, col in (("fixed", (0, 255, 0)), ("moving", (255, 0, 255))):
    for i in (1, 2, 3):
        p = BA.to_spoon(T, kin._data.geom_xpos[kin.model.geom(f"{j}_jaw_sph_tip{i}").id][None])[0]
        cv2.circle(img, px(p), 3, col, -1)
    print(j, np.round(p, 3).tolist(), px(p))
tip = BA.to_spoon(T, BA.tip_position(kin, q))[0]; cv2.circle(img, px(tip), 5, (0, 255, 255), 1); print("tip", px(tip))
c = img[200:310, 380:520]; cv2.imwrite("outputs/cfg_probe/proj2.jpg", cv2.resize(c, None, fx=5, fy=5, interpolation=cv2.INTER_NEAREST))
