#!/usr/bin/env python3
import time
import math
import os
from pathlib import Path
import numpy as np
import cv2
import pyrealsense2 as rs
import traceback
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D

from lerobot.robots.so_follower.so_follower import SO100Follower
from lerobot.robots.so_follower.config_so_follower import SO100FollowerConfig

CALIBRATION_PATH = Path(__file__).resolve().parents[1] / "config/calibration/T_base_cam.npy"

ROBOT_PORT = os.environ.get("SO100_PORT", "/dev/ttyACM0")
ROBOT_ID = "so100_main"

# ==========================================
# 1. 物理常量与精准零位补偿
# ==========================================
L1 = 0.1159         
L2 = 0.1350         
L3_GRIPPER = 0.18  # 夹爪长度
Z_BASE = 0.08       # 底座高度

LIFT_OFFSET = 14.0  # 大臂零位补偿
FLEX_OFFSET = 22.0  # 小臂零位补偿
WRIST_OFFSET = 0.0  # 手腕零位补偿

# ==========================================
# 2. 纯净的正逆运动学 (引入真实手腕角度)
# ==========================================
def get_pure_urdf_positions(pan_m, lift_m, flex_m, wrist_m):
    """FK：正向运动学"""
    th1_off = math.atan2(0.028, 0.11257) 
    th2_off = math.atan2(0.0052, 0.1349) + th1_off 
    
    pan_math = math.radians(-pan_m) 
    theta1 = math.radians(90 - lift_m + LIFT_OFFSET) - th1_off 
    theta2 = math.radians(-flex_m + 90 + FLEX_OFFSET) - th2_off 
    
    abs_forearm = theta1 + theta2 - math.pi
    wrist_math = math.radians(-wrist_m + WRIST_OFFSET)
    phi = abs_forearm + wrist_math  
    
    pts = [[0, 0, 0], [0, 0, Z_BASE]]
    r1 = L1 * math.cos(theta1)
    z1 = Z_BASE + L1 * math.sin(theta1)
    pts.append([r1, 0, z1]) 
    
    r2 = r1 + L2 * math.cos(abs_forearm)
    z2 = z1 + L2 * math.sin(abs_forearm)
    pts.append([r2, 0, z2])
    
    r3 = r2 + L3_GRIPPER * math.cos(phi)
    z3 = z2 + L3_GRIPPER * math.sin(phi)
    pts.append([r3, 0, z3])
    
    cos_p = math.cos(pan_math)
    sin_p = math.sin(pan_math)
    return [[r * cos_p, r * sin_p, z] for r, _, z in pts]

def get_wrist_fk_for_calib(pan_m, lift_m, flex_m):
    pts = get_pure_urdf_positions(pan_m, lift_m, flex_m, 0.0) 
    return np.array(pts[3]) 

def optimal_3link_ik(target_x, target_y, target_z, curr_lift, curr_flex, curr_wrist):
    """
    IK：逆运动学球面搜索算法（彻底修复了角度翻转 BUG）
    """
    th1_off = math.atan2(0.028, 0.11257) 
    th2_off = math.atan2(0.0052, 0.1349) + th1_off 
    
    pan_motor = -math.degrees(math.atan2(target_y, target_x))
    r_tcp = math.hypot(target_x, target_y)
    z_tcp = target_z
    
    best_cost = float('inf')
    best_angles = None
    
    for phi_deg in range(-90, 90, 2):
        phi = math.radians(phi_deg)
        
        r_w = r_tcp - L3_GRIPPER * math.cos(phi)
        z_w = z_tcp - L3_GRIPPER * math.sin(phi)
        z_rel = z_w - Z_BASE
        
        if z_w < 0.02: 
            continue
            
        dist = math.hypot(r_w, z_rel)
        if dist > (L1 + L2 - 0.001) or dist < abs(L1 - L2) + 0.001:
            continue
            
        cos_th2 = (L1**2 + L2**2 - dist**2) / (2 * L1 * L2)
        th2_geom = math.acos(max(-1.0, min(1.0, cos_th2)))
        cos_th1 = (dist**2 + L1**2 - L2**2) / (2 * dist * L1)
        th1_geom = math.acos(max(-1.0, min(1.0, cos_th1)))
        
        theta1 = math.atan2(z_rel, r_w) + th1_geom
        # 【修复 BUG 1】：数学上严格反推，这里就是 th2_geom，不能用 pi 去减！
        theta2 = th2_geom  
        
        lift_m = 90 + LIFT_OFFSET - math.degrees(theta1 + th1_off)
        flex_m = 90 + FLEX_OFFSET - math.degrees(theta2 + th2_off)
        
        abs_forearm = theta1 + theta2 - math.pi
        
        # 【修复 BUG 2】：严格对应 FK 里的 wrist_math = math.radians(-wrist_m + WRIST_OFFSET)
        wrist_m = WRIST_OFFSET - math.degrees(phi - abs_forearm)
        
        cost = abs(phi_deg + 30) * 2.0 + abs(lift_m - curr_lift) + abs(flex_m - curr_flex) + abs(wrist_m - curr_wrist) * 0.5
        
        if cost < best_cost:
            best_cost = cost
            best_angles = (pan_motor, lift_m, flex_m, wrist_m, phi_deg, z_w)
            
    if best_angles is None:
        raise ValueError("在整个球面上都找不到安全的落点 (可能超距或会撞击桌面)")
        
    return best_angles

# ==========================================
# 3. 核心算法工具与渲染器
# ==========================================
def umeyama_alignment(P_cam, P_robot):
    n = P_cam.shape[0]
    mean_cam, mean_robot = np.mean(P_cam, axis=0), np.mean(P_robot, axis=0)
    H = np.dot((P_cam - mean_cam).T, P_robot - mean_robot) / n
    U, S, Vt = np.linalg.svd(H)
    R = np.dot(Vt.T, U.T)
    if np.linalg.det(R) < 0:
        Vt[2, :] *= -1
        R = np.dot(Vt.T, U.T)
    T = np.eye(4)
    T[:3, :3] = R
    T[:3, 3] = mean_robot - np.dot(R, mean_cam)
    return T

class Robot3DVisualizer:
    def __init__(self):
        self.fig = plt.figure(figsize=(7, 7))
        self.ax = self.fig.add_subplot(111, projection='3d')
        self.canvas = self.fig.canvas
        self.azim = -135
        self.elev = 30

    def render(self, pan, lift, flex, wrist, target_3d=None):
        self.ax.clear()
        self.ax.quiver(0, 0, 0, 0.2, 0, 0, color='r', arrow_length_ratio=0.1)
        self.ax.quiver(0, 0, 0, 0, 0.2, 0, color='g', arrow_length_ratio=0.1)
        self.ax.quiver(0, 0, 0, 0, 0, 0.2, color='b', arrow_length_ratio=0.1)
        self.ax.text(0.2, 0, 0, "X (Front)", color='red')
        self.ax.text(0, 0.2, 0, "Y (Left)", color='green')
        self.ax.text(0, 0, 0.2, "Z (Up)", color='blue')
        
        pts = get_pure_urdf_positions(pan, lift, flex, wrist)
        xs, ys, zs = zip(*pts)
        
        self.ax.plot(xs, ys, zs, 'b-', linewidth=5)
        self.ax.scatter(xs[0], ys[0], zs[0], c='k', s=80, marker='s')
        self.ax.scatter(xs[1:-1], ys[1:-1], zs[1:-1], c='c', s=60)
        self.ax.scatter(xs[-1], ys[-1], zs[-1], c='r', s=100, marker='^', label='Gripper TCP')

        if target_3d is not None:
            tx, ty, tz = target_3d
            self.ax.scatter(tx, ty, tz, c='y', s=120, edgecolors='orange', label='Target')
            
            theta = np.linspace(0, 2*np.pi, 30)
            self.ax.plot(tx + L3_GRIPPER*np.cos(theta), ty + L3_GRIPPER*np.sin(theta), tz, color='green', alpha=0.3)
            self.ax.plot(tx + L3_GRIPPER*np.cos(theta), ty, tz + L3_GRIPPER*np.sin(theta), color='green', alpha=0.3)
            self.ax.plot(tx, ty + L3_GRIPPER*np.cos(theta), tz + L3_GRIPPER*np.sin(theta), color='green', alpha=0.3)
            
            # 红色虚线误差指示器（当执行完美时，它会缩为0并消失）
            self.ax.plot([xs[-1], tx], [ys[-1], ty], [zs[-1], tz], 'r--', alpha=0.8, linewidth=2)
            self.ax.text(tx, ty, tz + 0.05, f"({tx:.3f}, {ty:.3f}, {tz:.3f})", color='magenta', fontsize=10, weight='bold')

        self.ax.set_xlim([-0.4, 0.4]); self.ax.set_ylim([-0.4, 0.4]); self.ax.set_zlim([-0.1, 0.4])
        self.ax.view_init(elev=self.elev, azim=self.azim)
        self.fig.tight_layout()
        self.canvas.draw()
        return cv2.cvtColor(np.asarray(self.canvas.buffer_rgba()), cv2.COLOR_RGBA2BGR)

# ==========================================
# 4. 主程序
# ==========================================
def main():
    pipeline = rs.pipeline()
    config = rs.config()
    config.enable_stream(rs.stream.color, 640, 480, rs.format.bgr8, 30)
    config.enable_stream(rs.stream.depth, 640, 480, rs.format.z16, 30)
    profile = pipeline.start(config)
    align = rs.align(rs.stream.color)
    intrinsics = profile.get_stream(rs.stream.color).as_video_stream_profile().get_intrinsics()
    
    robot = SO100Follower(SO100FollowerConfig(port=ROBOT_PORT, id=ROBOT_ID))
    robot.connect() 
    
    visualizer = Robot3DVisualizer()
    
    cam_pts, robot_pts = [], []
    target_3d_base = None
    clicked_point = None
    T_cam2base = None
    
    print("\n" + "="*50)
    print("IK hand-eye calibration controls:")
    print("  Double-click the gripper/wrist point to record a point")
    print("  Move the arm between points using Q/A, W/S, and E/D")
    print("  Press C after at least 4 varied points to save T_base_cam.npy")
    print("  Press R to clear points and restart calibration")
    print("  Press ESC to exit")
    if CALIBRATION_PATH.exists():
        recalib = input("检测到已存在手眼标定文件。是否要重新标定？(y/n): ").strip().lower()
        if recalib in ['y', 'yes']:
            MODE = "CALIB"
        else:
            T_cam2base = np.load(CALIBRATION_PATH)
            MODE = "GRASP"
    else:
        MODE = "CALIB"
    print("="*50)

    def mouse_click(event, x, y, flags, param):
        nonlocal clicked_point
        if (MODE == "CALIB" and event == cv2.EVENT_LBUTTONDBLCLK) or (MODE == "GRASP" and event == cv2.EVENT_LBUTTONDOWN):
            clicked_point = (x, y)

    cv2.namedWindow("Camera View")
    cv2.setMouseCallback("Camera View", mouse_click)

    try:
        step = 3.0
        while True:
            frames = align.process(pipeline.wait_for_frames())
            if not frames.get_color_frame() or not frames.get_depth_frame(): continue
            
            img = np.asanyarray(frames.get_color_frame().get_data())
            depth_frame = frames.get_depth_frame()
            
            obs = robot.get_observation() 
            curr_pan = float(obs.get("shoulder_pan.pos", 0.0)) 
            curr_lift = float(obs.get("shoulder_lift.pos", 0.0)) 
            curr_flex = float(obs.get("elbow_flex.pos", 0.0)) 
            curr_wrist = float(obs.get("wrist_flex.pos", 0.0)) 

            if clicked_point:
                px, py = clicked_point
                clicked_point = None
                
                if MODE == "CALIB":
                    depths = [depth_frame.get_distance(px+dx, py+dy) for dy in range(-2, 3) for dx in range(-2, 3) 
                              if 0 <= py+dy < 480 and 0 <= px+dx < 640 and depth_frame.get_distance(px+dx, py+dy) > 0]
                    if depths:
                        dist = np.percentile(depths, 25)
                        cam_p = np.array(rs.rs2_deproject_pixel_to_point(intrinsics, [px, py], dist))
                        robot_p = get_wrist_fk_for_calib(curr_pan, curr_lift, curr_flex)
                        cam_pts.append(cam_p)
                        robot_pts.append(robot_p)
                        print(f"✅ 录入点 {len(cam_pts)}。")
                        
                elif MODE == "GRASP":
                    dist = depth_frame.get_distance(px, py)
                    if dist > 0:
                        cam_p = rs.rs2_deproject_pixel_to_point(intrinsics, [px, py], dist)
                        target_3d_base = (T_cam2base @ np.array([cam_p[0], cam_p[1], cam_p[2], 1.0]))[:3]
                        
                        tx, ty, tz = target_3d_base
                        print(f"\n🎯 接收抓取指令。Z轴高度: {tz:.3f} m")
                        
                        try:
                            # 调用完全修复的球面搜索算法
                            p_tgt, l_tgt, f_tgt, w_tgt, final_phi, final_zw = optimal_3link_ik(tx, ty, tz, curr_lift, curr_flex, curr_wrist)
                            print(f"✅ 执行抓取！手腕落点 Z_w={final_zw:.3f}, 夹爪倾角 Phi={final_phi}°")
                            
                            robot.send_action({
                                'shoulder_pan.pos': p_tgt, 'shoulder_lift.pos': l_tgt,
                                'elbow_flex.pos': f_tgt, 'wrist_flex.pos': w_tgt,
                                'wrist_roll.pos': 0.0, 'gripper.pos': 0.0
                            }) 
                        except ValueError as e:
                            print(f"❌ {e}")

            twin_img = visualizer.render(curr_pan, curr_lift, curr_flex, curr_wrist, target_3d_base)
            
            if target_3d_base is not None:
                ui_text = f"Target: X={target_3d_base[0]:.3f}, Y={target_3d_base[1]:.3f}, Z={target_3d_base[2]:.3f}"
                cv2.putText(img, ui_text, (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 0, 255), 2)

            if MODE == "CALIB":
                cv2.putText(img, f"CALIB MODE: {len(cam_pts)} pts (Press 'c' to solve)", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
            else:
                cv2.putText(img, "GRASP MODE: Click object to grasp", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
                if target_3d_base is not None:
                    P_cam_reproj = np.linalg.inv(T_cam2base) @ np.array([*target_3d_base, 1.0])
                    pix = rs.rs2_project_point_to_pixel(intrinsics, P_cam_reproj[:3])
                    cv2.circle(img, (int(pix[0]), int(pix[1])), 10, (0, 255, 255), 2)

            cv2.imshow("Camera View", img)
            cv2.imshow("Cognitive Space", twin_img)
            
            key = cv2.waitKey(30) & 0xFF
            if key == 27:
                break
            if key == ord('r'):
                MODE = "CALIB"
                cam_pts, robot_pts = [], []
                T_cam2base = None
                print("Restarted hand-eye calibration; recorded points cleared.")
                continue
            if key == ord('c') and MODE == "CALIB" and len(cam_pts) >= 4:
                T_cam2base = umeyama_alignment(np.array(cam_pts), np.array(robot_pts))
                np.save(CALIBRATION_PATH, T_cam2base)
                MODE = "GRASP"
                print("Saved hand-eye calibration to T_base_cam.npy")
                
            moved = False
            target_pos = {'shoulder_pan': curr_pan, 'shoulder_lift': curr_lift, 'elbow_flex': curr_flex, 'wrist_flex': curr_wrist}
            if key == ord('q'): target_pos['shoulder_pan'] -= step; moved = True
            elif key == ord('a'): target_pos['shoulder_pan'] += step; moved = True
            elif key == ord('w'): target_pos['shoulder_lift'] -= step; moved = True
            elif key == ord('s'): target_pos['shoulder_lift'] += step; moved = True
            elif key == ord('e'): target_pos['elbow_flex'] -= step; moved = True
            elif key == ord('d'): target_pos['elbow_flex'] += step; moved = True
            elif key == ord('r'): target_pos['wrist_flex'] -= step; moved = True
            elif key == ord('f'): target_pos['wrist_flex'] += step; moved = True
            
            if moved:
                robot.send_action({f"{k}.pos": v for k, v in target_pos.items()}) 
                
    finally:
        pipeline.stop()
        cv2.destroyAllWindows()
        robot.disconnect() 

if __name__ == "__main__":
    main()
