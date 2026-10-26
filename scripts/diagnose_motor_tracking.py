#!/usr/bin/env python3
"""Small above-table tracking experiments; results stay outside runtime control."""
import _bootstrap
import argparse
from dataclasses import asdict
import json
from pathlib import Path
import time

import numpy as np
from feeding.paths import CALIBRATION_DIR, PROJECT_ROOT
from feeding.camera_calibration import make_camera
from feeding.hardware_pickup import PhysicalController
from feeding.pickup.adapters.lerobot_model import LeRobotKinematics
from feeding.pickup.adapters.so101_hardware import SO101Hardware
from feeding.pickup.geometry import TableGeometry
from feeding.pickup.interfaces import CameraCalibration
from feeding.pickup.optimizer import GraspSettings


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--p', type=int, choices=[16,24,32], help='Test this P on shoulder/elbow only; restores original gains afterward')
    parser.add_argument('--i', type=int, choices=[0,1], help='Test shoulder/elbow integral coefficient; restores it afterward')
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    load = lambda name: json.loads((CALIBRATION_DIR/name).read_text())
    c=load('wrist_hand_eye.json'); intr=c['intrinsics']; plane=load('table_plane.json')
    cal=CameraCalibration(np.array(intr['camera_matrix']),np.array(intr['distortion_coefficients']),
                         np.array(c['T_gripper_camera']),1280,720)
    table=TableGeometry(np.array(plane['normal']),plane['offset'],.014,
                        np.array(plane['workspace_min']),np.array(plane['workspace_max']))
    robot=SO101Hardware(make_camera('/dev/video0',1280,720),cal,'/dev/ttyACM0',c['robot']['id'],
                        c['robot']['model_joint_offsets_deg'],load('wrist_gripper_mapping.json'))
    model=LeRobotKinematics(table)
    source=PROJECT_ROOT/'outputs/hardware_pickup/20261025T195513Z/result.json'
    center=np.array(json.loads(source.read_text())['last_command_model_rad'])
    settings=GraspSettings(joint_speed=.08,joint_acceleration=.2,step_seconds=.05,
                          clearance=.005,joint_tolerance_rad=.1,settle_seconds=0.)
    report={'reference_result':str(source),'settings':asdict(settings),'samples':[],'summaries':[]}
    original_p=None
    original_i=None
    def persist():
        args.output.parent.mkdir(parents=True,exist_ok=True)
        args.output.write_text(json.dumps(report,indent=2)+'\n')
    try:
        robot.connect()
        bus=robot.reader.robot.bus
        for register in ['P_Coefficient','I_Coefficient','D_Coefficient','Torque_Limit','Present_Voltage','Present_Temperature','Goal_Velocity','Goal_Time','Acceleration','CW_Dead_Zone','CCW_Dead_Zone']:
            report[register]=bus.sync_read(register,normalize=False,num_retry=2)
        if not all(bus.sync_read('Torque_Enable',normalize=False).values()):
            raise ValueError('Experiment expects the stopped arm already torque-enabled')
        robot.enabled=True
        original_p=report['P_Coefficient']
        original_i=report['I_Coefficient']
        if args.p is not None:
            for name in ['shoulder_lift','elbow_flex']:
                bus.write('P_Coefficient',name,args.p,normalize=False,num_retry=2)
            report['tested_p']=bus.sync_read('P_Coefficient',normalize=False)
            if any(report['tested_p'][name] != args.p for name in ['shoulder_lift','elbow_flex']):
                raise ValueError('Requested test gain was not applied')
        if args.i is not None:
            for name in ['shoulder_lift','elbow_flex']:
                bus.write('I_Coefficient',name,args.i,normalize=False,num_retry=2)
            report['tested_i']=bus.sync_read('I_Coefficient',normalize=False)
            if any(report['tested_i'][name] != args.i for name in ['shoulder_lift','elbow_flex']):
                raise ValueError('Requested test integral gain was not applied')
        controller=PhysicalController(robot,None,model,table,None,settings)
        controller.stages=['TRACKING EXPERIMENT']
        targets=[('original_pregrasp',center.copy())]
        for joint, name in [(1,'shoulder'),(2,'elbow')]:
            for direction in [1,-1]:
                target=center.copy();target[joint]+=np.deg2rad(direction*3)
                targets.append((f'{name}_{direction:+d}_3deg',target))
        targets.append(('center_repeat',center.copy()))
        for label,target in targets:
            print('Moving slowly to',label,flush=True)
            controller._move(target)
            start=time.monotonic();samples=[]
            while time.monotonic()-start<8.:
                actual=robot.joint_positions()
                if np.max(np.abs(actual[:5]-target[:5])) > .1 or model.clearances(actual).min() < .005:
                    raise ValueError('Tracking experiment exceeded its error or clearance bound')
                record={'pose':label,'t':time.monotonic()-start,'goal_rad':target.tolist(),
                        'actual_rad':actual.tolist(),'error_deg':np.rad2deg(actual-target).tolist()}
                if len(samples)%20==0:
                    record['load_raw']=bus.sync_read('Present_Load',normalize=False)
                    record['voltage_raw']=bus.sync_read('Present_Voltage',normalize=False)
                    record['temperature_raw']=bus.sync_read('Present_Temperature',normalize=False)
                    record['internal_goal_raw']=bus.sync_read('Goal_Position_2',normalize=False)
                report['samples'].append(record);samples.append(record)
                robot.wait(.1)
            row={'pose':label}
            for begin,end in [(0.,.5),(.5,1.),(1.,2.),(2.,4.),(6.,8.)]:
                selected=[v['error_deg'] for v in samples if begin<=v['t']<end]
                if selected:row[f'{begin}-{end}s_mean_error_deg']=np.mean(selected,axis=0).tolist()
            actual=np.mean([v['actual_rad'] for v in samples if v['t']>=6],axis=0)
            T_goal=model.T_base_gripper(target);T_actual=model.T_base_gripper(actual)
            row['final_tool_error_mm']=((T_actual[:3,3]-T_goal[:3,3])*1000).tolist()
            report['summaries'].append(row);persist()
            print(json.dumps(row),flush=True)
        report['complete']=True
    except BaseException as error:
        report['error']=str(error)
        robot.stop()
        raise
    finally:
        if args.i is not None and original_i is not None:
            for name in ['shoulder_lift','elbow_flex']:
                robot.reader.robot.bus.write('I_Coefficient',name,original_i[name],normalize=False,num_retry=2)
            report['restored_i']=robot.reader.robot.bus.sync_read('I_Coefficient',normalize=False)
        if args.p is not None and original_p is not None:
            for name in ['shoulder_lift','elbow_flex']:
                robot.reader.robot.bus.write('P_Coefficient',name,original_p[name],normalize=False,num_retry=2)
            report['restored_p']=robot.reader.robot.bus.sync_read('P_Coefficient',normalize=False)
        persist();robot.close()
    print('SAVED',args.output,flush=True)


if __name__=='__main__':
    main()
