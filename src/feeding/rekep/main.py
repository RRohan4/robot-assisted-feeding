"""ReKep pipeline on the SO-101, organised like ReKep's main.py.

perform_task(instruction)
    env.reset()                        home the arm (unfold from rest)
    env.get_cam_obs()                  RGB-D from the calibrated external camera
    1 keypoint_proposer.get_keypoints  Molmo point + depth segmentation  (ReKep: SAM + DINOv2)
    2 constraint_generator.generate    ReKep-format program              (ReKep: GPT-4o)
    _execute(program)
        for each stage:
            _update_stage              grasp/release flags, open gripper for grasps, movable keypoints
            tracked stages (feeding):  _execute_tracked_stage, ReKep's closed loop: re-observe the face,
                                       re-solve the sub-goal warm, stream a step towards it, repeat
            otherwise:
            3 _get_next_subgoal        subgoal_solver.solve (+ back-off above the object for grasps)
            4 _get_next_path           path_solver.solve
            env.execute_path
            _execute_grasp_action      descend and close (grasp stages)
            _execute_release_action    open (release stages)
    env.fold_to_rest()                 ours: return to rest (feeding: after holding at the mouth, then opening)


Run: python scripts/rekep_pickup.py --object "purple block" [--execute]
     python scripts/rekep_pickup.py --task feed --object breadstick [--execute | --sim]
"""
import argparse
import json
import threading
import time
from types import SimpleNamespace

import numpy as np

from ..paths import PROJECT_ROOT
from .constraint_generation import ConstraintGenerator
from .environment import ReKepSO101Env
from .face_tracking import default_face_shape, feed_keypoints
from .keypoint_proposal import KeypointProposer
from .path_solver import PathSolver
from .subgoal_solver import SubgoalSolver
from .utils import food_clearance, get_config, load_functions_from_txt, transform_keypoints


class TrackedSolver:
    """ReKep's re-planning for a tracked stage: on the newest snapshot (keypoints, joints), solve the sub-goal
    (warm-started from the previous one), then the path from the snapshot's joints to it (SLSQP from the
    straight line, dual_annealing if that collides; the stage's path constraints along it), and publish both; repeat for as long as it runs.
    On hardware it runs in a background thread with its own MuJoCo data, so the control loop follows the
    newest path without waiting; in dry runs it solves inline, at most once per feeding control_period of sim
    time, so runs are repeatable."""

    def __init__(self, main, fns, threaded):
        self.main, self.fns, self.threaded = main, fns, threaded
        env = SimpleNamespace(kinematics=main.env.kinematics.fork() if threaded else main.env.kinematics,
                              reset_joints=main.env.reset_joints)
        config = main.config['subgoal_solver']
        self.solver = SubgoalSolver({**config, 'minimizer_options': config['tracked_minimizer_options']}, env)
        config = main.config['path_solver']
        self.path_solver = PathSolver({**config, 'minimizer_options': config['tracked_minimizer_options'],
                                       'interpolate_step_rad': config['tracked_interpolate_step_rad']}, env)
        self.lock, self.stopped = threading.Lock(), threading.Event()
        self.snapshot, self.result, self.count, self.restarted_at, self.generation = None, None, 0, 0, 0
        self.guess, self.solved_at, self.times = None, -np.inf, []

    def start(self):
        if self.threaded:
            self.thread = threading.Thread(target=self._run, daemon=True)
            self.thread.start()
        return self

    def stop(self):
        self.stopped.set()
        if self.threaded:
            self.thread.join()

    def submit(self, keypoints, joints, jaw):
        with self.lock:
            self.snapshot = (keypoints.copy(), joints.copy(), jaw)
        if not self.threaded and self.main.env.now()-self.solved_at >= self.main.config['feeding']['control_period']:
            self.solved_at = self.main.env.now()
            self._solve_once()

    def latest(self):
        """(sequence number, sub-goal, path from the snapshot's joints to it, debug) of the newest solve, or
        None. The path is None when it would collide."""
        with self.lock:
            return self.result

    def restart(self):
        """Next solve from scratch (the warm solution has stopped short of the target)."""
        with self.lock:
            self.guess, self.restarted_at, self.generation = None, self.count, self.generation+1
            if self.main.stage == self.main.program_info['tracked_stages'][0]:
                self.main.feed_goal = None

    def seen_since_restart(self, seen):
        return seen > self.restarted_at

    def rate(self):
        recent = [t for t in self.times if time.monotonic()-t < 2.]
        return len(recent)/2.

    def _run(self):
        while not self.stopped.is_set():
            if self.snapshot is None:
                time.sleep(.005)
                continue
            try:
                self._solve_once()
            except Exception as error:  # surfaces as a failed solve; the control loop keeps holding
                print(f'tracked solve failed: {error!r}', flush=True)
                time.sleep(.05)

    def _solve_once(self):
        with self.lock:
            keypoints, joints, jaw = self.snapshot
            guess, generation, feed_guess = self.guess, self.generation, self.main.feed_goal
        solution, feed, debug = self.main._solve_tracked(self.solver, self.fns, keypoints, joints, jaw, guess,
                                                         feed_guess)
        path = None
        if debug['min_clearance'] >= 0:
            dense, path_debug = self.path_solver.solve(joints, solution, jaw, keypoints, self.main.keypoint_movable_mask,
                                                       self.fns['path'])  # from scratch if the warm path collides
            self.main._record(f'stage {self.main.stage} tracked path', path_debug, quiet=True)
            if path_debug['min_clearance'] >= 0:
                path = np.vstack([joints, dense])
        with self.lock:
            if generation != self.generation:  # restarted meanwhile: this warm solution is stale
                return
            self.count += 1
            self.guess = solution
            self.main.feed_goal = feed
            self.result = (self.count, solution, path, debug)
            self.times = [t for t in self.times if time.monotonic()-t < 2.] + [time.monotonic()]


class Main:
    def __init__(self, execute=False, config_path=None, sim=False, sim_face=None, wrist_camera=None):
        self.config = get_config(config_path)
        np.random.seed(self.config['main']['seed'])
        self.sim, self.sim_face, self.wrist_camera = sim, sim_face or {}, wrist_camera
        self.keypoint_proposer = KeypointProposer(self.config['keypoint_proposer'])
        self.constraint_generator = ConstraintGenerator(self.config['constraint_generator'])
        self.env = ReKepSO101Env(self.config['env'], execute, hardware=not sim)
        self.face_tracker = None
        self.face_shape = default_face_shape()  # until a face is fitted (and in dry runs)
        self.subgoal_solver = SubgoalSolver(self.config['subgoal_solver'], self.env)
        self.path_solver = PathSolver(self.config['path_solver'], self.env)
        self.debug_log = []

    def perform_task(self, instruction, object_name, rekep_program_dir=None, task='pickup'):
        run_dir = PROJECT_ROOT/self.config['main']['output_root']/time.strftime('%Y%m%dT%H%M%SZ', time.gmtime())
        run_dir.mkdir(parents=True)
        self.run_dir = run_dir
        try:
            self.env.reset()
            if self.sim:
                from .sim import object_scene
                keypoints, scene = object_scene(inset=self.config['keypoint_proposer']['end_grasp_inset'])
                projected_img = np.zeros((480, 640, 3), np.uint8)
            else:
                cam_obs = self.env.get_cam_obs()
                keypoints, projected_img, scene = self.keypoint_proposer.get_keypoints(cam_obs, [object_name],
                                                                                         run_dir)
            self.env.set_planning_scene(scene)
            (run_dir/'scene.json').write_text(json.dumps({k: getattr(scene, k) for k in (
                'surface_normal', 'surface_offset', 'object_width', 'object_height')}, default=lambda a: a.tolist())+'\n')
            print(f'Keypoints (m): {np.round(keypoints, 3).tolist()} | object {1000*scene.object_width:.0f} mm wide, '
                  f'{1000*scene.object_height:.0f} mm tall | marked image: {run_dir/"query_img.png"}', flush=True)
            object_keypoints = [0, 1, 2, 4, 5]  # on the object (3 is the surface under it)
            if task == 'feed':  # the camera is free now that the scene is observed: start tracking the face
                self._start_face_tracking()
                keypoints = np.vstack([keypoints, np.full((3, 3), np.nan)])  # 6-8: set once the face is seen
            if rekep_program_dir is None:
                metadata = {'instruction': instruction, 'init_keypoint_positions': keypoints,
                            'num_keypoints': len(keypoints), 'object_axis_keypoints': [1, 2],
                            'object_keypoints': object_keypoints}
                rekep_program_dir = self.constraint_generator.generate(projected_img, instruction, object_name,
                                                                       metadata, run_dir, task)
            self._execute(rekep_program_dir, keypoints)
        except BaseException:
            self.env.stop()
            raise
        finally:
            if self.face_tracker is not None:
                self.face_tracker.stop()
            (run_dir/'debug_log.json').write_text(json.dumps(self.debug_log, indent=1, default=float)+'\n')
            self.env.close()

    def _start_face_tracking(self):
        """Start the tracker; the face is only needed once the feed stage begins (_wait_for_face)."""
        c = self.config['feeding']
        if self.sim:
            from .sim import SimFaceTracker
            self.face_tracker = SimFaceTracker(self.env.now,
                                               **self.sim_face)
        else:
            from .face_tracking import FaceTracker
            wrist = None
            if self.wrist_camera is not None:
                from ..mouth_tracking import WristCamera
                from ..paths import CALIBRATION_DIR, WRIST_CALIBRATION
                T_gripper_camera = np.array(json.loads(
                    (CALIBRATION_DIR/'wrist_hand_eye.json').read_text())['T_gripper_camera'])
                wrist = (WristCamera(self.wrist_camera, WRIST_CALIBRATION, 'ccw'), T_gripper_camera,
                         self.env.get_commanded_ee_pose)
            self.face_tracker = FaceTracker(c, self.config['env']['camera'], self.env.intrinsics,
                                            self.env.T_base_camera, wrist).start()

    def _show_feed_view(self, status, keypoints=None):
        """Live external-camera view while feeding: mouth (red), feed point (green), food tip (blue).
        q/Esc stops (the arm holds)."""
        rgb = getattr(self.face_tracker, 'last_rgb', None)
        if rgb is None:  # sim
            return
        import cv2
        from ..external_camera import project
        image = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
        keypoints = self.env.get_keypoint_positions() if keypoints is None else keypoints
        for index, colour in ((6, (0, 0, 255)), (7, (0, 255, 0)), (2, (255, 0, 0))):
            if np.all(np.isfinite(keypoints[index])):
                (uv,), (depth,) = project(self.env.T_base_camera, self.env.intrinsics, keypoints[index])
                if depth > 0:
                    cv2.circle(image, tuple(np.round(uv).astype(int)), 6, colour, -1)
        cv2.putText(image, f'stage {self.stage}: {status} | q stops', (10, 25), cv2.FONT_HERSHEY_SIMPLEX, .6,
                    (0, 0, 255), 2)
        cv2.imshow('Feeding', image)
        if cv2.waitKey(1) & 0xff in (ord('q'), 27):
            raise KeyboardInterrupt('Stopped from the feeding window')

    def _solve_tracked(self, solver, fns, keypoints, current, jaw, guess, feed_guess):
        """One tracked sub-goal solve from arm joints `current` (keypoints measured there); returns the
        solution, the feed pose and the debug dict. Before the last tracked stage (the line-up), solve the
        last stage's pose (the feed pose) first and back off from it, as the grasp back-off does: the line-up
        then lies in the same arm configuration as the feed pose, so the straight-in approach can reach it.
        Warm SLSQP from the guess; from scratch when there is none or the warm result is off by more than
        unlock_slack."""
        mask, slack = self.keypoint_movable_mask, self.config['feeding']['unlock_slack']
        def solve(start, kp, stage_fns, g):
            for from_scratch in ((True,) if g is None else (False, True)):
                solution, debug = solver.solve(start, jaw, kp, mask, stage_fns['subgoal'], stage_fns['path'],
                                               False, None, from_scratch, g)
                if debug['min_clearance'] >= 0 and max(debug['subgoal_violation'], default=0.) <= slack:
                    break
            return solution, debug
        last = self.program_info['tracked_stages'][-1]
        if self.stage == last:
            solution, debug = solve(current, keypoints, fns, guess if guess is not None else feed_guess)
            feed = solution
        else:
            feed, debug = solve(current, keypoints, self.constraint_fns[last], feed_guess)
            self._record(f'stage {self.stage} feed pose', debug, quiet=True)
            kinematics = solver.env.kinematics
            T_now = kinematics.T_base_gripper(np.r_[current, jaw])
            T_feed = kinematics.T_base_gripper(np.r_[feed, jaw])
            at_feed = transform_keypoints(T_feed @ np.linalg.inv(T_now), keypoints, mask)
            solution, debug = solve(feed, at_feed, fns, feed)
        self._record(f'stage {self.stage} tracked subgoal', debug, quiet=True)
        return solution, feed, debug

    def _set_face_keypoints(self, face):
        """Keypoints 6-8 (runs from before the line-up stage have only 6 and 7)."""
        n = len(self.env.keypoints)-6
        self.env.set_keypoints([6, 7, 8][:n], feed_keypoints(face, self.config['feeding'])[:n])
        if face.shape is not None:
            self.face_shape = face.shape

    def _wait_for_face(self):
        """Hold still (food lifted) until a face is seen; face_wait null waits for ever."""
        c = self.config['feeding']
        start = self.env.now()
        print(f'stage {self.stage}: waiting for a face', flush=True)
        while (face := self.face_tracker.latest()) is None or self.env.now()-face.time > c['lost_timeout']:
            if c['face_wait'] is not None and self.env.now()-start > c['face_wait']:
                raise ValueError('No face seen: sit in front of the external camera')
            self._show_feed_view('waiting for a face')
            self.env.hold(.1)
        print(f'Face: mouth at {np.round(face.mouth, 3).tolist()} m, facing {np.round(face.normal, 2).tolist()}, '
              f'eyes {1000*face.eye_distance:.0f} mm apart ({face.source})', flush=True)
        self._set_face_keypoints(face)

    def resume(self, run_dir, stage=None):
        """Continue a run from `stage` (default: its first tracked stage) with the object still held: the
        keypoints, scene and grasp come from run_dir instead of perceiving and grasping again; the program is
        rewritten from the current template and config."""
        from .keypoint_proposal import Scene
        self.run_dir = run_dir
        try:
            self.env.reset(unfold=False)
            self.constraint_generator.regenerate(run_dir)  # the current program, not the one saved with the run
            info = json.loads((run_dir/'metadata.json').read_text())
            scene = json.loads((run_dir/'scene.json').read_text())
            self.env.set_planning_scene(Scene(np.array(scene['surface_normal']), scene['surface_offset'],
                                              scene['object_width'], scene['object_height'], []))
            if 'feeding' in info['instruction'] or info.get('tracked_stages'):
                self._start_face_tracking()
            stage = stage or info['tracked_stages'][0]
            grasp = {int(i): np.array(o) for i, o in json.loads((run_dir/'grasp.json').read_text()).items()}
            self._execute(run_dir, np.array(info['init_keypoint_positions'], float), first_stage=stage, held=grasp)
        except BaseException:
            self.env.stop()
            raise
        finally:
            if self.face_tracker is not None:
                self.face_tracker.stop()
            (run_dir/f'debug_log_resume_{time.strftime("%H%M%S")}.json').write_text(
                json.dumps(self.debug_log, indent=1, default=float)+'\n')
            self.env.close()

    def reset_to_rest(self, lift=.06):
        """Recovery from anywhere, even with the gripper on the table: lift straight up first (opening the
        jaw there could drive it into the table), rise to halfway, open, then fold to rest. Already folded:
        only release torque. Nearly folded (within near_rest_deg): fold straight in, jaw unchanged."""
        try:
            self.env.reset(unfold=False)
            q, jaw = self.env.get_arm_joint_positions(), self.env.get_command_jaw()
            if self.env.at_rest():  # already folded: nothing to move, only release torque
                print('Already at rest: torque off', flush=True)
                self.env.release()
                return
            if self.env.at_rest(self.config['env']['near_rest_deg']):  # partly folded: in self-contact in the
                print('Nearly at rest: folding in, torque off', flush=True)  # model, so no lift; fold the rest of the way
                self.env.fold_in()
                return
            if self.env.get_ee_pose()[2, 3] < self.env.table_z + .08:  # near the table: lift clear first
                above = self.env.get_ee_pose()[:3, 3] + np.array([0, 0, lift])
                raised, debug = self.subgoal_solver.solve(q, jaw, np.zeros((1, 3)), np.zeros(1, bool),
                                                          [lambda ee, kp: np.linalg.norm(ee-above)], [], False)
                self._record('reset lift', debug)
                self.env.execute_path(raised[None], self.config['env']['contact_speed'], jaw)
            self.env.fold_to_rest(open_at_halfway=True, speed=self.config['env']['fold_speed'])
        except BaseException:
            self.env.stop()
            raise
        finally:
            self.env.close()

    def _execute(self, rekep_program_dir, keypoints, first_stage=1, held=None):
        self.program_info = json.loads((rekep_program_dir/'metadata.json').read_text())
        grasp_cost = lambda i: 0. if i in self.env.grasp_offsets else 1.
        g = self.config['constraint_generator']
        clearance = lambda kp, *_: food_clearance(kp, self.face_shape, g['face_plane_softness'], g['clearance_softness'])
        self.constraint_fns = {stage: {kind: load_functions_from_txt(
            (rekep_program_dir/f'stage{stage}_{kind}_constraints.txt').read_text(), grasp_cost, clearance)
            for kind in ('subgoal', 'path')} for stage in range(1, self.program_info['num_stages']+1)}
        self.env.register_keypoints(keypoints)
        if held:  # resuming with the object already in the gripper: keep squeezing it
            self.env.grasp_offsets.update(held)
            self.env._jaw_to(self.config['env']['closed_jaw'], allow_stall=True)
        for stage in range(first_stage, self.program_info['num_stages']+1):
            self._update_stage(stage)
            if stage in self.program_info.get('tracked_stages', []):
                self._execute_tracked_stage()
                continue
            next_subgoal = self._get_next_subgoal(from_scratch=True)
            next_path = self._get_next_path(next_subgoal)
            self.env.execute_path(next_path, self.config['env']['travel_speed'], self.env.get_command_jaw())
            if self.is_grasp_stage:
                self._execute_grasp_action()
            if self.is_release_stage:
                self._execute_release_action()
        print('All stages done' + ('' if self.env.execute else ' (dry run: planned only, nothing moved)'), flush=True)
        if self.program_info.get('tracked_stages'):  # feeding: held at the mouth already; drop the food and fold
            print('Opening and folding to rest', flush=True)
            self.env.open_gripper()
        self.env.fold_to_rest()

    def _execute_tracked_stage(self):
        """ReKep's closed loop for keypoints that move on their own (the face). A TrackedSolver re-plans in the
        background as ReKep does each cycle: sub-goal (warm-started), then the path to it with the stage's path
        constraints optimized along it. A control loop at 1/step_seconds reads the joints and the face, moves
        keypoints 6-8 and follows the newest path; it never waits for the optimizer and only checks
        collisions itself. See src/feeding/rekep/CONTROL_NOTES.md for the formulation.

        Starts by holding still until a face is seen, so the person need not be in view during the grasp and
        lift. The constraints are best effort: the optimizer trades them off by their weights (the food's
        clearance from the head is weighted 10x in the program), and any collision-free solution is followed
        even when not every constraint can hold. Locks when all constraints hold, or when the arm has reached
        the solution (the best reachable pose): it stops and holds still, and only unlocks if the face moves
        so that a constraint is off by more than unlock_slack. Done after hold_at_mouth s locked. Face lost:
        for up to lost_give_up s keep the last target when close to it (the arm itself hides the face);
        otherwise hold still until the face is back."""
        c = self.config['feeding']
        period = self.config['env']['step_seconds']
        fns = self.constraint_fns[self.stage]
        tolerance = self.config['subgoal_solver']['constraint_tolerance']
        g = self.config['constraint_generator']
        clearance_of = lambda kp: food_clearance(kp, self.face_shape, g['face_plane_softness'], g['clearance_softness'])
        if self.stage == self.program_info['tracked_stages'][0]:
            self.feed_goal = None
        self._wait_for_face()
        solver = TrackedSolver(self, fns, threaded=self.env.execute).start()
        last_print = last_seen = last_view = last_step = self.env.now()
        goal, path, progress, seen, failures, locked_since = None, None, 0., 0, 0, None
        try:
            while True:
                tick = self.env.now()
                try:
                    face = self.face_tracker.latest()
                    fresh = face is not None and tick-face.time < c['lost_timeout']
                    if fresh:
                        last_seen = tick
                        self._set_face_keypoints(face)
                    q = self.env.get_joint_positions()
                    jaw = self.env.get_command_jaw()
                    keypoints = self.env.keypoints_at(q)
                    clearance = clearance_of(keypoints)
                    if tick-last_view >= .1:
                        last_view = tick
                        status = 'locked' if locked_since is not None else 'approaching'
                        self._show_feed_view(f'{status}, food {100*clearance:.1f} cm from the face' if fresh
                                             else 'face lost', keypoints)
                    if not fresh and locked_since is None and (np.linalg.norm(keypoints[2]-keypoints[6]) >
                                                               c['freeze_distance'] or tick-last_seen > c['lost_give_up']):
                        if tick-last_print >= 1.:  # lost: hold still until the face is back
                            last_print = tick
                            print(f'stage {self.stage}: face lost, holding still until it is back', flush=True)
                        continue
                    T = self.env.kinematics.T_base_gripper(q)
                    violation = max(f(T[:3, 3], keypoints) for f in fns['subgoal'])
                    if locked_since is not None:
                        if fresh and violation > c['unlock_slack']:
                            print(f'stage {self.stage}: face moved, aligning again', flush=True)
                            locked_since = None
                        elif tick-locked_since >= c['hold_at_mouth']:
                            return
                        else:
                            continue
                    solver.submit(keypoints, q[:5], jaw)
                    result = solver.latest()
                    if result is not None and result[0] > seen:
                        seen, solution, new_path, debug = result
                        if new_path is None:  # the sub-goal or the way there would hit the table or the robot
                            failures += 1
                            if failures > c['max_failed_solves']:
                                raise ValueError('No collision-free feed pose: move closer to the robot')
                        else:
                            # Join the new path where it passes closest to where the arm is headed.
                            goal, path, failures = solution, new_path, 0
                            lengths = np.r_[0, np.cumsum(np.max(np.abs(np.diff(path, axis=0)), axis=1))]
                            progress = lengths[np.argmin(np.max(np.abs(path-self.env.get_command_arm()), axis=1))]
                    if path is None:
                        continue
                    reached = np.max(np.abs(goal-self.env.get_command_arm())) < np.deg2rad(c['lock_joint_deg'])
                    if violation <= tolerance or (reached and violation <= c['unlock_slack']):
                        if self.stage != self.program_info['tracked_stages'][-1]:  # line-up: on to the approach
                            print(f'stage {self.stage} done: lined up in front of the mouth', flush=True)
                            return
                        locked_since = tick
                        print(f'stage {self.stage}: food at the mouth (nearest point {100*clearance:.1f} cm from the '
                              f'face, worst constraint {violation:.3f}), locked; holding {c["hold_at_mouth"]:.0f} s',
                              flush=True)
                        self.debug_log.append({'step': f'stage {self.stage} arrived', 'clearance': clearance,
                                               'keypoints': keypoints.tolist()})
                        continue
                    if reached and solver.seen_since_restart(seen):  # stuck short of the target: search from scratch
                        solver.restart()
                    # Follow the path at up to `speed` (fastest joint, rad/s), not running ahead of a lagging arm.
                    # Its constraints (grasp, clearance from the head, the straight-in corridor) were optimized
                    # along it; only collisions are checked here.
                    dt = min(tick-last_step, 3*period) if self.env.execute else period
                    last_step = tick
                    ahead = min(progress + c['speed']*dt, lengths[-1])
                    target = np.array([np.interp(ahead, lengths, path[:, j]) for j in range(5)])
                    if np.max(np.abs(target-q[:5])) <= np.deg2rad(self.config['env']['stream_lead_deg']):
                        progress = ahead
                    else:
                        target = np.array([np.interp(progress, lengths, path[:, j]) for j in range(5)])
                    if not self.env.stream(target, q[:5]):  # would collide: hold until the next path
                        path = None
                    if tick-last_print >= 1.:
                        last_print = tick
                        print(f'stage {self.stage}: tip {100*np.linalg.norm(keypoints[2]-keypoints[7]):4.1f} cm from '
                              f'the feed point, food {100*clearance:4.1f} cm from the face | '
                              f'{"face " + face.source if fresh else "face lost, target frozen"} | '
                              f'{solver.rate():.0f} solves/s', flush=True)
                finally:
                    self.env.hold(max(0., period-(self.env.now()-tick)))
        finally:
            solver.stop()

    def _get_next_subgoal(self, from_scratch):
        fns = self.constraint_fns[self.stage]
        keypoints = self.env.get_keypoint_positions()
        jaw = self.env.get_command_jaw()
        subgoal, debug = self.subgoal_solver.solve(
            self.env.get_arm_joint_positions(), jaw, keypoints, self.keypoint_movable_mask,
            fns['subgoal'], fns['path'], self.is_grasp_stage, self._object_axis(keypoints), from_scratch)
        self._record(f'stage {self.stage} subgoal', debug)
        if self.is_grasp_stage:
            # ReKep backs a grasp subgoal off by grasp_depth/2 along the approach and moves forward in the
            # grasp action; we back off vertically by grasp_depth, which the descent then covers.
            above = self.env.kinematics.T_base_gripper(np.r_[subgoal, jaw])[:3, 3] \
                + self.env.table.normal*self.config['main']['grasp_depth']
            subgoal, debug = self.subgoal_solver.solve(
                subgoal, jaw, keypoints, self.keypoint_movable_mask, [lambda ee, kp: np.linalg.norm(ee-above)], [],
                True, self._object_axis(keypoints))
            self._record(f'stage {self.stage} subgoal back-off', debug)
        return subgoal

    def _get_next_path(self, next_subgoal):
        path, debug = self.path_solver.solve(
            self.env.get_arm_joint_positions(), next_subgoal, self.env.get_command_jaw(),
            self.env.get_keypoint_positions(), self.keypoint_movable_mask, self.constraint_fns[self.stage]['path'])
        self._record(f'stage {self.stage} path', debug)
        return path

    def _update_stage(self, stage):
        self.stage = stage
        self.is_grasp_stage = self.program_info['grasp_keypoints'][stage-1] != -1
        self.is_release_stage = self.program_info['release_keypoints'][stage-1] != -1
        if self.is_grasp_stage:
            self.env.open_gripper()
        self._update_keypoint_movable_mask()

    def _update_keypoint_movable_mask(self):
        """Keypoints on the grasped object move with the gripper."""
        self.keypoint_movable_mask = np.array([i in self.env.grasp_offsets
                                               for i in range(self.program_info['num_keypoints'])])

    def _execute_grasp_action(self):
        """Descend from the backed-off subgoal to the grasp height (a fraction of the object height), then close."""
        c = self.config['main']
        index = self.program_info['grasp_keypoints'][self.stage-1]
        keypoints = self.env.get_keypoint_positions()
        normal = self.env.table.normal
        # Close at a fraction of the object's height above the support surface (measured, not assumed).
        height = normal @ keypoints[index] + self.env.table.offset
        target = keypoints[index] - normal*(height - max(c['grasp_height_fraction']*height, c['grasp_min_height']))
        q, jaw, path = self.env.get_arm_joint_positions(), self.env.get_command_jaw(), []
        for height in np.arange(c['grasp_depth'], -1e-9, -c['grasp_descent_step'])[1:-1]:
            point = target + normal*height
            q, debug = self.subgoal_solver.solve(q, jaw, keypoints, self.keypoint_movable_mask,
                                                 [lambda ee, kp, p=point: np.linalg.norm(ee-p)], [],
                                                 True, self._object_axis(keypoints))
            self._record(f'stage {self.stage} grasp descent {1000*height:.0f} mm', debug)
            path.append(q)
        q, debug = self.subgoal_solver.solve(q, jaw, keypoints, self.keypoint_movable_mask,
                                             [lambda ee, kp: np.linalg.norm(ee-target)], [], True,
                                             self._object_axis(keypoints))
        self._record(f'stage {self.stage} grasp contact', debug)
        path.append(q)
        self.env.execute_path(np.array(path), self.config['env']['contact_speed'], jaw)
        self.env.close_gripper(index, self.program_info.get('object_keypoints', ()))
        if getattr(self, 'run_dir', None) is not None:  # lets --resume continue from here with the object held
            (self.run_dir/'grasp.json').write_text(json.dumps(
                {str(i): o.tolist() for i, o in self.env.grasp_offsets.items()})+'\n')
        if not self.env.is_grasping():
            raise ValueError(f'Grasp check failed: the jaw closed on nothing ({getattr(self.env, "last_grip", {})})')
        self._update_keypoint_movable_mask()

    def _execute_release_action(self):
        self.env.open_gripper()
        self._update_keypoint_movable_mask()

    def _object_axis(self, keypoints):
        a, b = self.program_info['object_axis_keypoints']
        axis = keypoints[b]-keypoints[a]
        axis[2] = 0
        return axis/np.linalg.norm(axis)

    def _record(self, name, debug, quiet=False):
        """Log a solve. Only a collision stops the task; a solution that misses a tolerance (constraint, grasp
        angle) is used anyway, best effort, with a warning. quiet: log only (the tracked loop re-plans)."""
        self.debug_log.append({'step': name, **{k: v for k, v in debug.items() if k != 'sol'}})
        if quiet:
            return
        costs = {k[:-5]: round(float(v), 3) for k, v in debug.items() if k.endswith('_cost')}
        print(f'{name:28s} {"ok " if debug["success"] else "FAIL"} {debug["solve_time"]:5.2f}s  {costs}', flush=True)
        if debug.get('min_clearance', 0.) < 0:
            raise ValueError(f'{name} would collide with the table or the robot: {debug}')
        if not debug['success']:
            print(f'  {name}: misses a tolerance (constraints {np.round(debug.get("subgoal_violation", debug.get("path_violation", [])), 3).tolist()[:6]}, '
                  f'grasp angle error {debug.get("grasp_axis_error", 0.):.2f}); using it anyway', flush=True)


def main():
    parser = argparse.ArgumentParser(description='ReKep-style pickup / feeding on the SO-101 with the external camera.')
    parser.add_argument('--task', choices=('pickup', 'end_pickup', 'feed'), default='pickup',
                        help='end_pickup: grasp near one end and lift, as feeding does, then release')
    parser.add_argument('--object', help='Default: "purple block" (pickup), "breadstick" (feed)')
    parser.add_argument('--instruction', help='Default: "pick up the <object>" / "feed the <object> to the person"')
    parser.add_argument('--execute', action='store_true', help='Move the arm (default: plan every stage only)')
    parser.add_argument('--sim', action='store_true',
                        help='No hardware: synthetic object and (for feed) a scripted moving face')
    parser.add_argument('--wrist-camera', help='Feed: also track the face with this wrist camera (e.g. /dev/video0) '
                                               'when the external camera loses it')
    parser.add_argument('--reset', action='store_true', help='Only open the gripper and fold the arm to rest')
    parser.add_argument('--resume', metavar='RUN_DIR', help='Continue that run (outputs/rekep/<time>) at its feed '
                        'stage, object still held; --stage N picks another stage')
    parser.add_argument('--stage', type=int)
    parser.add_argument('--program', help='Reuse a saved ReKep program directory instead of generating one')
    args = parser.parse_args()
    if args.reset:
        Main(execute=True).reset_to_rest()
        return
    if args.resume:
        Main(execute=args.execute).resume(PROJECT_ROOT/args.resume, args.stage)
        return
    name = args.object or ('breadstick' if args.task == 'feed' else 'purple block')
    instruction = args.instruction or (f'feed the {name} to the person' if args.task == 'feed' else f'pick up the {name}')
    Main(execute=args.execute and not args.sim, sim=args.sim, wrist_camera=args.wrist_camera).perform_task(
        instruction, name, None if args.program is None else PROJECT_ROOT/args.program, args.task)


if __name__ == '__main__':
    main()
