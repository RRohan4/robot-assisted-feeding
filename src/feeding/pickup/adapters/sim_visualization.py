"""Simulation-only debug overlays."""
import mujoco
import numpy as np
import cv2
import multiprocessing
import queue
import copy
import threading
from types import SimpleNamespace
from scipy.spatial import ConvexHull
import mujoco.viewer


def _display_model(original):
    """A low-poly overview copy; physical geometry and sensor images stay intact."""
    model = copy.copy(original)
    visual = (model.geom_type == mujoco.mjtGeom.mjGEOM_MESH) & (model.geom_group == 2)
    for mesh in set(model.geom_dataid[visual]):
        va, fa, na = model.mesh_vertadr[mesh], model.mesh_faceadr[mesh], model.mesh_normaladr[mesh]
        vertices = model.mesh_vert[va:va+model.mesh_vertnum[mesh]]
        candidates = ConvexHull(vertices).vertices
        points = vertices[candidates]
        distances = np.full(len(points), np.inf)
        selected, index = [], 0
        for _ in range(min(64, len(points))):
            selected.append(index)
            distances = np.minimum(distances, np.sum((points-points[index])**2, axis=1))
            index = int(np.argmax(distances))
        indices = candidates[selected]
        hull = ConvexHull(vertices[indices])
        faces, normals = indices[hull.simplices], hull.equations[:, :3]
        inward = np.einsum('ij,ij->i', np.cross(vertices[faces[:, 1]]-vertices[faces[:, 0]],
                                               vertices[faces[:, 2]]-vertices[faces[:, 0]]), normals) < 0
        faces[inward] = faces[inward][:, ::-1]
        count = len(faces)
        model.mesh_face[fa:fa+count] = faces
        model.mesh_facenum[mesh] = count
        model.mesh_normal[na:na+count] = normals
        model.mesh_normalnum[mesh] = count
        model.mesh_facenormal[fa:fa+count] = np.arange(count)[:, None]
    model.vis.quality.shadowsize = 512
    model.vis.quality.offsamples = 0
    return model


class LiveViewer:
    """Synchronize an independent display copy without blocking robot execution."""
    def __init__(self, simulation):
        self.model = _display_model(simulation.model)
        self.data = mujoco.MjData(self.model)
        self.data.qpos[:] = simulation.data.qpos
        mujoco.mj_forward(self.model, self.data)
        self.scene = SimpleNamespace(data=self.data, config=simulation.config)
        self.window = mujoco.viewer.launch_passive(self.model, self.data,
                                                  show_left_ui=False, show_right_ui=False)
        self.window.cam.lookat[:] = [.2, 0, .1]
        self.window.cam.distance = .7
        self.window.cam.azimuth = 130
        self.window.cam.elevation = -30
        self.feeds = CameraFeeds(simulation)
        self.states = queue.Queue(maxsize=1)
        self.stopped = threading.Event()
        self.thread = threading.Thread(target=self._sync, daemon=True)
        self.thread.start()
        self.update(simulation)

    def update(self, simulation):
        try:
            self.states.get_nowait()
        except queue.Empty:
            pass
        self.states.put_nowait(simulation.data.qpos.copy())

    def _sync(self):
        while not self.stopped.is_set() and self.window.is_running():
            try:
                self.data.qpos[:] = self.states.get(timeout=.05)
            except queue.Empty:
                continue
            mujoco.mj_forward(self.model, self.data)
            self.feeds.update(self.window, self.scene)
            self.window.sync()

    def is_running(self):
        return self.window.is_running()

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.stopped.set()
        self.window.close()
        self.thread.join(timeout=2)
        self.feeds.close()


class CameraFeeds:
    """Render preview snapshots independently so the UI cannot hold up physics."""
    def __init__(self, simulation):
        context = multiprocessing.get_context('spawn')
        self.requests = context.Queue(maxsize=1)
        self.frames = context.Queue(maxsize=1)
        self.latest = None
        self.camera = simulation.config.get('camera', 'wrist_cam')
        self.process = context.Process(target=_camera_worker,
                                       args=(simulation.config, self.requests, self.frames), daemon=True)
        self.process.start()

    def update(self, window, simulation):
        # Keep only the newest pending state; previews may skip frames, not delay motion.
        try:
            self.requests.get_nowait()
        except queue.Empty:
            pass
        try:
            self.requests.put_nowait(simulation.data.qpos.copy())
        except queue.Full:
            pass
        try:
            self.latest = self.frames.get_nowait()
        except queue.Empty:
            pass
        if self.latest is None:
            return
        viewport = window.viewport
        width = max(1, viewport.width//3)
        height = max(1, min(width*3//4, (viewport.height-24)//2))
        panels = []
        for index, (camera, title, image) in enumerate(zip(
                ['wrist_cam', 'external_cam'], ['Wrist RGB', 'External RGB'], self.latest)):
            frame = cv2.resize(image, (width, height))
            if self.camera == camera:
                title += ' - used for control'
            cv2.rectangle(frame, (0, 0), (width, 25), (0, 0, 0), -1)
            cv2.putText(frame, title, (8, 18), cv2.FONT_HERSHEY_SIMPLEX, .45, (255, 255, 255), 1)
            rect = mujoco.MjrRect(viewport.left+viewport.width-width-8,
                                  viewport.bottom+viewport.height-(index+1)*(height+8), width, height)
            panels.append((rect, frame))
        window.set_images(panels)

    def close(self):
        self.process.terminate()
        self.process.join(timeout=1)
        self.requests.close()
        self.frames.close()


def _camera_worker(config, requests, frames):
    from .mujoco_sim import scene_xml
    model = mujoco.MjModel.from_xml_string(scene_xml(config))
    data = mujoco.MjData(model)
    with mujoco.Renderer(model, 240, 320) as renderer:
        while True:
            data.qpos[:] = requests.get()
            mujoco.mj_forward(model, data)
            images = []
            for camera in ['wrist_cam', 'external_cam']:
                renderer.update_scene(data, camera=camera)
                images.append(renderer.render().copy())
            try:
                frames.put_nowait(images)
            except queue.Full:
                pass


def draw_reconstruction(scene, estimate):
    for point, color in zip(estimate.points_base, [(1, .2, .2, 1), (.2, 1, .2, 1), (.2, .5, 1, 1)]):
        geom = scene.geoms[scene.ngeom]
        mujoco.mjv_initGeom(geom, mujoco.mjtGeom.mjGEOM_CAPSULE, np.zeros(3), np.zeros(3), np.eye(3).ravel(), np.array(color))
        mujoco.mjv_connector(geom, mujoco.mjtGeom.mjGEOM_CAPSULE, .0007,
                            estimate.camera_origin_base, point)
        scene.ngeom += 1
        mujoco.mjv_initGeom(scene.geoms[scene.ngeom], mujoco.mjtGeom.mjGEOM_SPHERE,
                           np.array([.003]*3), point, np.eye(3).ravel(), np.array(color))
        scene.ngeom += 1
