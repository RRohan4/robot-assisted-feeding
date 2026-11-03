import numpy as np
from feeding.rekep.face_tracking import CHIN, EYES, FACE_MESH, LIPS, NOSE, face_geometry, wrist_face_geometry
from feeding.rekep.main import Main

K = np.array([[600., 0, 320], [0, 600, 240], [0, 0, 1]])


def look_at(eye, target):
    """Camera-to-base transform for a camera at `eye` looking at `target` (camera +z forward, +y down)."""
    z = (target-eye)/np.linalg.norm(target-eye)
    x = np.cross(z, [0, 0, 1.])
    x /= np.linalg.norm(x)
    T = np.eye(4)
    T[:3, :3], T[:3, 3] = np.c_[x, np.cross(z, x), z], eye
    return T


def synthetic_face(mouth, normal):
    """468 landmark 3D points on a half-ellipsoid face whose front is at the mouth; the named landmarks
    (lips, eyes, nose, chin) where they sit on a face, the rest spread over the surface."""
    up = np.array([0, 0, 1.])
    side = np.cross(up, normal)
    surface = lambda s, h: mouth + .09*(np.cos(s)*np.cos(h)-1)*normal + .075*np.sin(s)*np.cos(h)*side \
        + .11*np.sin(h)*up
    rng = np.random.default_rng(0)
    points = {i: surface(*rng.uniform([-1.2, -.9], [1.2, 1.2])) for i in range(FACE_MESH)}
    points.update({i: mouth + .004*np.cos(k)*side + .002*np.sin(k)*up for k, i in enumerate(LIPS)})
    points[EYES[0]], points[EYES[1]] = mouth + .07*up - .045*side, mouth + .07*up + .045*side
    points[CHIN], points[NOSE] = mouth - .04*up, mouth + .035*up + .02*normal
    return points


def render(points, T, occlude=()):
    """Landmark pixels (478 rows, irises unused), MediaPipe-like relative depth (pixels, relative to the face
    centre) and a depth image; landmarks in `occlude` read 8 cm nearer (food in front of them)."""
    camera = np.linalg.inv(T)
    pts, z, depth = np.full((478, 2), -100.), np.zeros(478), np.zeros((480, 640))
    c = {i: camera[:3, :3] @ p + camera[:3, 3] for i, p in points.items()}
    centre = np.median([p[2] for p in c.values()])
    for i, p in c.items():
        pts[i], z[i] = (K @ p)[:2]/p[2], (p[2]-centre)*K[0, 0]/centre
        u, v = np.round(pts[i]).astype(int)
        depth[v, u] = p[2] - (.08 if i in occlude else 0.)
    return pts, z, depth


def test_face_geometry_recovers_mouth_and_normal():
    mouth, normal = np.array([.35, .05, .25]), np.array([-1., .2, 0])/np.hypot(1, .2)
    T = look_at(np.array([.05, -.4, .45]), mouth)
    points = synthetic_face(mouth, normal)
    for occlude in ((), (*LIPS, CHIN)):  # food in front of the mouth corrupts the depth there
        pts, z, depth = render(points, T, occlude)
        face = face_geometry(pts, z, depth, K, T)
        assert np.linalg.norm(face.mouth-mouth) < .005
        assert face.normal @ normal > .99
        assert np.max(np.linalg.norm(face.points-np.array([points[i] for i in range(FACE_MESH)]), axis=1)) < .01


def test_wrist_distance_from_eye_spacing():
    mouth, normal = np.array([.35, .05, .25]), np.array([-1., 0, 0])
    T = look_at(mouth+.2*normal, mouth)  # wrist camera 20 cm in front of the face
    points = synthetic_face(mouth, normal)
    camera = np.linalg.inv(T)
    rays = []
    for p in (points[EYES[0]], points[EYES[1]], np.mean([points[i] for i in LIPS], 0)):
        c = camera[:3, :3] @ p + camera[:3, 3]
        rays.append(c[:2]/c[2])
    pts, _, _ = render(points, T)
    face = wrist_face_geometry(pts, np.array(rays), .09, normal, T)
    assert np.linalg.norm(face.mouth-mouth) < .01  # eyes sit 7 cm above the mouth, off the image plane


def test_sim_feed_reaches_moving_mouth_through_a_dropout():
    # The face is hidden from 6 to 7 s, while the food is still on its way.
    main = Main(sim=True, sim_face={'dropouts': [(6., 7.)]})
    main.perform_task('feed the breadstick to the person', 'breadstick', task='feed')
    arrived = [d for d in main.debug_log if d['step'] == 'stage 4 arrived']
    assert arrived
    keypoints = np.array(arrived[0]['keypoints'])  # afterwards the food is dropped and the arm folds
    feeding = main.config['feeding']
    slack = feeding['unlock_slack']  # it locks once every constraint is within this (best reachable pose)
    assert np.linalg.norm(keypoints[2]-keypoints[7]) < main.config['constraint_generator']['feed_tolerance'] + slack
    stick = (keypoints[2]-keypoints[4])/np.linalg.norm(keypoints[2]-keypoints[4])
    into_mouth = (keypoints[6]-keypoints[7])/feeding['standoff']
    assert stick @ into_mouth > np.cos(np.deg2rad(main.config['constraint_generator']['feed_max_angle_deg'])) - slack
    assert arrived[0]['clearance'] >= .04  # no part of the food within 4 cm of the face
