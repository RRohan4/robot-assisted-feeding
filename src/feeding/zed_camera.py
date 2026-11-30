"""ZED stereo camera (S/N 3037, original ZED, USB 2b03:f580) as a second external depth camera.

Two backends, same interface:

* 'uvc' (default, works): the camera's raw side-by-side stereo over V4L2 (OpenCV), rectified with the factory
  calibration (~/zed/settings/SN3037.conf; stereo rotation refit in config/calibration/zed_stereo.json), depth from OpenCV semi-global matching on the rectified pair.
* 'sdk': the ZED SDK with NEURAL depth (pyzed 5.4 from our own copy in ~/zed; the system /usr/local/zed belongs to
  another user and is not readable). Works on Macchiato (Nov 27) when the process starts under
  scripts/zed_sdk/zed_env.sh, or after calling `use_sdk_env()` first thing in a script (it re-execs the script
  under that environment). The launcher sets
  - LD_PRELOAD to a small shim (scripts/zed_sdk/zed_dqbuf_wait.c). The SDK's V4L2 capture thread dequeues before
    STREAMON returns and the camera (FW 1142) needs ~260 ms for its first frame, but the SDK gives up after 100 ms
    ("Corrupted frames were detected"). The shim makes STREAMON/DQBUF wait for the first frame.
  - LD_LIBRARY_PATH to the SDK copy's TensorRT libs; otherwise the SDK rejects the cached NEURAL engines in
    ~/zed/extract/resources and fails to rebuild them ("NEURAL CORRUPTED MODEL").

Interface mirrors the RealSense path: `capture()` returns a `Frame` (left RGB + intrinsics) like
`external_camera.RealSenseCamera`, and `observe()` returns the same dict as `ReKepSO101Env.get_cam_obs()`
(rgb, depth in metres aligned to the left image with 0 = no reading, intrinsics, T_base_camera). In both backends
the image, depth and intrinsics are those of the RECTIFIED left camera (no distortion).
"""
import configparser
import ctypes
import json
import os
import warnings
from pathlib import Path

import cv2
import numpy as np

from .external_camera import Frame

ZED_HOME = Path(os.environ.get('FEEDING_ZED_HOME', '/pub0/rohan/zed'))
ROOT = Path(__file__).resolve().parents[2]
CALIBRATION = ROOT/'config/calibration/zed_camera.json'
DEVICE = '/dev/v4l/by-id/usb-Leopard_ZED-video-index0'
SERIAL = 3037
# side-by-side UVC sizes -> (per-eye size, factory-calibration section suffix)
RESOLUTIONS = {'VGA': ((672, 376), 'VGA'), 'HD720': ((1280, 720), 'HD'), 'HD1080': ((1920, 1080), 'FHD'),
               'HD2K': ((2208, 1242), '2K')}
STEREO_REFIT = ROOT/'config/calibration/zed_stereo.json'


def factory_stereo(resolution='HD720', serial=SERIAL, refit=True):
    """Left/right K, distortion, R, T (m) of the factory calibration. X_right = R @ X_left + T.

    With `refit`, the stereo rotation's RX / RZ come from config/calibration/zed_stereo.json (fitted on real images
    so matched features have no vertical disparity after rectification; the factory values left ~3.5 px)."""
    cfg = configparser.ConfigParser(strict=False)
    cfg.read(ZED_HOME/'settings'/f'SN{serial}.conf')
    (w, h), s = RESOLUTIONS[resolution]
    cams = []
    for side in ('LEFT', 'RIGHT'):
        c = cfg[f'{side}_CAM_{s}']
        K = np.array([[float(c['fx']), 0, float(c['cx'])], [0, float(c['fy']), float(c['cy'])], [0, 0, 1]])
        D = np.array([float(c[k]) for k in ('k1', 'k2', 'p1', 'p2', 'k3')])
        cams.append((K, D))
    st = cfg['STEREO']
    rvec = np.array([float(st[f'RX_{s}']), float(st[f'CV_{s}']), float(st[f'RZ_{s}'])])
    if refit and STEREO_REFIT.exists():
        r = json.loads(STEREO_REFIT.read_text())
        rvec = np.array([r['RX'], r['CV'], r['RZ']])
    R = cv2.Rodrigues(rvec)[0]
    T = (-R @ np.array([float(st['Baseline']), float(st['TY']), float(st['TZ'])])*1e-3).reshape(3, 1)
    return (w, h), cams[0], cams[1], R, T


ZED_ENV = ROOT/'scripts/zed_sdk/zed_env.sh'


def sdk_env_ready():
    return 'libzed_dqbuf_wait' in os.environ.get('LD_PRELOAD', '') and \
        'ai_dependencies' in os.environ.get('LD_LIBRARY_PATH', '')


def use_sdk_env():
    """Re-exec this script under scripts/zed_sdk/zed_env.sh unless already there. Call it first thing in a script,
    before opening any hardware (the process is replaced)."""
    if not sdk_env_ready():
        import sys
        os.execv(str(ZED_ENV), [str(ZED_ENV), sys.executable, *sys.orig_argv[1:]])


def import_sl():
    """pyzed.sl, with our SDK's libraries loaded first (no LD_LIBRARY_PATH needed). Building a NEURAL engine
    (first use) additionally needs LD_LIBRARY_PATH=~/zed/extract/dependencies/ai_dependencies/lib."""
    os.environ.setdefault('ZED_DIR', str(ZED_HOME/'extract'))
    os.environ.setdefault('ZED_SDK_DISABLE_PROGRESS_BAR_LOG', '1')
    ai = 'extract/dependencies/ai_dependencies/lib/'
    for lib in ['sysroot/usr/lib/x86_64-linux-gnu/libturbojpeg.so.0', ai+'libnvinfer.so.10', ai+'libnvinfer_plugin.so.10',
                ai+'libnvonnxparser.so.10', 'extract/lib/libsl_zed.so', 'extract/lib/libsl_ai.so']:
        if (ZED_HOME/lib).exists():
            ctypes.CDLL(str(ZED_HOME/lib), mode=ctypes.RTLD_GLOBAL)
    import pyzed.sl as sl
    return sl


class _UvcBackend:
    def __init__(self, resolution, fps, min_depth, max_depth, device=DEVICE, refit=True):
        (w, h), (Kl, Dl), (Kr, Dr), R, T = factory_stereo(resolution, refit=refit)
        self.cap = cv2.VideoCapture(device, cv2.CAP_V4L2)
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, 2*w)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, h)
        self.cap.set(cv2.CAP_PROP_FPS, fps)
        self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        if not self.cap.isOpened():
            raise RuntimeError(f'ZED not found at {device}')
        got = (int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT)))
        if got != (2*w, h):
            self.cap.release()
            raise RuntimeError(f'ZED gave {got}, wanted {(2*w, h)}')
        R1, R2, P1, P2, _, _, _ = cv2.stereoRectify(Kl, Dl, Kr, Dr, (w, h), R, T, flags=cv2.CALIB_ZERO_DISPARITY,
                                                    alpha=0)
        self.maps = [cv2.initUndistortRectifyMap(K, D, Ri, Pi, (w, h), cv2.CV_16SC2)
                     for K, D, Ri, Pi in ((Kl, Dl, R1, P1), (Kr, Dr, R2, P2))]
        self.intrinsics = P1[:3, :3].copy()
        self.baseline_m = float(np.linalg.norm(T))
        self.size = (w, h)
        f = self.intrinsics[0, 0]
        # disparity range covering [min_depth, max_depth]; SGBM wants a multiple of 16
        self.d_min = int(np.floor(f*self.baseline_m/max_depth))
        n = int(np.ceil((f*self.baseline_m/min_depth - self.d_min)/16))*16
        block = 5
        self.matcher = cv2.StereoSGBM_create(minDisparity=self.d_min, numDisparities=n, blockSize=block,
                                             P1=8*3*block**2, P2=32*3*block**2, disp12MaxDiff=1, uniquenessRatio=10,
                                             speckleWindowSize=100, speckleRange=2, mode=cv2.STEREO_SGBM_MODE_SGBM_3WAY)

    def read(self):
        for _ in range(10):
            ok, sbs = self.cap.read()
            if ok:
                return sbs
        raise RuntimeError('ZED grab failed')

    def rectify(self, sbs):
        w = sbs.shape[1]//2
        return [cv2.remap(img, m[0], m[1], cv2.INTER_LINEAR) for img, m in
                ((sbs[:, :w], self.maps[0]), (sbs[:, w:], self.maps[1]))]

    def grab(self):
        left, right = self.rectify(self.read())
        disp = self.matcher.compute(cv2.cvtColor(left, cv2.COLOR_BGR2GRAY),
                                    cv2.cvtColor(right, cv2.COLOR_BGR2GRAY)).astype(np.float32)/16
        valid = disp > self.d_min + .5
        depth = np.where(valid, self.intrinsics[0, 0]*self.baseline_m/np.where(valid, disp, 1), 0).astype(np.float32)
        return cv2.cvtColor(left, cv2.COLOR_BGR2RGB), depth

    def close(self):
        self.cap.release()


class _SdkBackend:
    def __init__(self, resolution, fps, min_depth, max_depth, depth_mode='NEURAL', serial=None):
        if not sdk_env_ready():
            raise RuntimeError(f'ZED SDK backend needs its launch environment: run under {ZED_ENV}, or call '
                               'feeding.zed_camera.use_sdk_env() at the start of the script')
        sl = self.sl = import_sl()
        ip = sl.InitParameters()
        ip.camera_resolution = getattr(sl.RESOLUTION, resolution)
        ip.camera_fps = fps
        ip.depth_mode = getattr(sl.DEPTH_MODE, depth_mode)
        ip.coordinate_units = sl.UNIT.METER
        ip.coordinate_system = sl.COORDINATE_SYSTEM.IMAGE
        ip.depth_minimum_distance, ip.depth_maximum_distance = min_depth, max_depth
        ip.optional_settings_path = str(ZED_HOME/'settings') + '/'
        ip.sdk_verbose = int(os.environ.get('ZED_VERBOSE', 0))
        if serial is not None:
            ip.set_from_serial_number(int(serial))
        self.cam = sl.Camera()
        err = self.cam.open(ip)
        if err != sl.ERROR_CODE.SUCCESS:
            raise RuntimeError(f'ZED SDK open failed: {err}')
        info = self.cam.get_camera_information().camera_configuration
        c = info.calibration_parameters.left_cam
        self.intrinsics = np.array([[c.fx, 0, c.cx], [0, c.fy, c.cy], [0, 0, 1.]])
        self.size = (info.resolution.width, info.resolution.height)
        self.baseline_m = float(info.calibration_parameters.get_camera_baseline())
        self.runtime = sl.RuntimeParameters()
        self._img, self._depth = sl.Mat(), sl.Mat()

    def grab(self):
        sl = self.sl
        for _ in range(10):
            if self.cam.grab(self.runtime) == sl.ERROR_CODE.SUCCESS:
                break
        else:
            raise RuntimeError('ZED grab failed')
        self.cam.retrieve_image(self._img, sl.VIEW.LEFT)
        self.cam.retrieve_measure(self._depth, sl.MEASURE.DEPTH)
        depth = self._depth.get_data().copy()
        depth[~np.isfinite(depth)] = 0
        return self._img.get_data()[:, :, 2::-1].copy(), depth

    def close(self):
        self.cam.close()


class ZedCamera:
    """Left colour + depth (m, aligned to the left rectified image) + left rectified intrinsics.

    backend 'uvc': depth_mode is 'SGBM' (only option). backend 'sdk': 'NEURAL', 'NEURAL_LIGHT', 'NEURAL_PLUS', ...
    resolution: 'HD720' (1280x720, default), 'VGA' (672x376), 'HD1080', 'HD2K'.
    """
    def __init__(self, resolution='HD720', fps=15, backend='uvc', depth_mode=None, min_depth=.4, max_depth=2.,
                 warmup=15, T_base_camera=None, **backend_kw):
        if backend == 'sdk':
            self.depth_mode = depth_mode or 'NEURAL'
            self._b = _SdkBackend(resolution, fps, min_depth, max_depth, self.depth_mode, **backend_kw)
        else:
            self.depth_mode = 'SGBM'
            self._b = _UvcBackend(resolution, fps, min_depth, max_depth, **backend_kw)
        self.serial, self.backend, self.resolution = SERIAL, backend, resolution
        self.intrinsics, self.size, self.baseline_m = self._b.intrinsics, self._b.size, self._b.baseline_m
        self.T_base_camera = None if T_base_camera is None else np.asarray(T_base_camera, float)
        for _ in range(warmup):                     # auto-exposure; flush stale buffers
            self._b.grab() if backend == 'sdk' else self._b.read()

    def grab(self):
        """One frame: (rgb HxWx3 uint8, depth HxW float32 m with 0 = no reading)."""
        return self._b.grab()

    def capture(self):
        return Frame(self.grab()[0], self.intrinsics)

    def frames(self, n):
        return [self.grab() for _ in range(n)]

    def observe(self, depth_frames=10):
        """Same dict as ReKepSO101Env.get_cam_obs(): per-pixel median depth over depth_frames, last frame's RGB."""
        grabs = self.frames(depth_frames)
        depth = np.stack([d for _, d in grabs]).astype(float)
        depth[depth == 0] = np.nan
        with warnings.catch_warnings():
            warnings.simplefilter('ignore', RuntimeWarning)
            depth = np.nan_to_num(np.nanmedian(depth, 0))
        return dict(rgb=grabs[-1][0], depth=depth, intrinsics=self.intrinsics, T_base_camera=self.T_base_camera)

    def close(self):
        self._b.close()

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()


def zed_obs(depth_frames=10, **kw):
    """Open, observe, release the camera (like get_cam_obs for the RealSense). T_base_camera comes from
    config/calibration/zed_camera.json once the ZED has been calibrated to the base (None until then); that file's
    depth_correction (a*depth + b) is applied to the depth. Use backend='sdk' for NEURAL depth."""
    corr = {}
    if 'T_base_camera' not in kw and CALIBRATION.exists():
        cal = json.loads(CALIBRATION.read_text())
        kw['T_base_camera'] = cal['T_base_camera']
        corr = cal.get('depth_correction', {})           # from experiments/dual_camera_calib.py; a=1, b=0 = none
    with ZedCamera(**kw) as cam:
        obs = cam.observe(depth_frames)
    if corr:
        d = obs['depth']
        obs['depth'] = np.where(d > 0, corr.get('a', 1.)*d + corr.get('b', 0.), 0)
    return obs
