"""Camera-to-base calibration math shared by every external depth camera (RealSense, ZED).

Inputs per camera: tip pixels (u, v), the measured depth at each tip (m, 0/NaN = none), the FK tip positions in the
base frame, and the intrinsics. Everything here is pure numpy/scipy, so it runs without hardware.

Fit: T_camera_base minimises
    sum |reprojection - pixel|^2 / sigma_px^2  +  sum (z_camera - depth_corrected)^2 / sigma_depth^2
with a robust (soft-L1) loss. `depth_model` says what the measured depth may get wrong:
    'none'   depth_corrected = depth
    'scale'  depth_corrected = a*depth            (a fitted)
    'affine' depth_corrected = a*depth + b        (a, b fitted)
sigma_depth = inf gives a pixel-only fit. The tip offset is fixed (a free offset trades off against camera distance
when the camera is far away; see docs/HANDOFF_zed_camera.md).
"""
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

TIP_OFFSET_GRIPPERFRAME_M = np.array([-1.8, 13.5, -15.5])/1e3   # closed-claw tip, laptop calibration 20261112


def tips_from_fk(T_base_grippers, offset=TIP_OFFSET_GRIPPERFRAME_M):
    G = np.asarray(T_base_grippers)
    return G[:, :3, :3] @ np.asarray(offset) + G[:, :3, 3]


def tip_depth(depth_m, u, v, radius=3, percentile=20):
    """Depth at a clicked tip: a low percentile of the valid pixels in a small window, because a thin tip's
    neighbourhood is part claw (near) and part background (far). NaN if fewer than 5 valid pixels."""
    h, w = depth_m.shape
    u, v = int(round(u)), int(round(v))
    win = depth_m[max(v-radius, 0):min(v+radius+1, h), max(u-radius, 0):min(u+radius+1, w)]
    win = win[np.isfinite(win) & (win > 0)]
    return float(np.percentile(win, percentile)) if win.size >= 5 else np.nan


def _T(rotvec, t):
    T = np.eye(4)
    T[:3, :3], T[:3, 3] = Rotation.from_rotvec(rotvec).as_matrix(), t
    return T


def project(T_base_camera, K, X):
    T_cb = np.linalg.inv(T_base_camera)
    C = np.atleast_2d(X) @ T_cb[:3, :3].T + T_cb[:3, 3]
    uv = C @ np.asarray(K).T
    return uv[:, :2]/uv[:, 2:], C[:, 2]


def backproject(T_base_camera, K, uv, depth):
    """Pixels + depth (m) -> base-frame points."""
    uv, depth = np.atleast_2d(uv).astype(float), np.atleast_1d(depth).astype(float)
    K = np.asarray(K)
    C = np.c_[(uv[:, 0]-K[0, 2])/K[0, 0]*depth, (uv[:, 1]-K[1, 2])/K[1, 1]*depth, depth]
    return C @ T_base_camera[:3, :3].T + T_base_camera[:3, 3]


def correct_depth(depth, a=1., b=0.):
    return a*np.asarray(depth, float) + b


def fit_camera(pixels, X, depth, K, sigma_px=1., sigma_depth=.005, depth_model='none', init=None, f_scale=3.):
    """Returns dict(T_base_camera, depth_a, depth_b, pixel_err_px, depth_res_m, cost). `init` is a 4x4
    T_base_camera guess (else solvePnP)."""
    import cv2
    px, X, K = np.asarray(pixels, float), np.asarray(X, float), np.asarray(K, float)
    d = np.asarray(depth, float)
    use_d = np.isfinite(d) & (d > 0) & np.isfinite(sigma_depth)
    if init is None:
        _, rv, tv = cv2.solvePnP(X, px, K, None, flags=cv2.SOLVEPNP_SQPNP)
        x0 = np.r_[rv.ravel(), tv.ravel()]
    else:
        T_cb = np.linalg.inv(init)
        x0 = np.r_[Rotation.from_matrix(T_cb[:3, :3]).as_rotvec(), T_cb[:3, 3]]
    n_d = {'none': 0, 'scale': 1, 'affine': 2}[depth_model]
    x0 = np.r_[x0, [1., 0.][:n_d]]

    def unpack(x):
        a = x[6] if n_d >= 1 else 1.
        b = x[7] if n_d >= 2 else 0.
        return _T(x[:3], x[3:6]), a, b

    def resid(x):
        T_cb, a, b = unpack(x)
        C = X @ T_cb[:3, :3].T + T_cb[:3, 3]
        uv = C @ K.T
        r = [((uv[:, :2]/uv[:, 2:]) - px).ravel()/sigma_px]
        if use_d.any():
            r.append((C[use_d, 2] - correct_depth(d[use_d], a, b))/sigma_depth)
        return np.concatenate(r)

    sol = least_squares(resid, x0, loss='soft_l1', f_scale=f_scale)
    T_cb, a, b = unpack(sol.x)
    T = np.linalg.inv(T_cb)
    uv, z = project(T, K, X)
    return dict(T_base_camera=T, depth_a=float(a), depth_b=float(b),
                pixel_err_px=np.linalg.norm(uv-px, axis=1),
                depth_res_m=np.where(np.isfinite(d) & (d > 0), z - correct_depth(d, a, b), np.nan),
                cost=float(sol.cost))


def point_errors(fit, pixels, X, depth, K):
    """Base-frame 3D error of each tip located by this camera (pixel + corrected depth) against FK."""
    d = correct_depth(depth, fit['depth_a'], fit['depth_b'])
    P = backproject(fit['T_base_camera'], K, pixels, d)
    return np.linalg.norm(P - np.asarray(X), axis=1), P


def leave_one_out(pixels, X, depth, K, **fit_kw):
    """Held-out errors: for each tip, fit on the others, then (pixel error, 3D error with depth, signed error
    vector) of the held-out tip. 3D error is NaN where the depth is missing."""
    px, X, d = np.asarray(pixels, float), np.asarray(X, float), np.asarray(depth, float)
    n = len(px)
    out = dict(pixel_err_px=np.full(n, np.nan), point_err_m=np.full(n, np.nan), point_vec_m=np.full((n, 3), np.nan),
               located_base=np.full((n, 3), np.nan))
    full = fit_camera(px, X, d, K, **fit_kw)
    for i in range(n):
        keep = np.arange(n) != i
        f = fit_camera(px[keep], X[keep], d[keep], K, init=full['T_base_camera'], **fit_kw)
        uv, _ = project(f['T_base_camera'], K, X[i])
        out['pixel_err_px'][i] = np.linalg.norm(uv[0]-px[i])
        if np.isfinite(d[i]) and d[i] > 0:
            e, P = point_errors(f, px[i:i+1], X[i:i+1], d[i:i+1], K)
            out['point_err_m'][i], out['located_base'][i] = e[0], P[0]
            out['point_vec_m'][i] = P[0] - X[i]
    return out


def fuse_points(points, sigmas):
    """Inverse-variance weighted mean of per-camera base-frame points (rows; NaN rows ignored)."""
    P, s = np.asarray(points, float), np.asarray(sigmas, float)
    ok = np.all(np.isfinite(P), axis=1) & np.isfinite(s) & (s > 0)
    if not ok.any():
        return np.full(3, np.nan)
    w = 1/s[ok]**2
    return (P[ok]*w[:, None]).sum(0)/w.sum()


def workspace_box(tips, margin_xy=.08, below=.25, above=.05):
    """Base-frame box around the calibration tips (down to the table): the region where the extrinsics are
    trustworthy. Far outside it, a tiny rotation error becomes centimetres."""
    tips = np.asarray(tips)
    lo, hi = tips.min(0), tips.max(0)
    return np.r_[lo[:2]-margin_xy, lo[2]-below], np.r_[hi[:2]+margin_xy, hi[2]+above]


def depth_in_other_camera(depth_src, K_src, T_base_src, K_dst, T_base_dst, size_dst, stride=2, box=None):
    """Render camera A's depth map into camera B's image: (z_in_B HxW, NaN where nothing lands), keeping the
    nearest surface per pixel (z-buffer). `box` = (lo, hi) base-frame corners keeps only points inside."""
    h, w = depth_src.shape
    v, u = np.mgrid[0:h:stride, 0:w:stride]
    d = depth_src[v, u]
    ok = np.isfinite(d) & (d > 0)
    P = backproject(T_base_src, K_src, np.c_[u[ok], v[ok]], d[ok])
    if box is not None:
        P = P[np.all((P >= box[0]) & (P <= box[1]), axis=1)]
    uv, z = project(T_base_dst, K_dst, P)
    W, H = size_dst
    ui, vi = np.round(uv[:, 0]).astype(int), np.round(uv[:, 1]).astype(int)
    m = (z > 0) & (ui >= 0) & (ui < W) & (vi >= 0) & (vi < H)
    out = np.full((H, W), np.inf)
    np.minimum.at(out, (vi[m], ui[m]), z[m])
    out[~np.isfinite(out)] = np.nan
    return out


def fit_depth_map(measured, reference, min_m=.2, max_m=2.5, max_abs_res=.03):
    """Robust affine fit reference ≈ a*measured + b over pixels where both are valid (e.g. RealSense depth vs
    ZED NEURAL depth rendered into the RealSense image). Returns dict(a, b, n, res_std_mm, by_depth)."""
    m, r = np.asarray(measured, float).ravel(), np.asarray(reference, float).ravel()
    ok = np.isfinite(m) & np.isfinite(r) & (m > min_m) & (m < max_m) & (r > min_m) & (r < max_m)
    m, r = m[ok], r[ok]
    if m.size < 100:
        return dict(a=np.nan, b=np.nan, n=int(m.size), res_std_mm=np.nan, by_depth=[])
    ok = np.abs(r - m - np.median(r - m)) < max_abs_res      # drop occlusion edges / mismatched surfaces
    m, r = m[ok], r[ok]
    sol = least_squares(lambda x: x[0]*m + x[1] - r, [1., 0.], loss='soft_l1', f_scale=.003)
    a, b = sol.x
    res = a*m + b - r
    edges = np.arange(np.floor(m.min()*10)/10, m.max()+.1, .1)
    by = [dict(depth_m=round(float(lo), 1), n=int(s.sum()), mean_diff_mm=round(float(1e3*np.mean((r-m)[s])), 1))
          for lo, s in ((lo, (m >= lo) & (m < lo+.1)) for lo in edges) if s.sum() > 50]
    return dict(a=float(a), b=float(b), n=int(m.size), res_std_mm=float(1e3*np.std(res)), by_depth=by)


# ---------------------------------------------------------------- several cameras + arm joint offsets, one fit
def fit_joint(obs, tips_fn, off0, off_sigma_deg=5., sigma_px=1., sigma_depth=None, depth_model=None, init=None,
              f_scale=3.):
    """Calibrate several cameras to one arm at once.

    obs: {cam: (pose_idx, pixels Nx2, depth N (NaN = none), K)}. tips_fn(offsets_deg) -> base-frame tips for ALL
    poses (FK with those joint offsets). The offsets (len(off0)) are shared by every camera and pulled toward off0
    with off_sigma_deg; each camera gets its own pose and, per depth_model[cam], a depth correction.
    Returns dict(offsets_deg, cams={cam: dict(T_base_camera, depth_a, depth_b, pixel_err_px, depth_res_m)}, tips).
    """
    import cv2
    cams = list(obs)
    sigma_depth = sigma_depth or {}
    depth_model = depth_model or {}
    n_off = len(off0)
    nd = {c: {'none': 0, 'scale': 1, 'affine': 2}[depth_model.get(c, 'none')] for c in cams}
    X0 = tips_fn(np.asarray(off0, float))
    x0 = [np.asarray(off0, float)]
    for c in cams:
        idx, px, d, K = obs[c]
        if init and c in init:
            T_cb = np.linalg.inv(init[c])
            rv, tv = Rotation.from_matrix(T_cb[:3, :3]).as_rotvec(), T_cb[:3, 3]
        else:
            _, rv, tv = cv2.solvePnP(X0[idx], np.asarray(px, float), K, None, flags=cv2.SOLVEPNP_SQPNP)
        x0.append(np.r_[np.ravel(rv), np.ravel(tv), [1., 0.][:nd[c]]])
    x0 = np.concatenate(x0)
    cache = {}

    def tips(off):
        key = tuple(np.round(off, 10))
        if key not in cache:
            cache.clear()
            cache[key] = tips_fn(off)
        return cache[key]

    def unpack(x):
        off, k, out = x[:n_off], n_off, {}
        for c in cams:
            p = x[k:k+6+nd[c]]
            k += 6+nd[c]
            out[c] = (_T(p[:3], p[3:6]), p[6] if nd[c] >= 1 else 1., p[7] if nd[c] >= 2 else 0.)
        return off, out

    def resid(x):
        off, per = unpack(x)
        X = tips(off)
        r = [(off - off0)/off_sigma_deg]
        for c in cams:
            idx, px, d, K = obs[c]
            T_cb, a, b = per[c]
            C = X[idx] @ T_cb[:3, :3].T + T_cb[:3, 3]
            uv = C @ K.T
            r.append(((uv[:, :2]/uv[:, 2:]) - px).ravel()/sigma_px)
            s = sigma_depth.get(c, np.inf)
            use = np.isfinite(d) & (d > 0)
            if np.isfinite(s) and use.any():
                r.append((C[use, 2] - (a*d[use] + b))/s)
        return np.concatenate(r)

    sol = least_squares(resid, x0, loss='soft_l1', f_scale=f_scale, diff_step=1e-6)
    off, per = unpack(sol.x)
    X = tips(off)
    out = dict(offsets_deg=np.asarray(off), tips=X, cams={}, cost=float(sol.cost))
    for c in cams:
        idx, px, d, K = obs[c]
        T = np.linalg.inv(per[c][0])
        uv, z = project(T, K, X[idx])
        out['cams'][c] = dict(T_base_camera=T, depth_a=float(per[c][1]), depth_b=float(per[c][2]),
                              pixel_err_px=np.linalg.norm(uv - px, axis=1),
                              depth_res_m=np.where(np.isfinite(d) & (d > 0), z - (per[c][1]*d + per[c][2]), np.nan))
    return out


def leave_one_pose_out(obs, tips_fn, off0, **kw):
    """Hold out each pose (in every camera), fit on the rest, then locate the held-out tip from each camera's pixel
    + corrected depth and compare with the FK tip of the held-out fit. Returns {cam: located Nx3}, FK tips Nx3."""
    full = fit_joint(obs, tips_fn, off0, **kw)
    poses = sorted(set().union(*[set(map(int, obs[c][0])) for c in obs]))
    n = len(full['tips'])
    located = {c: np.full((n, 3), np.nan) for c in obs}
    fk = np.full((n, 3), np.nan)
    init = {c: full['cams'][c]['T_base_camera'] for c in obs}
    for i in poses:
        sub = {}
        for c, (idx, px, d, K) in obs.items():
            keep = idx != i
            sub[c] = (idx[keep], px[keep], d[keep], K)
        f = fit_joint(sub, tips_fn, off0, init=init, **kw)
        fk[i] = f['tips'][i]
        for c, (idx, px, d, K) in obs.items():
            j = np.where(idx == i)[0]
            if len(j) and np.isfinite(d[j[0]]) and d[j[0]] > 0:
                fc = f['cams'][c]
                located[c][i] = backproject(fc['T_base_camera'], K, px[j[0]], fc['depth_a']*d[j[0]] + fc['depth_b'])[0]
    return full, located, fk
