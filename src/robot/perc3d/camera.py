"""Self-contained MuJoCo indoor scene, CPU ray-cast depth camera, back-projection and projection.

Conventions
- Camera frame: OpenCV, x right, y down, z forward (metres).
- Pixel (row v, column u) has its centre at integer coordinates; K = [[f, 0, cx], [0, f, cy], [0, 0, 1]]
  with cx = (W - 1) / 2, cy = (H - 1) / 2.
- Depth is the distance along the optical axis (z), not the ray length. Misses are NaN.

The ray-cast renderer follows the same idea as the head camera of the Track 4 robot simulator
(`track4-sim-resources`, labs/leg_g1/camera.py): one `mj_multiRay` call, no OpenGL needed.
"""
import mujoco
import numpy as np

CAMERA_HEIGHT = 1.25   # metres, roughly the head height of a Unitree G1
CAMERA_TILT_DEG = 8.0  # pitched down
FOVY_DEG = 60.0

# name, type, size, (x, y) on the floor, rgba. Box/cylinder sizes are MuJoCo half-sizes.
_OBJECTS = [
    ("box_near", "box", (0.30, 0.30, 0.30), (1.6, 0.45), (0.85, 0.35, 0.25, 1)),
    ("cyl_left", "cylinder", (0.25, 0.60), (2.8, 1.10), (0.25, 0.55, 0.85, 1)),
    ("sphere_mid", "sphere", (0.35,), (3.6, -0.90), (0.90, 0.75, 0.20, 1)),
    ("box_tall", "box", (0.40, 0.50, 0.90), (5.0, 0.30), (0.40, 0.70, 0.40, 1)),
    ("cyl_far", "cylinder", (0.30, 0.50), (6.5, -1.40), (0.70, 0.40, 0.80, 1)),
    ("box_far", "box", (0.60, 0.40, 0.45), (7.6, 1.50), (0.80, 0.55, 0.55, 1)),
]
WALL_X = 9.0


def indoor_scene(seed=0):
    """MJCF string: floor, back wall, side wall and six objects 1.3-8 m away.

    seed 0 is the reference layout; other seeds jitter object positions by up to 0.3 m.
    """
    rng = np.random.default_rng(seed)
    jitter = np.zeros((len(_OBJECTS), 2)) if seed == 0 else rng.uniform(-0.3, 0.3, (len(_OBJECTS), 2))
    tilt = np.deg2rad(CAMERA_TILT_DEG)
    s, c = np.sin(tilt), np.cos(tilt)
    geoms = []
    for (name, kind, size, (x, y), rgba), (dx, dy) in zip(_OBJECTS, jitter):
        z = size[0] if kind == "sphere" else size[-1]
        geoms.append(f'<geom name="{name}" type="{kind}" size="{" ".join(map(str, size))}" '
                     f'pos="{x + dx:.4f} {y + dy:.4f} {z:.4f}" rgba="{" ".join(map(str, rgba))}"/>')
    return f"""<mujoco model="indoor_depth">
  <worldbody>
    <geom name="floor" type="plane" size="20 20 0.1" rgba="0.55 0.55 0.52 1"/>
    <geom name="back_wall" type="box" size="0.05 8 2" pos="{WALL_X} 0 2" rgba="0.82 0.80 0.74 1"/>
    <geom name="side_wall" type="box" size="6 0.05 1.5" pos="4 -3.2 1.5" rgba="0.75 0.78 0.82 1"/>
    {chr(10).join('    ' + g for g in geoms).strip()}
    <camera name="head_cam" pos="0 0 {CAMERA_HEIGHT}" xyaxes="0 -1 0 {s:.6f} 0 {c:.6f}" fovy="{FOVY_DEG}"/>
  </worldbody>
</mujoco>"""


def intrinsics(width, height, fovy_deg=FOVY_DEG):
    """Pinhole K for square pixels with the vertical field of view fovy_deg."""
    f = height / (2 * np.tan(np.deg2rad(fovy_deg) / 2))
    return np.array([[f, 0, (width - 1) / 2], [0, f, (height - 1) / 2], [0, 0, 1.0]])


def _texture(points):
    """Deterministic value noise in [0, 1] from world coordinates (4 cm cells, two octaves).

    Computed from the 3D hit point, so the left and right stereo views see the same pattern on
    the same surface. Flat colours alone give stereo matching nothing to lock on to.
    """
    out = np.zeros(len(points))
    for cell, weight in ((0.04, 0.6), (0.16, 0.4)):
        q = np.floor(points / cell).astype(np.int64)
        h = (q[:, 0] * 73856093) ^ (q[:, 1] * 19349663) ^ (q[:, 2] * 83492791)
        out += weight * ((h % 1024) / 1023.0)
    return out


def render(scene, width=160, height=120, seed=0, baseline=0.0, texture=False):
    """Ray-cast RGB (uint8, H x W x 3) and depth (float32 metres, NaN = miss) from head_cam.

    scene is an MJCF string (see indoor_scene). Deterministic: no noise is added; seed is accepted
    for API symmetry with the other steps (the layout seed goes to indoor_scene).
    baseline (metres) moves the camera along its own x axis (to the right): baseline=0.12 is the
    right camera of a rectified stereo pair whose left camera is head_cam. texture=True modulates
    colours with world-anchored noise so stereo matching has something to match.
    """
    model = mujoco.MjModel.from_xml_string(scene)
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    cam = model.camera("head_cam").id
    K = intrinsics(width, height, model.cam_fovy[cam])
    u, v = np.meshgrid(np.arange(width, dtype=float), np.arange(height, dtype=float))
    # OpenCV ray (x right, y down, z forward) -> MuJoCo camera frame (x right, y up, looks along -z).
    rays_cv = np.stack([(u - K[0, 2]) / K[0, 0], (v - K[1, 2]) / K[1, 1], np.ones_like(u)], -1)
    rays_mj = rays_cv * [1, -1, -1]
    norms = np.linalg.norm(rays_mj, axis=-1)
    world = (rays_mj / norms[..., None]) @ data.cam_xmat[cam].reshape(3, 3).T
    origin = data.cam_xpos[cam] + baseline * data.cam_xmat[cam].reshape(3, 3)[:, 0]
    count = width * height
    ids = np.full(count, -1, dtype=np.int32)
    dist = np.full(count, -1.0)
    normals = np.zeros((count, 3))
    group = np.ones(6, dtype=np.uint8)
    try:
        mujoco.mj_multiRay(model, data, origin.copy(), world.reshape(-1), group, True, -1,
                           ids, dist, normals.reshape(-1), count, 50.0)
    except TypeError:  # MuJoCo < 3.3 has no normal output
        mujoco.mj_multiRay(model, data, origin.copy(), world.reshape(-1), group, True, -1,
                           ids, dist, count, 50.0)
        normals[:] = [0, 0, 1]
    hit = ids >= 0
    rgb = np.tile([0.70, 0.75, 0.80], (count, 1))
    light = np.array([-0.3, -0.4, 1.0]) / np.linalg.norm([-0.3, -0.4, 1.0])
    shading = 0.35 + 0.65 * np.maximum(normals[hit] @ light, 0)
    rgb[hit] = model.geom_rgba[ids[hit], :3] * shading[:, None]
    if texture:
        points = origin + world.reshape(-1, 3)[hit] * dist[hit, None]
        rgb[hit] *= (0.55 + 0.45 * _texture(points))[:, None]
    depth = np.full(count, np.nan)
    depth[hit] = dist[hit] / norms.ravel()[hit]
    return (np.clip(rgb.reshape(height, width, 3) * 255, 0, 255).astype(np.uint8),
            depth.reshape(height, width).astype(np.float32))


def backproject(depth, K):
    """(N, 3) points in the OpenCV camera frame for every finite pixel with depth > 0.

    Pixel (v, u) with depth z maps to x = (u - cx) z / fx, y = (v - cy) z / fy, z.
    Points are returned in row-major pixel order.
    """
    depth = np.asarray(depth, dtype=np.float64)
    K = np.asarray(K, dtype=np.float64)
    H, W = depth.shape

    fx, fy = K[0, 0], K[1, 1]
    cx, cy = K[0, 2], K[1, 2]

    valid = np.isfinite(depth) & (depth > 0.0)
    z = depth[valid]

    u_grid = np.broadcast_to(np.arange(W, dtype=np.float64)[None, :], (H, W))
    v_grid = np.broadcast_to(np.arange(H, dtype=np.float64)[:, None], (H, W))

    u = u_grid[valid]
    v = v_grid[valid]

    x = (u - cx) * z / fx
    y = (v - cy) * z / fy
    return np.stack((x, y, z), axis=-1)


def project_points(points_cam, K, shape):
    """Sparse depth image (H, W): 0 where no point lands, otherwise the closest z (z-buffer).

    Only points with z > 0 are used; u = round(fx x / z + cx), v = round(fy y / z + cy) must fall
    inside the image.
    """
    H, W = int(shape[0]), int(shape[1])
    depth = np.full((H, W), np.inf, dtype=np.float64)

    pts = np.asarray(points_cam, dtype=np.float64)
    if pts.size == 0:
        return np.zeros((H, W), dtype=np.float64)

    K = np.asarray(K, dtype=np.float64)
    fx, fy = K[0, 0], K[1, 1]
    cx, cy = K[0, 2], K[1, 2]

    x, y, z = pts[:, 0], pts[:, 1], pts[:, 2]
    valid = np.isfinite(x) & np.isfinite(y) & np.isfinite(z) & (z > 0.0)
    if not np.any(valid):
        return np.zeros((H, W), dtype=np.float64)

    x, y, z = x[valid], y[valid], z[valid]

    u = np.round(fx * (x / z) + cx).astype(np.int64)
    v = np.round(fy * (y / z) + cy).astype(np.int64)

    in_bounds = (u >= 0) & (u < W) & (v >= 0) & (v < H)
    if np.any(in_bounds):
        np.minimum.at(depth, (v[in_bounds], u[in_bounds]), z[in_bounds])

    depth[np.isinf(depth)] = 0.0
    return depth


def sparse_lidar_like(depth, K, row_step=6, col_step=2):
    """Keep every row_step-th row and col_step-th column, like a few LiDAR rings seen by the camera."""
    sparse = np.full_like(np.asarray(depth, float), np.nan)
    sparse[::row_step, ::col_step] = np.asarray(depth, float)[::row_step, ::col_step]
    return project_points(backproject(sparse, K), K, depth.shape)
