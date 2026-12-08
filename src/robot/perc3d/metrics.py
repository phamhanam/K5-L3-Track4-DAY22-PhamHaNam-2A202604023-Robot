"""Depth metrics (KITTI / monodepth2 protocol) and least-squares scale/shift alignment.

Same definitions as the Track 4 robot simulator `track4-sim-resources`
(labs/car_data/depth.py and labs/leg_g1/depth_metrics.py).
"""
import numpy as np

MIN_DEPTH, MAX_DEPTH = 1e-3, 80.0


def valid_mask(gt, min_depth=MIN_DEPTH, max_depth=MAX_DEPTH):
    gt = np.asarray(gt, float)
    with np.errstate(invalid="ignore"):
        return np.isfinite(gt) & (gt > min_depth) & (gt < max_depth)


def depth_metrics(pred, gt, median_scaling=True, min_depth=MIN_DEPTH, max_depth=MAX_DEPTH):
    """Compare a predicted depth map with ground truth on valid GT pixels.

    Valid GT pixel: finite and min_depth < gt < max_depth (0 or NaN = no GT).
    Steps (monodepth2): clip pred to >= min_depth; if median_scaling, multiply pred by
    scale = median(gt) / median(pred); clip pred to [min_depth, max_depth] AFTER scaling.
    Returns abs_rel, sq_rel, rmse, delta1, delta2, delta3 (ratio max(p/g, g/p) < 1.25**k),
    scale (1.0 when median_scaling is False) and pixels (number of valid pixels).
    Raises ValueError for shape mismatch, no valid pixel, or non-finite pred on a valid pixel.
    """
    pred = np.asarray(pred, dtype=np.float64)
    gt = np.asarray(gt, dtype=np.float64)
    if pred.shape != gt.shape:
        raise ValueError(f"Shape mismatch: pred {pred.shape} vs gt {gt.shape}")

    valid = np.isfinite(gt) & (gt > min_depth) & (gt < max_depth)
    pixels = int(np.sum(valid))
    if pixels == 0:
        raise ValueError("No valid GT pixels found.")

    p = pred[valid]
    g = gt[valid]
    if not np.all(np.isfinite(p)):
        raise ValueError("Non-finite prediction on valid GT pixel.")

    p = np.maximum(p, min_depth)
    scale = 1.0
    if median_scaling:
        scale = float(np.median(g) / np.median(p))
        p = p * scale

    p = np.clip(p, min_depth, max_depth)

    diff = p - g
    abs_rel = float(np.mean(np.abs(diff) / g))
    sq_rel = float(np.mean((diff ** 2) / g))
    rmse = float(np.sqrt(np.mean(diff ** 2)))

    ratio = np.maximum(p / g, g / p)
    delta1 = float(np.mean(ratio < 1.25))
    delta2 = float(np.mean(ratio < (1.25 ** 2)))
    delta3 = float(np.mean(ratio < (1.25 ** 3)))

    return {
        "abs_rel": abs_rel,
        "sq_rel": sq_rel,
        "rmse": rmse,
        "delta1": delta1,
        "delta2": delta2,
        "delta3": delta3,
        "scale": float(scale),
        "pixels": pixels,
    }


def fit_scale_shift(pred, gt, space="depth", min_depth=MIN_DEPTH, max_depth=MAX_DEPTH):
    """Least-squares scale s and shift t on valid GT pixels, then return the aligned DEPTH map.

    space='depth':     minimise sum (s * pred + t - gt)^2;       aligned = s * pred + t
    space='disparity': minimise sum (s * pred + t - 1 / gt)^2;   aligned = 1 / (s * pred + t)
    (pred is then an affine-invariant inverse depth, the output of relative models such as
    MiDaS / Depth Anything V2 relative.)
    Aligned depth is clipped to [min_depth, max_depth] (disparity to [1/max_depth, 1/min_depth]).
    Returns (aligned, s, t). If pred is constant on valid pixels, s = 1 and t = mean(target - pred).
    Raises ValueError for an unknown space or no valid pixel.
    """
    if space not in ("depth", "disparity"):
        raise ValueError(f"Unknown space: {space!r}")

    pred = np.asarray(pred, dtype=np.float64)
    gt = np.asarray(gt, dtype=np.float64)
    if pred.shape != gt.shape:
        raise ValueError(f"Shape mismatch: pred {pred.shape} vs gt {gt.shape}")

    valid = np.isfinite(gt) & (gt > min_depth) & (gt < max_depth) & np.isfinite(pred)
    if not np.any(valid):
        raise ValueError("No valid pixel found.")

    p = pred[valid]
    g = gt[valid]
    target = g if space == "depth" else (1.0 / g)

    p_mean = np.mean(p)
    t_mean = np.mean(target)
    dp = p - p_mean
    denom = float(np.sum(dp * dp))

    if denom <= 1e-12:
        s = 1.0
        t = float(np.mean(target - p))
    else:
        s = float(np.sum(dp * (target - t_mean)) / denom)
        t = float(t_mean - s * p_mean)

    raw = s * pred + t
    if space == "depth":
        aligned = np.clip(raw, min_depth, max_depth)
    else:
        disp_clipped = np.clip(raw, 1.0 / max_depth, 1.0 / min_depth)
        aligned = 1.0 / disp_clipped

    return aligned, s, t


def evaluate_all(pred, gt, kind):
    """Score one prediction with every alignment rule (provided).

    kind='depth' (metric or depth-like output) or 'disparity' (relative inverse depth).
    A disparity output is first inverted (1 / pred) for the 'none' and 'median' rows.
    """
    if kind not in ("depth", "disparity"):
        raise ValueError("kind must be 'depth' or 'disparity'")
    pred = np.asarray(pred, float)
    inverted = 1 / np.clip(pred, 1e-6, None)
    as_depth = inverted if kind == "disparity" else pred
    as_disparity = pred if kind == "disparity" else inverted
    rows = {"none": depth_metrics(as_depth, gt, median_scaling=False),
            "median": depth_metrics(as_depth, gt, median_scaling=True)}
    for space, source in (("depth", as_depth), ("disparity", as_disparity)):
        aligned, scale, shift = fit_scale_shift(source, gt, space)
        row = depth_metrics(aligned, gt, median_scaling=False)
        row.update(scale=scale, shift=shift)
        rows[f"lsq_{space}"] = row
    return rows


def xyz_error(pred, gt, K, min_depth=MIN_DEPTH, max_depth=MAX_DEPTH):
    """3D Euclidean error (metres) between the points back-projected from pred and from gt.

    Both points of pixel (v, u) lie on the same ray r = ((u - cx) / fx, (v - cy) / fy, 1), so
    |P_pred - P_gt| = |pred - gt| * ||r||. Scored on valid GT pixels (see valid_mask) where pred is
    finite. Returns {"xyz_median_m", "xyz_p95_m", "pixels"}; raises ValueError for a shape
    mismatch or when no pixel can be scored.
    """
    pred = np.asarray(pred, dtype=np.float64)
    gt = np.asarray(gt, dtype=np.float64)
    K = np.asarray(K, dtype=np.float64)

    if pred.shape != gt.shape:
        raise ValueError(f"Shape mismatch: pred {pred.shape} vs gt {gt.shape}")

    mask = np.isfinite(gt) & (gt > min_depth) & (gt < max_depth) & np.isfinite(pred)
    pixels = int(np.sum(mask))
    if pixels == 0:
        raise ValueError("No pixel can be scored.")

    H, W = gt.shape
    fx, fy = K[0, 0], K[1, 1]
    cx, cy = K[0, 2], K[1, 2]

    u_grid = np.broadcast_to(np.arange(W, dtype=np.float64)[None, :], (H, W))
    v_grid = np.broadcast_to(np.arange(H, dtype=np.float64)[:, None], (H, W))

    rx = (u_grid[mask] - cx) / fx
    ry = (v_grid[mask] - cy) / fy
    ray_norm = np.sqrt(rx * rx + ry * ry + 1.0)

    err = np.abs(pred[mask] - gt[mask]) * ray_norm
    return {
        "xyz_median_m": float(np.median(err)),
        "xyz_p95_m": float(np.percentile(err, 95)),
        "pixels": pixels,
    }
