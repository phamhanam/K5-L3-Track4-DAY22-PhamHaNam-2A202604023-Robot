"""Rectified stereo: OpenCV semi-global block matching (SGBM) and disparity -> depth.

SGBM (Hirschmüller 2008) matches blocks along the same image row and adds a smoothness cost:
P1 penalises a disparity change of 1 px between neighbours, P2 larger jumps (P2 > P1).
OpenCV returns fixed-point disparity (16 x pixels); divide by 16. Invalid matches come out
negative. Parameter guide: https://docs.opencv.org/4.x/d2/d85/classcv_1_1StereoSGBM.html
"""
import numpy as np

BASELINE = 0.12   # metres, a small head-mounted stereo rig


def sgbm(left, right, num_disparities=32, block_size=5, uniqueness=10):
    """Disparity in pixels (float32, NaN where SGBM found no valid match). Provided code."""
    import cv2  # opencv-python-headless
    if num_disparities % 16 or block_size % 2 == 0 or not 1 <= block_size <= 11:
        raise ValueError("num_disparities must be a multiple of 16 and block_size odd in 1..11")
    to_gray = (lambda im: cv2.cvtColor(im, cv2.COLOR_RGB2GRAY) if im.ndim == 3 else im)
    channels = 1
    matcher = cv2.StereoSGBM_create(minDisparity=0, numDisparities=num_disparities, blockSize=block_size,
                                    P1=8 * channels * block_size ** 2, P2=32 * channels * block_size ** 2,
                                    disp12MaxDiff=1, uniquenessRatio=uniqueness, speckleWindowSize=50,
                                    speckleRange=2, mode=cv2.STEREO_SGBM_MODE_SGBM)
    disparity = matcher.compute(to_gray(left), to_gray(right)).astype(np.float32) / 16.0
    disparity[disparity <= 0] = np.nan
    return disparity


def disparity_to_depth(disparity, focal_px, baseline=BASELINE):
    """Depth z = f * B / d for a rectified pair (f in pixels, B in metres, d in pixels).

    Pixels with d <= 0 or non-finite d have no depth: return NaN there. Output is float.
    """
    d = np.asarray(disparity, dtype=np.float64)
    depth = np.full(d.shape, np.nan, dtype=np.float64)
    valid = np.isfinite(d) & (d > 0.0)
    depth[valid] = (float(focal_px) * float(baseline)) / d[valid]
    return depth
