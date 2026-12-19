import os
import math
import cv2
import numpy as np
from helper_function import arrowdraw  # this uses OpenCV BGR drawing


VIDEO_IN = "monkey.avi"
VIDEO_OUT = "outputs/monkey_out.avi"
SAVE_DEBUG_FRAMES = False

# Block matching
k = 9                      
block_size = 2 * k + 1
stride = block_size 
search_radius = 10

# SSD filtering 
use_percentile_thresholds = True
tmin_pct = 60
tmax_pct = 80
manual_Tmin = 0.0
manual_Tmax = 1e9

# Extra denoise filters that I added
VAR_THRESH = 15.0 
MIN_MAG = 3.0   



HSV_BLUE_LOWER = (90,  50,  40)  
HSV_BLUE_UPPER = (140, 255, 255)
BLUE_DOMINANCE = 0.60           
MASK_MORPH_ITERS = 1       

# This was to test on the first few blocks. None means it runs on the whole video
process_first_n_pairs = None



# Helpers
def read_video_frames(path):
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        raise FileNotFoundError(f"Cannot open video: {path}")
    fps = cap.get(cv2.CAP_PROP_FPS)
    frames = []
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frames.append(frame)
    cap.release()
    return frames, fps


def to_blue_mask(bgr):
    """Return boolean mask where pixels are BLUE (True=blue)."""
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv, HSV_BLUE_LOWER, HSV_BLUE_UPPER)
    if MASK_MORPH_ITERS > 0:
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, k, iterations=MASK_MORPH_ITERS)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, k, iterations=MASK_MORPH_ITERS)
    return (mask > 0)


def patch_variance(p):
    g = cv2.cvtColor(p, cv2.COLOR_BGR2GRAY)
    return float(g.var())


def ssd_rgb(patch_a, patch_b):
    diff = patch_a.astype(np.int32) - patch_b.astype(np.int32)
    return int(np.sum(diff * diff))


def compute_motion_vectors(frame_i, frame_ip1, blue_i, k, stride, search_radius):
    """
    blue_i: boolean mask (True=blue) for frame_i
    Returns:
      vectors: (ny, nx, 2)
      sqrt_ssd: (ny, nx)
      centroids, matches: flat lists (x,y)
      keep_blue: (ny, nx) bool saying if the centroid is blue (for draw suppression)
    """
    h, w, _ = frame_i.shape
    ys = list(range(k, h - k, stride))
    xs = list(range(k, w - k, stride))
    ny, nx = len(ys), len(xs)

    vectors = np.zeros((ny, nx, 2), dtype=np.float32)
    sqrt_ssd = np.zeros((ny, nx), dtype=np.float32)
    centroids, matches = [], []
    keep_blue = np.zeros((ny, nx), dtype=bool)

    for j, cy in enumerate(ys):
        for i, cx in enumerate(xs):
            # Skip if centroid sits on blue
            if blue_i[cy, cx]:
                # mark as invalid
                vectors[j, i] = 0.0
                sqrt_ssd[j, i] = np.inf
                centroids.append((cx, cy))
                matches.append((cx, cy))
                keep_blue[j, i] = True
                continue

            src = frame_i[cy - k: cy + k + 1, cx - k: cx + k + 1, :]
            # Skip blocks dominated by blue
            blue_patch = blue_i[cy - k: cy + k + 1, cx - k: cx + k + 1]
            blue_ratio = blue_patch.mean()
            if blue_ratio >= BLUE_DOMINANCE:
                vectors[j, i] = 0.0
                sqrt_ssd[j, i] = np.inf
                centroids.append((cx, cy))
                matches.append((cx, cy))
                continue

            # Skip blocks with very flat texture
            if patch_variance(src) < VAR_THRESH:
                vectors[j, i] = 0.0
                sqrt_ssd[j, i] = np.inf
                centroids.append((cx, cy))
                matches.append((cx, cy))
                continue

            # Search window in next frame
            y0 = max(cy - search_radius, k)
            y1 = min(cy + search_radius, h - k - 1)
            x0 = max(cx - search_radius, k)
            x1 = min(cx + search_radius, w - k - 1)

            best_ssd = None
            best_xp, best_yp = cx, cy

            for yp in range(y0, y1 + 1):
                for xp in range(x0, x1 + 1):
                    cand = frame_ip1[yp - k: yp + k + 1, xp - k: xp + k + 1, :]
                    val = ssd_rgb(src, cand)
                    if (best_ssd is None) or (val < best_ssd):
                        best_ssd = val
                        best_xp, best_yp = xp, yp

            dx = float(best_xp - cx)
            dy = float(best_yp - cy)
            vectors[j, i, 0] = dx
            vectors[j, i, 1] = dy
            sqrt_ssd[j, i] = math.sqrt(float(best_ssd))
            centroids.append((cx, cy))
            matches.append((best_xp, best_yp))

    return vectors, sqrt_ssd, centroids, matches, keep_blue


def filter_by_ssd(sqrt_ssd, use_pct=True, tmin_pct=20, tmax_pct=80, manual=(0.0, 1e9)):
    vals = sqrt_ssd.flatten()
    finite = np.isfinite(vals)
    if not np.any(finite):
        return np.zeros_like(sqrt_ssd, dtype=bool), 0.0, 0.0
    vals = vals[finite]
    if use_pct:
        Tmin = float(np.percentile(vals, tmin_pct))
        Tmax = float(np.percentile(vals, tmax_pct))
    else:
        Tmin, Tmax = manual
    keep = (sqrt_ssd >= Tmin) & (sqrt_ssd <= Tmax) & np.isfinite(sqrt_ssd)
    return keep, Tmin, Tmax


def overlay_arrows(frame, centroids, matches, keep_mask, nx, ny, blue_mask):
    img = frame.copy()
    idx = 0
    for j in range(ny):
        for i in range(nx):
            if keep_mask[j, i]:
                (cx, cy) = centroids[idx]
                (xp, yp) = matches[idx]

                # do not draw if centroid is on blue
                if blue_mask[cy, cx]:
                    idx += 1
                    continue

                # drop tiny vectors
                if math.hypot(xp - cx, yp - cy) < MIN_MAG:
                    idx += 1
                    continue

                img = arrowdraw(img, int(cx), int(cy), int(xp), int(yp))
            idx += 1
    return img


def ensure_dir(p):
    if not os.path.exists(p):
        os.makedirs(p, exist_ok=True)



# Main
def main():
    ensure_dir("outputs")
    frames, fps = read_video_frames(VIDEO_IN)
    if len(frames) < 2:
        raise RuntimeError("Video must have at least 2 frames.")

    blue_masks = [to_blue_mask(f) for f in frames]

    h, w, _ = frames[0].shape
    fourcc = cv2.VideoWriter_fourcc(*"XVID")
    writer = cv2.VideoWriter(VIDEO_OUT, fourcc, fps, (w, h))

    last_index = len(frames) - 1
    if process_first_n_pairs is not None:
        last_index = min(last_index, process_first_n_pairs)

    for i in range(0, last_index):
        F_i   = frames[i]
        F_ip1 = frames[i + 1]

        vectors, sqrtssd, centroids, matches, keep_blue = compute_motion_vectors(
            F_i, F_ip1, blue_masks[i], k=k, stride=stride, search_radius=search_radius
        )

        ny, nx = sqrtssd.shape
        keep_ssd, Tmin, Tmax = filter_by_ssd(
            sqrtssd,
            use_pct=use_percentile_thresholds,
            tmin_pct=tmin_pct,
            tmax_pct=tmax_pct,
            manual=(manual_Tmin, manual_Tmax),
        )
        keep = keep_ssd & (~keep_blue)

        overlay = overlay_arrows(F_i, centroids, matches, keep, nx, ny, blue_masks[i])

        info = f"k={k} bs={2*k+1} stride={stride} R={search_radius} sqrtSSD[{Tmin:.1f},{Tmax:.1f}]"
        cv2.putText(overlay, info, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 200, 255), 2, cv2.LINE_AA)

        writer.write(overlay)
        if SAVE_DEBUG_FRAMES:
            cv2.imwrite(f"outputs/frame_{i:05d}.png", overlay)

    writer.release()
    print(f"Done. Wrote {last_index} frames with arrows to: {VIDEO_OUT}")


if __name__ == "__main__":
    main()

# AI Declaration: I used ChatGPT 5 to format my md file and to fix bugs in my code. All ideas and implementation is my original work. 
