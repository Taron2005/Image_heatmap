# depth_heatmap_global.py
# Global, consistent heatmaps:
# - One global (lo, hi) percentile window for all frames
# - One global weighted histogram -> LUT applied once
# - No per-frame equalization (prevents tone jumps)
# - NaN/Inf safe

import os, glob
import numpy as np
import cv2

# ===== CONFIG =====
INPUT_DIR  = r"./Photo5.2_640"
OUTPUT_DIR = r"./relief_outputs"
os.makedirs(OUTPUT_DIR, exist_ok=True)

# Input units: .npy values are in 0.1 mm -> divide by 100 to get cm
MIN_DEPTH_CM, MAX_DEPTH_CM = 0.0, 60.0

# Global contrast window (percentiles on all data)
P_LOW, P_HIGH   = 2.0, 98.0

# Weighting to emphasize near/shallower when building the global LUT
WEIGHT_ALPHA    = 3.5
WEIGHT_BETA     = 1.7

# Denoise before mapping (0 to disable; odd >=3)
MEDIAN_KSIZE    = 3

# Mushroom/ground masking
THRESH_MODE   = "percentile"   # "auto" | "absolute" | "percentile"
THRESH_ABS_CM = 24.3
THRESH_PCT    = 38.0
DELTA_CM      = 3.7

# Colors (BGR)
BACKGROUND_COLOR_BGR = (203, 251, 253)
INVALID_GRAY_BGR     = (160, 160, 160)
SAVE_MASK            = True

# Optional local contrast after the GLOBAL LUT (default OFF to avoid pops)
APPLY_CLAHE          = False
CLAHE_CLIP           = 2.0
CLAHE_TILE           = (8, 8)
# ==================

def to_cm_from_tenth_mm(depth_raw: np.ndarray) -> np.ndarray:
    d = depth_raw.astype(np.float32) / 100.0
    d[(~np.isfinite(d)) | (d <= 0.0)] = np.nan
    return np.clip(d, MIN_DEPTH_CM, MAX_DEPTH_CM)

def denoise_depth(depth_cm: np.ndarray) -> np.ndarray:
    d = depth_cm.copy()
    if MEDIAN_KSIZE and MEDIAN_KSIZE >= 3 and (MEDIAN_KSIZE % 2 == 1):
        nan_mask = np.isnan(d)
        # fill NaNs with robust median to run medianBlur safely
        fill_val = np.nanmedian(d)
        if not np.isfinite(fill_val):
            fill_val = MAX_DEPTH_CM
        tmp = d.copy()
        tmp[nan_mask] = fill_val
        tmp_u16 = np.clip(tmp * 100.0, 0, 65535).astype(np.uint16)
        tmp_u16 = cv2.medianBlur(tmp_u16, MEDIAN_KSIZE)
        d = tmp_u16.astype(np.float32) / 100.0
        d[nan_mask] = np.nan
    return d

def global_stats(npy_paths, sample_cap=300_000, seed=42):
    """Compute global (lo, hi) and a single weighted LUT on all frames."""
    rng = np.random.default_rng(seed)
    pool = []
    for p in npy_paths:
        d = to_cm_from_tenth_mm(np.load(p))
        v = d[np.isfinite(d)]
        if v.size == 0:
            continue
        # modest downsample to control memory but keep distribution
        step = max(1, v.size // 200_000)
        pool.append(v[::step])
    if not pool:
        # fallback window and identity LUT
        return 0.0, 1.0, np.arange(256, dtype=np.uint8)

    allv = np.concatenate(pool)
    if allv.size > sample_cap:
        idx = rng.choice(allv.size, sample_cap, replace=False)
        allv = allv[idx]

    lo = float(np.percentile(allv, P_LOW))
    hi = float(np.percentile(allv, P_HIGH))
    hi = max(hi, lo + 1e-6)

    # Build weighted histogram on globally normalized values
    x = np.clip((allv - lo) / (hi - lo), 0.0, 1.0)
    u8 = (x * 255.0 + 0.5).astype(np.uint8)
    inv = 1.0 - x
    w   = 1.0 + WEIGHT_ALPHA * (inv ** WEIGHT_BETA)
    hist = np.bincount(u8, weights=w, minlength=256).astype(np.float64)
    cdf  = hist.cumsum()
    cdf /= (cdf[-1] + 1e-9)
    lut  = np.floor(255.0 * cdf).astype(np.uint8)
    return lo, hi, lut

def base_gray_global(depth_cm: np.ndarray, lo: float, hi: float):
    """Return globally normalized [0..255] gray and valid mask. No per-image equalization."""
    d = denoise_depth(depth_cm)
    valid = np.isfinite(d)
    # normalize with the global lo/hi
    x = (d - lo) / (hi - lo + 1e-6)
    # sanitize and clip
    x = np.nan_to_num(x, nan=0.0, posinf=1.0, neginf=0.0)
    x = np.clip(x, 0.0, 1.0)
    u8 = (x * 255.0 + 0.5).astype(np.uint8)  # SAFE: no NaNs here
    return u8, valid

def compute_mushroom_mask(depth_cm: np.ndarray) -> np.ndarray:
    d = denoise_depth(depth_cm)
    valid = np.isfinite(d)
    if THRESH_MODE == "absolute":
        thr = float(THRESH_ABS_CM)
    elif THRESH_MODE == "percentile":
        thr = float(np.nanpercentile(d, THRESH_PCT)) if valid.any() else MAX_DEPTH_CM
    else:
        ground = float(np.nanpercentile(d, THRESH_PCT)) if valid.any() else MAX_DEPTH_CM
        thr = max(MIN_DEPTH_CM, ground - DELTA_CM)
    mask = (d <= thr) & valid
    m = (mask.astype(np.uint8) * 255)
    k = np.ones((3,3), np.uint8)
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN,  k, iterations=1)
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, k, iterations=1)
    return m

def colorize_turbo(gray_u8: np.ndarray, valid: np.ndarray) -> np.ndarray:
    heat = cv2.applyColorMap(gray_u8, cv2.COLORMAP_TURBO)
    heat[~valid] = INVALID_GRAY_BGR
    return heat

def main():
    files = sorted(glob.glob(os.path.join(INPUT_DIR, "*.npy")))
    if not files:
        print("No .npy files found"); return
    print(f"Found {len(files)} depth maps")

    lo, hi, LUT = global_stats(files)
    print(f"Global stretch: lo={lo:.3f} cm, hi={hi:.3f} cm; global LUT built")

    clahe = cv2.createCLAHE(clipLimit=CLAHE_CLIP, tileGridSize=CLAHE_TILE) if APPLY_CLAHE else None

    for p in files:
        name = os.path.splitext(os.path.basename(p))[0]
        depth_cm = to_cm_from_tenth_mm(np.load(p))

        # 1) globally-normalized gray
        g_norm, valid = base_gray_global(depth_cm, lo, hi)

        # 2) apply the SINGLE global LUT (no per-image equalization)
        g_eq = LUT[g_norm]

        # 3) (optional) very mild CLAHE AFTER global LUT
        if clahe is not None:
            g_eq = clahe.apply(g_eq)

        # 4) colorize and compose with mask/background
        heat_bgr = colorize_turbo(g_eq, valid)
        mush_mask = compute_mushroom_mask(depth_cm)
        if SAVE_MASK:
            cv2.imwrite(os.path.join(OUTPUT_DIR, f"{name}__mushroom_mask.png"), mush_mask)

        h, w = g_eq.shape
        final_bgr = np.empty((h, w, 3), np.uint8)
        final_bgr[:] = BACKGROUND_COLOR_BGR
        final_bgr[~valid] = INVALID_GRAY_BGR
        final_bgr[mush_mask > 0] = heat_bgr[mush_mask > 0]

        cv2.imwrite(os.path.join(OUTPUT_DIR, f"{name}__heatmap_mushrooms_on_flat_bg.png"), final_bgr)

    print("Done. Saved to:", OUTPUT_DIR)

if __name__ == "__main__":
    main()
