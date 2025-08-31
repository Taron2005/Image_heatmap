# stitch_by_prefix.py
#
# 1) Collect images by prefix P1..P5
# 2) For each prefix: vertical stitch upward (fixed overlap, seam-cut, no blur)
# 3) Stitch the 5 vertical mosaics horizontally (configurable overlap)
#
# Default assumptions:
#   - Vertical overlap between consecutive frames (same camera): 410 px
#   - Horizontal overlap between cameras: set H_OV below (0 if unknown)
#
# Requirements: OpenCV (cv2), NumPy
# Input: heatmap PNGs, e.g. ".../relief_outputs/*__heatmap_mushrooms_on_flat_bg.png"

import os, re, glob
from typing import List, Dict, Tuple, Literal, Optional
import numpy as np
import cv2

# ================== CONFIG ==================
IMAGES_DIR   = r"./relief_outputs"
GLOB_PATTERN = "*__heatmap_mushrooms_on_flat_bg.png"
OUTPUT_PATH  = r"./relief_outputs/__stitched_by_prefix.png"

GROUP_PREFIXES = ["P1", "P2", "P3", "P4", "P5"]

# Overlaps
V_OV = 410   # vertical overlap between consecutive frames in the same group (P1 timeline)
H_OV = 240     # horizontal overlap between group mosaics (set to your cross-camera overlap if known, e.g., 70)

# Blending & alignment
EXPOSURE_MATCH = True
MICRO_ALIGN    = True
MAX_SHIFT_PX   = 5           # clamp micro-alignment shift (px)
SEAM_FEATHER_PX = 1          # tiny feather ON the seam path to hide jaggies (0..3)

# Optional diagnostics
SAVE_DIAGNOSTICS = False
DIAG_DIR = r"./relief_outputs/diagnostics"
os.makedirs(DIAG_DIR, exist_ok=True)
# ===========================================


# ---------- Utils ----------
def natural_key(name: str):
    # numeric-aware sorter
    return [int(t) if t.isdigit() else t.lower() for t in re.split(r'(\d+)', name)]

def find_group_token(basename: str) -> Optional[str]:
    # match P1..P5 anywhere at the start or before an underscore
    m = re.search(r"\b(P[1-5])\b", basename)
    if m:
        return m.group(1)
    # fallbacks if names like "P1_..." at the beginning
    m = re.match(r"(P[1-5])[_\-\.]", basename)
    return m.group(1) if m else None

def load_paths_grouped(folder: str, pattern: str, groups: List[str]) -> Dict[str, List[str]]:
    paths = glob.glob(os.path.join(folder, pattern))
    if not paths:
        raise FileNotFoundError(f"No images found in {folder} matching {pattern}")
    buckets: Dict[str, List[str]] = {g: [] for g in groups}
    for p in paths:
        base = os.path.basename(p)
        g = find_group_token(base)
        if g in buckets:
            buckets[g].append(p)
    # sort each bucket in natural (numeric) order of full basename
    for g in buckets:
        buckets[g].sort(key=lambda s: natural_key(os.path.basename(s)))
    # prune empty groups
    return {g: buckets[g] for g in groups if buckets[g]}

def read_images(paths: List[str]) -> List[np.ndarray]:
    imgs: List[np.ndarray] = []
    for p in paths:
        im = cv2.imread(p, cv2.IMREAD_COLOR)
        if im is None:
            raise FileNotFoundError(p)
        imgs.append(im)
    # verify equal size
    h0, w0 = imgs[0].shape[:2]
    for i, im in enumerate(imgs):
        if im.shape[:2] != (h0, w0):
            raise ValueError(f"Image {i} size {im.shape[:2]} != {(h0, w0)}")
    return imgs


# ---------- Exposure matching (LAB, L channel) ----------
def lab_exposure_match(prev_img: np.ndarray, next_img: np.ndarray,
                       axis: Literal["horizontal","vertical"], ov: int) -> np.ndarray:
    if ov <= 0:
        return next_img
    src = next_img.copy()
    if axis == "vertical":
        a = prev_img[:ov, :]  # top of prev
        b = src[-ov:, :]      # bottom of next
    else:
        a = prev_img[:, -ov:]
        b = src[:, :ov]

    La = cv2.cvtColor(a, cv2.COLOR_BGR2LAB)[:, :, 0].astype(np.float32)
    Lb = cv2.cvtColor(b, cv2.COLOR_BGR2LAB)[:, :, 0].astype(np.float32)
    ma, sa = float(La.mean()), float(La.std() + 1e-6)
    mb, sb = float(Lb.mean()), float(Lb.std() + 1e-6)

    gain, bias = sa / sb, (ma - (sa / sb) * mb)
    L_full = cv2.cvtColor(src, cv2.COLOR_BGR2LAB).astype(np.float32)
    if axis == "vertical":
        L_full[-ov:, :, 0] = np.clip(gain * L_full[-ov:, :, 0] + bias, 0, 255)
    else:
        L_full[:, :ov, 0] = np.clip(gain * L_full[:, :ov, 0] + bias, 0, 255)
    return cv2.cvtColor(L_full.astype(np.uint8), cv2.COLOR_LAB2BGR)


# ---------- Micro alignment (phase correlation) ----------
def micro_align(prev_img: np.ndarray, next_img: np.ndarray,
                axis: Literal["horizontal","vertical"], ov: int, max_shift: int) -> np.ndarray:
    if ov <= 0:
        return next_img
    src = next_img.copy()
    if axis == "vertical":
        a = prev_img[:ov, :]  # top of prev
        b = src[-ov:, :]      # bottom of next
    else:
        a = prev_img[:, -ov:]
        b = src[:, :ov]

    aG = cv2.cvtColor(a, cv2.COLOR_BGR2GRAY).astype(np.float32)
    bG = cv2.cvtColor(b, cv2.COLOR_BGR2GRAY).astype(np.float32)
    win = cv2.createHanningWindow((aG.shape[1], aG.shape[0]), cv2.CV_32F)
    aG *= win; bG *= win

    (shift_y, shift_x), _ = cv2.phaseCorrelate(aG, bG)
    dy = int(np.clip(-shift_y, -max_shift, max_shift))
    dx = int(np.clip(-shift_x, -max_shift, max_shift))
    if dy == 0 and dx == 0:
        return src
    M = np.float32([[1, 0, dx], [0, 1, dy]])
    return cv2.warpAffine(src, M, (src.shape[1], src.shape[0]),
                          flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)


# ---------- Seam-cut blending (sharp, minimal blur) ----------
def lab_cost(a_bgr: np.ndarray, b_bgr: np.ndarray) -> np.ndarray:
    La = cv2.cvtColor(a_bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
    Lb = cv2.cvtColor(b_bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
    d  = La - Lb
    return np.linalg.norm(d, axis=2) + 1e-3  # (H,W) cost

def seam_path_horizontal(cost: np.ndarray) -> np.ndarray:
    """Minimal path left->right; returns y[x] (used for vertical overlap)."""
    H, W = cost.shape
    dp   = np.empty_like(cost, dtype=np.float32)
    back = np.zeros((H, W), dtype=np.int8)
    dp[:, 0] = cost[:, 0]
    for x in range(1, W):
        prev = dp[:, x-1]
        best = prev.copy()
        move = np.zeros(H, np.int8)
        up   = np.r_[prev[0], prev[:-1]]
        down = np.r_[prev[1:], prev[-1]]
        m = up < best;   best[m] = up[m];   move[m] = -1
        m = down < best; best[m] = down[m]; move[m] = +1
        dp[:, x] = cost[:, x] + best
        back[:, x] = move
    y = int(np.argmin(dp[:, -1]))
    path = np.empty(W, np.int32); path[-1] = y
    for x in range(W-1, 0, -1):
        y = max(0, min(H-1, y + int(back[y, x])))
        path[x-1] = y
    return path

def seam_path_vertical(cost: np.ndarray) -> np.ndarray:
    """Minimal path top->bottom; returns x[y] (used for horizontal overlap)."""
    H, W = cost.shape
    dp   = np.empty_like(cost, dtype=np.float32)
    back = np.zeros((H, W), dtype=np.int8)
    dp[0, :] = cost[0, :]
    for y in range(1, H):
        prev = dp[y-1, :]
        best = prev.copy()
        move = np.zeros(W, np.int8)
        left  = np.r_[prev[0], prev[:-1]]
        right = np.r_[prev[1:], prev[-1]]
        m = left < best;  best[m] = left[m];  move[m] = -1
        m = right < best; best[m] = right[m]; move[m] = +1
        dp[y, :] = cost[y, :] + best
        back[y, :] = move
    x = int(np.argmin(dp[-1, :]))
    path = np.empty(H, np.int32); path[-1] = x
    for y in range(H-1, 0, -1):
        x = max(0, min(W-1, x + int(back[y, x])))
        path[y-1] = x
    return path

def seamcut_blend_overlap(dst: np.ndarray, src: np.ndarray,
                          axis: Literal["horizontal","vertical"], ov: int,
                          feather_px: int = 1) -> np.ndarray:
    """
    Replace overlap with a seam-cut composite (no global blur).
    Returns the non-overlap head of src to prepend for upward.
    """
    if ov <= 0:
        return src
    if axis == "vertical":
        dst_ov = dst[:ov, :, :]
        src_ov = src[-ov:, :, :]
        head   = src[:-ov, :, :]
        cost   = lab_cost(dst_ov, src_ov)
        path   = seam_path_horizontal(cost)  # y[x]
        H, W   = cost.shape
        mask   = np.zeros((H, W), np.float32)
        for x in range(W):
            y = path[x]
            mask[:y, x] = 1.0  # Src on upper side
    else:
        dst_ov = dst[:, -ov:, :]
        src_ov = src[:, :ov, :]
        tail   = src[:, ov:, :]
        cost   = lab_cost(dst_ov, src_ov)
        path   = seam_path_vertical(cost)    # x[y]
        H, W   = cost.shape
        mask   = np.zeros((H, W), np.float32)
        for y in range(H):
            x = path[y]
            mask[y, x:] = 1.0

    if feather_px > 0:
        k = feather_px * 2 + 1
        mask = cv2.GaussianBlur(mask, (k, k), 0, borderType=cv2.BORDER_REPLICATE)

    blended = (1.0 - mask[..., None]) * dst_ov.astype(np.float32) + mask[..., None] * src_ov.astype(np.float32)
    blended = np.clip(blended, 0, 255).astype(np.uint8)

    if axis == "vertical":
        dst[:ov, :, :] = blended
        return head
    else:
        dst[:, -ov:, :] = blended
        return tail


# ---------- Stitch helpers ----------
def stitch_linear(images: List[np.ndarray],
                  axis: Literal["horizontal","vertical"],
                  ov: int,
                  exposure_match: bool = True,
                  micro_align_on: bool = True,
                  seam_feather_px: int = 1) -> np.ndarray:
    """Fixed-overlap linear stitch with seam-cut blending."""
    H, W = images[0].shape[:2]
    N = len(images)
    if axis == "vertical":
        # Upward: start with bottom image, prepend heads
        out = images[0].copy()
        for i in range(1, N):
            src = images[i]
            if exposure_match: src = lab_exposure_match(out, src, "vertical", ov)
            if micro_align_on: src = micro_align(out, src, "vertical", ov, MAX_SHIFT_PX)
            head = seamcut_blend_overlap(out, src, "vertical", ov, seam_feather_px)
            h_non = head.shape[0]
            new_out = np.zeros((h_non + out.shape[0], W, 3), np.uint8)
            new_out[:h_non, :] = head
            new_out[h_non:, :] = out
            out = new_out
        return out
    else:
        # Horizontal: original left-to-right
        out_w = W * N - ov * (N - 1)
        out = np.zeros((H, out_w, 3), np.uint8)
        x = 0
        out[:, x:x+W] = images[0]; x += W
        for i in range(1, N):
            src = images[i]
            if exposure_match: src = lab_exposure_match(out[:, :x], src, "horizontal", ov)
            if micro_align_on: src = micro_align(out[:, :x], src, "horizontal", ov, MAX_SHIFT_PX)
            tail = seamcut_blend_overlap(out[:, :x], src, "horizontal", ov, seam_feather_px)
            w_non = tail.shape[1]
            out[:, x:x+w_non] = tail
            x += w_non
        return out


# ---------- Main pipeline ----------
def main():
    grouped_paths = load_paths_grouped(IMAGES_DIR, GLOB_PATTERN, GROUP_PREFIXES)
    if not grouped_paths:
        print("No P1..P5 groups found."); return

    # 1) Vertical mosaics for each group (upward)
    group_mosaics: List[Tuple[str, np.ndarray]] = []
    base_w = base_h = None
    for g in GROUP_PREFIXES:
        paths = grouped_paths.get(g, [])
        if not paths:
            continue
        print(f"[{g}] {len(paths)} frames")
        imgs = read_images(paths)
        if base_w is None:
            base_h, base_w = imgs[0].shape[:2]
        # vertical stitch inside the group upward
        if len(imgs) == 1:
            mosaic = imgs[0]
        else:
            mosaic = stitch_linear(imgs, "vertical", V_OV,
                                   exposure_match=EXPOSURE_MATCH,
                                   micro_align_on=MICRO_ALIGN,
                                   seam_feather_px=SEAM_FEATHER_PX)
        group_mosaics.append((g, mosaic))

    if not group_mosaics:
        print("Nothing to stitch after grouping."); return

    # 2) Equalize heights across group mosaics (crop bottom to min height)
    min_h = min(m.shape[0] for _, m in group_mosaics)
    for i, (g, m) in enumerate(group_mosaics):
        if m.shape[0] != min_h:
            group_mosaics[i] = (g, m[:min_h, :, :])

    # 3) Order by P-number and stitch horizontally
    group_mosaics.sort(key=lambda kv: int(kv[0][1]))  # P1..P5 -> 1..5
    mosaics_only = [m for _, m in group_mosaics]

    if len(mosaics_only) == 1:
        final_img = mosaics_only[0]
    else:
        final_img = stitch_linear(mosaics_only, "horizontal", H_OV,
                                  exposure_match=EXPOSURE_MATCH,
                                  micro_align_on=MICRO_ALIGN,
                                  seam_feather_px=SEAM_FEATHER_PX)

    cv2.imwrite(OUTPUT_PATH, final_img)
    print("Saved ->", OUTPUT_PATH)

if __name__ == "__main__":
    main()