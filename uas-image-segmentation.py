import os
import json
import math
from typing import List, Dict, Tuple
import numpy as np
import cv2

# ======================
# ====== CONFIG =========
# ======================

# Priority weights (from the assignment)
SHAPE_WEIGHTS = {
    "star": 3,
    "triangle": 2,
    "square": 1,
}

EMERGENCY_WEIGHTS = {
    "red": 3,     # severe
    "yellow": 2,  # mild
    "green": 1,   # safe
}

# Rescue pad capacities (order matters for final output: [blue, pink, grey])
PAD_ORDER = ["blue", "pink", "grey"]
PAD_CAPACITY = {
    "blue": 4,
    "pink": 3,
    "grey": 2,
}

# Score weights
SCORE_WEIGHTS = {
    "priority": 100.0,
    "distance": 10.0,  # multiplied by (1 - normalized_distance)
}

# Extra weight for emergency to break ties in favor of higher emergency if priority ties
EMERGENCY_TIE_BONUS = 0.01

# Paths
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
INPUT_DIR = os.path.join(BASE_DIR, "input_images")
OUTPUT_DIR = os.path.join(BASE_DIR, "outputs")
os.makedirs(OUTPUT_DIR, exist_ok=True)

# ==========================
# === Utility Functions ====
# ==========================

def to_python_type(obj):
    """Convert NumPy types to normal Python types so they can be JSON-serialized."""
    if isinstance(obj, (np.integer,)):
        return int(obj)
    elif isinstance(obj, (np.floating,)):
        return float(obj)
    elif isinstance(obj, (np.ndarray,)):
        return obj.tolist()
    elif isinstance(obj, dict):
        return {k: to_python_type(v) for k, v in obj.items()}
    elif isinstance(obj, list):
        return [to_python_type(v) for v in obj]
    else:
        return obj

def to_hsv(img_bgr: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)

def image_diagonal(img: np.ndarray) -> float:
    h, w = img.shape[:2]
    return math.hypot(h, w)

def draw_label(img, text, org, scale=0.5, thickness=1):
    cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, (0,0,0), thickness+2, cv2.LINE_AA)
    cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, (255,255,255), thickness, cv2.LINE_AA)

# ================================
# === 1) Ocean/Land Segmentation =
# ================================

def segment_ocean_land(bgr: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Return (mask_ocean, overlay_img). Ocean is blue-ish in HSV."""
    hsv = to_hsv(bgr)
    # Blue range in HSV (OpenCV H: 0..179). Tune if needed for your images.
    lower_blue = np.array([90, 80, 50], dtype=np.uint8)
    upper_blue = np.array([130, 255, 255], dtype=np.uint8)
    ocean_mask = cv2.inRange(hsv, lower_blue, upper_blue)

    # Land is simply "not ocean"
    land_mask = cv2.bitwise_not(ocean_mask)

    # Build overlay
    overlay = bgr.copy()
    ocean_overlay = np.zeros_like(bgr)
    land_overlay = np.zeros_like(bgr)

    # Color tints (BGR): ocean -> cyan-ish, land -> brown-ish
    ocean_overlay[:] = (255, 255, 0)   # light cyan
    land_overlay[:]  = (42, 42, 165)   # brown-ish

    overlay = cv2.addWeighted(overlay, 1.0, cv2.bitwise_and(ocean_overlay, ocean_overlay, mask=ocean_mask), 0.35, 0)
    overlay = cv2.addWeighted(overlay, 1.0, cv2.bitwise_and(land_overlay, land_overlay, mask=land_mask), 0.35, 0)
    return ocean_mask, overlay

# ====================================
# === 2) Detect Pads (3 circles) =====
# ====================================

def classify_pad_color(hsv_img: np.ndarray, center: Tuple[int,int]) -> str:
    """Classify pad as blue / pink / grey based on HSV at center."""
    x, y = center
    h, s, v = hsv_img[y, x]
    # Grey: low saturation
    if s < 40 and v > 60:
        return "grey"
    # Blue
    if 90 <= h <= 130:
        return "blue"
    # Pink / Magenta (wraps near high H)
    if 140 <= h <= 175 or h <= 10:
        # red hue sometimes hits near 0; pads are pink/magenta; this range works for synthetic pads
        return "pink"
    # Fallback: choose closest by hue
    hues = {"blue": 110, "pink": 160, "grey": None}
    if hues["grey"] is None:
        return "grey"
    best = min(hues.items(), key=lambda kv: abs(kv[1]-h) if kv[1] is not None else 999)
    return best[0]

def detect_pads(bgr: np.ndarray) -> List[Dict]:
    """Detect circular pads via HoughCircles and classify their color."""
    out = []
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    gray = cv2.medianBlur(gray, 5)

    rows = gray.shape[0]
    # Hough parameters may need tuning depending on image resolution
    circles = cv2.HoughCircles(
        gray, cv2.HOUGH_GRADIENT, dp=1.2, minDist=rows/8,
        param1=100, param2=30, minRadius=10, maxRadius=0
    )

    hsv = to_hsv(bgr)

    if circles is not None:
        circles = np.uint16(np.around(circles[0, :]))
        for (x, y, r) in circles:
            label = classify_pad_color(hsv, (x, y))
            out.append({"center": (int(x), int(y)), "radius": int(r), "label": label})
    # If more than 3 detected, keep the 3 largest by radius (heuristic)
    if len(out) > 3:
        out = sorted(out, key=lambda d: d["radius"], reverse=True)[:3]
    return out

# ============================================
# === 3) Detect Casualties (shapes+colors) ===
# ============================================

def color_masks(hsv: np.ndarray) -> Dict[str, np.ndarray]:
    """Return masks for red, yellow, green casualty colors."""
    # Red wraps around Hue=0, so combine two ranges
    lower_red1 = np.array([0, 100, 50], dtype=np.uint8)
    upper_red1 = np.array([10, 255, 255], dtype=np.uint8)
    lower_red2 = np.array([170, 100, 50], dtype=np.uint8)
    upper_red2 = np.array([179, 255, 255], dtype=np.uint8)

    red1 = cv2.inRange(hsv, lower_red1, upper_red1)
    red2 = cv2.inRange(hsv, lower_red2, upper_red2)
    red = cv2.bitwise_or(red1, red2)

    lower_yellow = np.array([20, 120, 80], dtype=np.uint8)
    upper_yellow = np.array([35, 255, 255], dtype=np.uint8)
    yellow = cv2.inRange(hsv, lower_yellow, upper_yellow)

    lower_green = np.array([40, 60, 60], dtype=np.uint8)
    upper_green = np.array([85, 255, 255], dtype=np.uint8)
    green = cv2.inRange(hsv, lower_green, upper_green)

    return {"red": red, "yellow": yellow, "green": green}

def shape_from_contour(cnt: np.ndarray) -> str:
    """Classify contour into triangle/square/star using polygon approx & convexity defects."""
    peri = cv2.arcLength(cnt, True)
    if peri == 0:
        return "unknown"
    approx = cv2.approxPolyDP(cnt, 0.03 * peri, True)
    area = cv2.contourArea(cnt)
    if area < 100:  # filter noise
        return "unknown"

    if len(approx) == 3:
        return "triangle"

    if len(approx) == 4:
        return "square"

    # Star heuristic: non-convex with multiple spikes
    if not cv2.isContourConvex(approx):
        hull = cv2.convexHull(cnt, returnPoints=False)
        if hull is not None and len(hull) > 3:
            defects = cv2.convexityDefects(cnt, hull)
            if defects is not None:
                # Count significant defects as spikes
                spikes = 0
                for i in range(defects.shape[0]):
                    s, e, f, d = defects[i, 0]
                    # d is fixed-point (8 fractional bits); threshold controls sensitivity
                    if d > 1000:
                        spikes += 1
                if spikes >= 5:
                    return "star"

    # Fallback: if many vertices and non-convex, it's likely a star
    if len(approx) >= 8 and not cv2.isContourConvex(approx):
        return "star"

    return "unknown"

def detect_casualties(bgr: np.ndarray) -> List[Dict]:
    hsv = to_hsv(bgr)
    masks = color_masks(hsv)
    casualties = []

    #TODO
    return casualties

# =========================================
# === 4) Distance Matrix + Assignments  ===
# =========================================

def distance_matrix(casualties: List[Dict], pads: List[Dict]) -> np.ndarray:
    mat = np.zeros((len(casualties), len(pads)), dtype=np.float32)
    #TODO
    return mat

def build_score_matrix(casualties: List[Dict], pads: List[Dict], img_diag: float) -> Tuple[np.ndarray, List[int]]:
    """
    Expand pads into capacity slots, compute scores for (casualty, slot).
    Returns (score_matrix, slot_to_pad_index).
    """
    # Map pads to PAD_ORDER order
    pads_by_order = []
    slot_to_pad = []
    scores = np.zeros((n, n), dtype=np.float64)  # pad to square for Hungarian

    #TODO

    return scores, slot_to_pad



