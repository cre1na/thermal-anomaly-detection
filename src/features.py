# =============================================================================
# Asya Fıçıcı - 240610016
# Image Processing
# Anomaly Detection (Fire/People) in Thermal Camera Images
#
# MODULE 2 - Region Growth and Clustering
#   * Morphological noise cleanup (Opening -> Closing -> hole filling)
#   * Region (blob) extraction via Connected Component Analysis (CCA)
#   * Contour extraction and geometric features:
#       area, aspect ratio, extent, solidity, circularity,
#       mean / max intensity (temperature indicator)
#   * Rule-based classification: "Fire" / "Human" / "Hot Object"
#   * Drawing colored and labeled Bounding Boxes on the image
# =============================================================================

from dataclasses import dataclass

import cv2
import numpy as np


# Class colors (in OpenCV BGR format)
CLASS_COLORS = {
    "Fire": (0, 0, 255),          # red
    "Human": (0, 255, 0),         # green
    "Hot Object": (0, 220, 255),  # yellow
}


# 1) MORPHOLOGICAL CLEANUP
def fill_holes(mask):
    """
    Fills internal holes inside a binary mask.
    Method: flood-fills the background from the (0,0) corner and inverts it.
    In thermal images, saturated fire cores or cold clothing on a human body
    can create hollow holes inside the mask.
    """
    m = (mask > 0).astype(np.uint8) * 255
    h, w = m.shape
    padded = cv2.copyMakeBorder(m, 1, 1, 1, 1, cv2.BORDER_CONSTANT, value=0)
    flood = padded.copy()
    ff_mask = np.zeros((h + 4, w + 4), np.uint8)
    cv2.floodFill(flood, ff_mask, (0, 0), 255)
    holes = cv2.bitwise_not(flood)[1:-1, 1:-1]
    return cv2.bitwise_or(m, holes)


def morphological_cleanup(mask, open_ksize=3, close_ksize=7, open_iter=1, close_iter=1, fill=True):
    """
    Applies morphological cleanup on the binary mask.

      Opening (erosion -> dilation):
        Removes salt-and-pepper noise and tiny 1-2 pixel hot spots.
      Closing (dilation -> erosion):
        Connects split parts of the same object (e.g., head and torso,
        or separate flame tongues) and closes small gaps.
      Fill holes:
        Fills closed holes inside objects.

    Uses an elliptical structuring element since humans and flames have
    curved shapes rather than sharp corners.
    """
    m = (mask > 0).astype(np.uint8) * 255
    if open_ksize and open_ksize > 1:
        k_open = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (open_ksize, open_ksize))
        m = cv2.morphologyEx(m, cv2.MORPH_OPEN, k_open, iterations=open_iter)
    if close_ksize and close_ksize > 1:
        k_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (close_ksize, close_ksize))
        m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, k_close, iterations=close_iter)
    if fill:
        m = fill_holes(m)
    return m


# 2) CLASSIFICATION RULES
@dataclass
class ClassificationRules:
    """
    Thresholds for rule-based Fire / Human classification.
    Area thresholds are defined relative to total image area (area_ratio),
    so the same rules work on both 640x512 (fire) and 360x240 (pedestrian) images.

    aspect_ratio = height / width (bounding box)
      Standing humans are taller than wide -> ~1.3 - 5.0
      Flames are irregular and usually wider at the base.

    solidity = contour area / convex hull area
      Flames have jagged edges and tongues, resulting in lower solidity.
    """
    min_area_px: int = 25              
    min_area_ratio: float = 0.0003      # 0.03% of total image area
    # Human rules
    human_ar_min: float = 1.3
    human_ar_max: float = 5.0
    human_max_area_ratio: float = 0.06
    human_min_solidity: float = 0.45
    human_min_extent: float = 0.25
    # Fire rules
    fire_min_intensity: float = 215.0   # mean intensity in original grayscale image
    fire_very_hot: float = 235.0        
    fire_max_solidity: float = 0.85     # irregular boundary
    fire_large_area_ratio: float = 0.06 
    saturation_level: int = 245         
    fire_saturation_ratio: float = 0.25 


def compute_region_properties(contour, label_mask, intensity_img, image_area, saturation_level=245):
    """Computes geometric and intensity features for a single region (contour + mask)."""
    x, y, w, h = cv2.boundingRect(contour)
    area = float(np.count_nonzero(label_mask))
    perimeter = cv2.arcLength(contour, True)
    hull = cv2.convexHull(contour)
    hull_area = cv2.contourArea(hull)
    contour_area = cv2.contourArea(contour)

    vals = intensity_img[label_mask > 0]
    m = cv2.moments(contour)
    if m["m00"] > 0:
        cx, cy = m["m10"] / m["m00"], m["m01"] / m["m00"]
    else:
        cx, cy = x + w / 2.0, y + h / 2.0

    return {
        "bbox": (int(x), int(y), int(w), int(h)),
        "area": area,
        "area_ratio": area / float(image_area),
        "centroid": (float(cx), float(cy)),
        "aspect_ratio": h / float(max(w, 1)),
        "extent": area / float(max(w * h, 1)),
        "solidity": contour_area / float(hull_area) if hull_area > 0 else 0.0,
        "circularity": 4.0 * np.pi * contour_area / (perimeter ** 2) if perimeter > 0 else 0.0,
        "mean_intensity": float(vals.mean()) if vals.size else 0.0,
        "max_intensity": float(vals.max()) if vals.size else 0.0,
        "saturated_ratio": float(np.mean(vals >= saturation_level)) if vals.size else 0.0,
        "contour": contour,
    }


def classify_region(region, rules=None):
    """
    Classifies a region using geometric and intensity rules. Decision order matters:

      1) Very hot and (wide/flat OR very large)                -> "Fire"
      2) Upright, compact, and human-sized                    -> "Human"
      3) Very hot and (irregular edges OR saturated core)     -> "Fire"
      4) Extremely hot regardless of shape                    -> "Fire"
      5) All other warm regions                               -> "Hot Object"

    Why check human shape BEFORE irregularity/saturation?
      In white-hot thermal cameras (e.g., OSU dataset), human bodies can also
      saturate near 255 and lose solidity due to leg stride. These two features
      alone cannot separate fire from humans, so upright small blobs are checked
      as humans first. Trade-off: small, upright, compact flame tongues may
      occasionally be labeled as "Human" (documented as a failure case).
    """
    r = rules or ClassificationRules()
    ar = region["aspect_ratio"]
    hot = region["mean_intensity"] >= r.fire_min_intensity

    irregular = region["solidity"] < r.fire_max_solidity
    wide = ar < r.human_ar_min
    large = region["area_ratio"] > r.fire_large_area_ratio
    saturated_core = region.get("saturated_ratio", 0.0) >= r.fire_saturation_ratio
    if hot and (wide or large):
        return "Fire"

    human_shape = (r.human_ar_min <= ar <= r.human_ar_max
                   and region["area_ratio"] <= r.human_max_area_ratio
                   and region["solidity"] >= r.human_min_solidity
                   and region["extent"] >= r.human_min_extent)
    if human_shape:
        return "Human"

    if hot and (irregular or saturated_core):
        return "Fire"
    if region["mean_intensity"] >= r.fire_very_hot:
        return "Fire"
    return "Hot Object"


# 3) CONNECTED COMPONENTS + CONTOURS + CLASSIFICATION
def extract_regions(mask, intensity_img, rules=None):
    """
    Extracts regions from the mask using Connected Component Analysis (8-connectivity),
    finds outer contours, computes features, and classifies each region.

    Parameters
    ----------
    mask          : uint8 0/255 binary mask (should be cleaned first)
    intensity_img : uint8 grayscale image (temperature reference; raw pre-CLAHE recommended)
    rules         : ClassificationRules

    Returns
    -------
    regions : list[dict] (each containing a "class" key), sorted by area descending
    """
    r = rules or ClassificationRules()
    m = (mask > 0).astype(np.uint8)
    h, w = m.shape
    image_area = h * w
    min_area = max(r.min_area_px, r.min_area_ratio * image_area)

    n, labels, stats, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
    regions = []
    for lbl in range(1, n):  # 0 = background
        if stats[lbl, cv2.CC_STAT_AREA] < min_area:
            continue
        x, y, bw, bh = stats[lbl, :4]
        roi = (labels[y:y + bh, x:x + bw] == lbl).astype(np.uint8)
        contours, _ = cv2.findContours(roi, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not contours:
            continue
        contour = max(contours, key=cv2.contourArea) + np.array([[x, y]], dtype=np.int32)

        comp_mask = np.zeros((h, w), np.uint8)
        comp_mask[y:y + bh, x:x + bw] = roi
        props = compute_region_properties(contour, comp_mask, intensity_img, image_area, r.saturation_level)
        props["label_id"] = int(lbl)
        props["class"] = classify_region(props, r)
        regions.append(props)

    regions.sort(key=lambda d: d["area"], reverse=True)
    return regions


def detect_objects(mask, intensity_img, rules=None, cleanup=True, open_ksize=3, close_ksize=7):
    """
    One-line wrapper for Module 2: cleanup -> CCA -> contours -> classify

    Returns
    -------
    regions       : list[dict]
    cleaned_mask  : uint8 cleaned binary mask
    """
    cleaned = morphological_cleanup(mask, open_ksize, close_ksize) if cleanup else mask
    regions = extract_regions(cleaned, intensity_img, rules)
    return regions, cleaned


def regions_to_mask(regions, shape, classes=None):
    """Creates a binary prediction mask by filling contours of selected classes."""
    out = np.zeros(shape[:2], np.uint8)
    for reg in regions:
        if classes is None or reg["class"] in classes:
            cv2.drawContours(out, [reg["contour"]], -1, 255, thickness=-1)
    return out


def regions_to_boxes(regions, classes=None):
    """Converts regions into (x, y, w, h, class) tuples."""
    return [(*reg["bbox"], reg["class"]) for reg in regions
            if classes is None or reg["class"] in classes]


# 4) VISUALIZATION
def to_bgr(img, colormap=None):
    """Converts a grayscale image to 3-channel BGR for drawing (optionally applies colormap)."""
    if img.ndim == 3:
        return img.copy()
    if colormap is not None:
        return cv2.applyColorMap(img, colormap)
    return cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)


def draw_detections(image, regions, draw_contour=True, show_info=True, colormap=None,
                    thickness=2, font_scale=None):
    """
    Draws color-coded Bounding Boxes around detected regions and adds labels:
    e.g., "Fire A=1532" / "Human AR=2.6"

    Returns
    -------
    BGR image (original image is not modified)
    """
    out = to_bgr(image, colormap)
    h = out.shape[0]
    fs = font_scale if font_scale is not None else max(0.35, h / 900.0)
    for reg in regions:
        cls = reg["class"]
        color = CLASS_COLORS.get(cls, (255, 255, 255))
        x, y, w, bh = reg["bbox"]
        if draw_contour:
            cv2.drawContours(out, [reg["contour"]], -1, color, 1)
        cv2.rectangle(out, (x, y), (x + w, y + bh), color, thickness)
        if show_info:
            if cls == "Human":
                text = f"{cls} AR={reg['aspect_ratio']:.1f}"
            else:
                text = f"{cls} A={int(reg['area'])}"
        else:
            text = cls
        (tw, th), base = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, fs, 1)
        ty = y - 4 if y - th - 6 > 0 else y + bh + th + 4
        cv2.rectangle(out, (x, ty - th - 3), (x + tw + 2, ty + base - 1), color, -1)
        cv2.putText(out, text, (x + 1, ty), cv2.FONT_HERSHEY_SIMPLEX, fs, (0, 0, 0), 1, cv2.LINE_AA)
    return out


def regions_table(regions):
    """Converts region properties into a clean list of dicts (for pandas.DataFrame)."""
    rows = []
    for i, reg in enumerate(regions):
        rows.append({
            "id": i,
            "class": reg["class"],
            "bbox(x,y,w,h)": reg["bbox"],
            "area_px": int(reg["area"]),
            "area_ratio_%": round(100 * reg["area_ratio"], 3),
            "aspect_ratio(h/w)": round(reg["aspect_ratio"], 2),
            "extent": round(reg["extent"], 2),
            "solidity": round(reg["solidity"], 2),
            "circularity": round(100 * reg["circularity"], 2) / 100,
            "mean_int": round(reg["mean_intensity"], 1),
            "max_int": round(reg["max_intensity"], 1),
            "saturated_%": round(100 * reg.get("saturated_ratio", 0.0), 1),
        })
    return rows