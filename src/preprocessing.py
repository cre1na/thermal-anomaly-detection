# =============================================================================
# Cansu Ergün - 240610010
# Image Processing
# Anomaly Detection (Fire/People) in Thermal Camera Images
#
# MODULE 1 - Temperature / Intensity Thresholding
#   * Image loading (supports non-ASCII / Unicode Windows file paths)
#   * Resizing and grayscale conversion
#   * Contrast enhancement using CLAHE
#   * Hot-pixel mask extraction via Otsu and Multi-Otsu thresholding
#   * Synthetic thermal image/video generator (with ground-truth masks)
#     for fallback testing when external datasets are unavailable
# =============================================================================

import os
import glob

import cv2
import numpy as np

try:
    from skimage.filters import threshold_multiotsu as _sk_multiotsu
    SKIMAGE_AVAILABLE = True
except ImportError: 
    SKIMAGE_AVAILABLE = False


IMAGE_EXTENSIONS = (".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff")


# 1) IMAGE LOADING & RESIZING
def load_image(path, size=None, grayscale=True):
    """
    Loads an image from disk.

    cv2.imread() may return None on Windows when file paths contain non-ASCII
    characters. Reading the file as a NumPy byte array and decoding via
    cv2.imdecode() ensures cross-platform compatibility.

    Parameters
    ----------
    path      : str  -> path to the image file
    size      : (width, height) or None -> resizes image if provided
    grayscale : bool -> returns a single-channel grayscale image if True

    Returns
    -------
    np.ndarray (uint8): (H, W) if grayscale, (H, W, 3) BGR otherwise.
    """
    if not os.path.isfile(path):
        raise FileNotFoundError(f"Image not found: {path}")

    data = np.fromfile(path, dtype=np.uint8)
    flag = cv2.IMREAD_GRAYSCALE if grayscale else cv2.IMREAD_COLOR
    img = cv2.imdecode(data, flag)
    if img is None:
        raise ValueError(f"Failed to decode image (file may be corrupted): {path}")

    if size is not None:
        img = resize_image(img, size)
    return img


def to_gray(img):
    """Converts a BGR/BGRA image to grayscale. Returns as-is if already 2D."""
    if img.ndim == 2:
        return img
    if img.shape[2] == 4:  # BGRA
        return cv2.cvtColor(img, cv2.COLOR_BGRA2GRAY)
    return cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)


def resize_image(img, size):
    """
    Resizes an image to (width, height).
    Uses INTER_AREA for downscaling and INTER_LINEAR for upscaling.
    """
    w, h = size
    interp = cv2.INTER_AREA if (w < img.shape[1] or h < img.shape[0]) else cv2.INTER_LINEAR
    return cv2.resize(img, (w, h), interpolation=interp)


def list_images(folder, recursive=False):
    """Lists all valid image files in a folder in alphabetical order."""
    if not os.path.isdir(folder):
        return []
    pattern = os.path.join(folder, "**", "*") if recursive else os.path.join(folder, "*")
    files = [
        f for f in glob.glob(pattern, recursive=recursive)
        if f.lower().endswith(IMAGE_EXTENSIONS) and os.path.isfile(f)
    ]
    return sorted(files)


def load_image_folder(folder, size=None, max_images=None, recursive=False, grayscale=True):
    """
    Loads images sequentially from a directory.

    Returns
    -------
    images : list[np.ndarray]
    paths  : list[str] (aligned with images)
    """
    paths = list_images(folder, recursive=recursive)
    if max_images is not None:
        paths = paths[:max_images]
    images = [load_image(p, size=size, grayscale=grayscale) for p in paths]
    return images, paths


# 2) CLAHE AND NOISE REDUCTION
def apply_clahe(gray, clip_limit=2.0, tile_grid_size=(8, 8)):
    """
    Applies Contrast Limited Adaptive Histogram Equalization (CLAHE).

    Why CLAHE?
      Thermal scenes often suffer from narrow dynamic range compression.
      Standard histogram equalization amplifies background sensor noise globally,
      whereas CLAHE divides the image into local tiles and clips contrast
      amplification via `clip_limit`, sharpening target silhouettes cleanly.

    Parameters
    ----------
    gray           : uint8 grayscale image
    clip_limit     : contrast limiting threshold (typically 2.0 - 3.0)
    tile_grid_size : grid size for local tiles (typically 8x8)
    """
    gray = to_gray(gray)
    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=tile_grid_size)
    return clahe.apply(gray)


def denoise(gray, ksize=5):
    """Reduces sensor noise using Gaussian blur (ksize must be odd)."""
    if ksize is None or ksize <= 1:
        return gray
    if ksize % 2 == 0:
        ksize += 1
    return cv2.GaussianBlur(gray, (ksize, ksize), 0)


def preprocess(gray, size=None, clip_limit=2.0, tile_grid_size=(8, 8), blur_ksize=5):
    """
    Standard preprocessing pipeline: grayscale -> (resize) -> Gaussian blur -> CLAHE

    Returns
    -------
    enhanced : CLAHE-enhanced uint8 image
    """
    gray = to_gray(gray)
    if size is not None:
        gray = resize_image(gray, size)
    smooth = denoise(gray, blur_ksize)
    return apply_clahe(smooth, clip_limit=clip_limit, tile_grid_size=tile_grid_size)


# 3) THRESHOLDING: OTSU & MULTI-OTSU
def otsu_threshold(gray, min_threshold=0):
    """
    Finds an automatic global threshold using Otsu's method.

    Otsu maximizes inter-class variance between background and foreground.
    Because Otsu always splits the histogram even when no hot target exists,
    `min_threshold` acts as a safety floor to prevent false positives.

    Returns
    -------
    thr  : float, applied threshold value
    mask : uint8 binary mask (0 / 255), pixels above threshold = 255
    """
    gray = to_gray(gray)
    thr, _ = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    thr = max(float(thr), float(min_threshold))
    mask = np.where(gray > thr, 255, 0).astype(np.uint8)
    return thr, mask


def _multiotsu_numpy(gray, classes=3):
    """
    Pure NumPy fallback for 3-class Multi-Otsu when scikit-image is unavailable.
    Evaluates all (t1, t2) threshold pairs to maximize between-class variance.
    """
    if classes != 3:
        raise ValueError(
            "NumPy fallback only supports classes=3. "
            "Install scikit-image for more classes: pip install scikit-image"
        )
    hist = np.bincount(gray.ravel(), minlength=256).astype(np.float64)
    p = hist / hist.sum()
    levels = np.arange(256, dtype=np.float64)
    P = np.cumsum(p)                 # cumulative probability
    S = np.cumsum(p * levels)        # cumulative mean * probability
    mu_total = S[-1]

    best_var, best = -1.0, (85, 170)
    for t1 in range(1, 254):
        w0 = P[t1]
        if w0 <= 0:
            continue
        m0 = S[t1] / w0
        for t2 in range(t1 + 1, 255):
            w1 = P[t2] - P[t1]
            w2 = 1.0 - P[t2]
            if w1 <= 0 or w2 <= 0:
                continue
            m1 = (S[t2] - S[t1]) / w1
            m2 = (mu_total - S[t2]) / w2
            var = w0 * (m0 - mu_total) ** 2 + w1 * (m1 - mu_total) ** 2 + w2 * (m2 - mu_total) ** 2
            if var > best_var:
                best_var, best = var, (t1, t2)
    return np.array(best, dtype=np.float64)


def multi_otsu_threshold(gray, classes=3, min_threshold=0):
    """
    Multi-Otsu thresholding: partitions the histogram into `classes` levels
    (e.g., 3 classes: cold background / warm objects / VERY HOT targets).

    Selects only the highest intensity class to isolate genuine heat sources
    (fire/humans) more selectively than single-threshold Otsu.

    Returns
    -------
    thresholds : np.ndarray, (classes - 1) threshold values
    mask       : uint8 binary mask where only the hottest class = 255
    regions    : uint8 labeled region map (0..classes-1) for visualization
    """
    gray = to_gray(gray)
    if int(gray.max()) == int(gray.min()):
        empty = np.zeros_like(gray, dtype=np.uint8)
        return np.array([float(gray.max())] * (classes - 1)), empty, empty

    if SKIMAGE_AVAILABLE:
        try:
            thresholds = _sk_multiotsu(gray, classes=classes)
        except ValueError:
            thresholds = _multiotsu_numpy(gray, classes=3)
    else:
        thresholds = _multiotsu_numpy(gray, classes=classes)

    thresholds = np.asarray(thresholds, dtype=np.float64)
    regions = np.digitize(gray, bins=thresholds).astype(np.uint8)
    top_thr = max(float(thresholds[-1]), float(min_threshold))
    mask = np.where(gray > top_thr, 255, 0).astype(np.uint8)
    return thresholds, mask, regions


def hot_pixel_mask(gray, method="multi_otsu", min_threshold=120, fixed_threshold=200, classes=3):
    """
    Unified interface to generate a hot-pixel binary mask (Module 1 output).

    Parameters
    ----------
    method          : "otsu", "multi_otsu" (default), or "fixed"
    min_threshold   : lower bound safety floor for adaptive thresholds
    fixed_threshold : static intensity cutoff when method="fixed"
    classes         : number of classes for Multi-Otsu

    Returns
    -------
    thr  : float, applied threshold
    mask : uint8 binary mask (0 / 255)
    """
    method = method.lower()
    if method == "otsu":
        return otsu_threshold(gray, min_threshold=min_threshold)
    if method == "multi_otsu":
        thresholds, mask, _ = multi_otsu_threshold(gray, classes=classes, min_threshold=min_threshold)
        return max(float(thresholds[-1]), float(min_threshold)), mask
    if method == "fixed":
        gray = to_gray(gray)
        mask = np.where(gray > fixed_threshold, 255, 0).astype(np.uint8)
        return float(fixed_threshold), mask
    raise ValueError("method must be 'otsu', 'multi_otsu', or 'fixed'.")


def apply_colormap(gray, colormap=cv2.COLORMAP_INFERNO):
    """Applies a pseudo-color thermal palette (for visualization only)."""
    return cv2.applyColorMap(to_gray(gray), colormap)


# 4) SYNTHETIC THERMAL DATA GENERATOR (for demo & controlled failure analysis)
def _thermal_background(h, w, rng, base=70, gradient=25, noise_std=4.0):
    """Generates a thermal background with vertical gradient and sensor noise."""
    yy = np.linspace(0, 1, h, dtype=np.float32)[:, None]
    bg = base + gradient * yy + np.zeros((h, w), np.float32)
    bg += rng.normal(0, noise_std, (h, w)).astype(np.float32)
    return bg


def _draw_person(canvas, gt, cx, cy, height, temp=195.0):
    """Draws an upright human silhouette (head + torso + legs) and updates GT."""
    hh = int(height)
    body_w = max(3, hh // 6)
    person = np.zeros(canvas.shape, np.uint8)
    head_r = max(2, hh // 9)
    cv2.circle(person, (int(cx), int(cy - hh // 2 + head_r)), head_r, 255, -1)
    cv2.ellipse(person, (int(cx), int(cy - hh // 10)), (body_w, hh // 4), 0, 0, 360, 255, -1)
    leg_top = int(cy + hh // 8)
    leg_bot = int(cy + hh // 2)
    cv2.line(person, (int(cx - body_w // 2), leg_top), (int(cx - body_w // 2), leg_bot), 255, max(2, body_w // 2))
    cv2.line(person, (int(cx + body_w // 2), leg_top), (int(cx + body_w // 2), leg_bot), 255, max(2, body_w // 2))
    person_f = cv2.GaussianBlur(person, (5, 5), 0).astype(np.float32) / 255.0
    canvas[:] = canvas * (1 - person_f) + temp * person_f
    gt[person > 127] = 255


def _draw_fire(canvas, gt, cx, cy, radius, rng, temp=250.0):
    """Draws an irregular, upward-stretching flame polygon and updates GT."""
    n = 24
    angles = np.linspace(0, 2 * np.pi, n, endpoint=False)
    radii = radius * rng.uniform(0.4, 1.4, n)
    pts = []
    for a, r in zip(angles, radii):
        stretch = 1.6 if np.sin(a) < 0 else 1.0 
        pts.append([cx + r * np.cos(a), cy + stretch * r * np.sin(a)])
    pts = np.array(pts, np.int32)
    fire = np.zeros(canvas.shape, np.uint8)
    cv2.fillPoly(fire, [pts], 255)
    fire_f = cv2.GaussianBlur(fire, (7, 7), 0).astype(np.float32) / 255.0
    hot = temp + rng.normal(0, 6, canvas.shape).astype(np.float32)
    canvas[:] = canvas * (1 - fire_f) + hot * fire_f
    gt[fire > 127] = 255


def generate_synthetic_fire_images(n=6, size=(640, 512), seed=0):
    """
    Generates 640x512 synthetic thermal FIRE images with warm background distractors.

    Returns
    -------
    images : list[uint8 (H, W)]
    masks  : list[uint8 (H, W)] ground-truth masks (fire only = 255)
    """
    rng = np.random.default_rng(seed)
    w, h = size
    images, masks = [], []
    for i in range(n):
        canvas = _thermal_background(h, w, rng)
        gt = np.zeros((h, w), np.uint8)
        if i % 2 == 0:
            x0 = int(rng.integers(0, w - 160))
            canvas[60:220, x0:x0 + 150] = 150 + rng.normal(0, 3, (160, 150))
        for _ in range(int(rng.integers(1, 3))):
            cx = int(rng.integers(120, w - 120))
            cy = int(rng.integers(200, h - 90))
            _draw_fire(canvas, gt, cx, cy, radius=int(rng.integers(30, 60)), rng=rng)
        images.append(np.clip(canvas, 0, 255).astype(np.uint8))
        masks.append(gt)
    return images, masks


def generate_synthetic_pedestrian_sequence(n_frames=40, size=(360, 240), seed=1,
                                           with_fire=True, with_hot_wall=True):
    """
    Generates a 360x240 synthetic thermal VIDEO sequence:
      - 2 walking pedestrians (moving, warm)     -> should be detected
      - 1 static hot wall/radiator (stationary)  -> should be filtered by Pipeline B
      - (optional) flickering small flame        -> should be detected

    Returns
    -------
    frames   : list[uint8 (H, W)]
    gt_masks : list[uint8 (H, W)] (human + fire = 255, static wall = 0)
    gt_boxes : list[list[(x, y, w, h, label)]]
    """
    rng = np.random.default_rng(seed)
    w, h = size
    frames, gt_masks, gt_boxes = [], [], []
    static_bg = _thermal_background(h, w, rng, noise_std=0.0)
    for t in range(n_frames):
        canvas = static_bg + rng.normal(0, 3.0, (h, w)).astype(np.float32)
        gt = np.zeros((h, w), np.uint8)
        boxes = []

        if with_hot_wall:  # STATIC hot object
            canvas[30:110, 280:340] = 185 + rng.normal(0, 2, (80, 60))

        # Pedestrian 1: walking left to right
        p1 = np.zeros((h, w), np.uint8)
        _draw_person(canvas, p1, cx=30 + 5 * t, cy=150, height=70)
        # Pedestrian 2: walking right to left, smaller
        p2 = np.zeros((h, w), np.uint8)
        _draw_person(canvas, p2, cx=250 - 3 * t, cy=110, height=48, temp=185)
        for pm in (p1, p2):
            ys, xs = np.nonzero(pm)
            if len(xs):
                boxes.append((int(xs.min()), int(ys.min()), int(xs.max() - xs.min() + 1),
                              int(ys.max() - ys.min() + 1), "Human"))
            gt |= pm

        if with_fire:  # shape changes every frame
            fm = np.zeros((h, w), np.uint8)
            _draw_fire(canvas, fm, cx=320, cy=200, radius=16 + int(4 * np.sin(t / 2.0)), rng=rng)
            ys, xs = np.nonzero(fm)
            boxes.append((int(xs.min()), int(ys.min()), int(xs.max() - xs.min() + 1),
                          int(ys.max() - ys.min() + 1), "Fire"))
            gt |= fm

        frames.append(np.clip(canvas, 0, 255).astype(np.uint8))
        gt_masks.append(gt)
        gt_boxes.append(boxes)
    return frames, gt_masks, gt_boxes


def generate_failure_case_images(size=(360, 240), seed=7):
    """
    Generates controlled synthetic edge cases for failure analysis:
      1) "hot_floor"      : sun-heated asphalt/floor (wide horizontal hot band)
      2) "sun_reflection" : solar reflection on glass/metal (bright vertical rectangle)
      3) "bright_smoke"   : warm smoke plume (wide, soft-edged, high intensity)
      4) "cold_person"    : heavily clothed / distant human (low contrast) -> False Negative

    Returns
    -------
    dict: case_name -> (image, ground_truth_mask, description)
    """
    rng = np.random.default_rng(seed)
    w, h = size
    cases = {}

    # 1) Hot floor: GT = no anomaly
    img = _thermal_background(h, w, rng)
    img[170:240, :] = 205 + 35 * np.linspace(0, 1, 70)[:, None] + rng.normal(0, 4, (70, w))
    cases["hot_floor"] = (
        np.clip(img, 0, 255).astype(np.uint8),
        np.zeros((h, w), np.uint8),
        "Sun-heated floor: wide high-intensity region mimics fire geometry rules (False Positive)."
    )

    # 2) Sun reflection: bright vertical rectangle on window glass. GT = no anomaly
    img = _thermal_background(h, w, rng)
    img[60:130, 150:175] = 240
    cases["sun_reflection"] = (
        np.clip(img, 0, 255).astype(np.uint8),
        np.zeros((h, w), np.uint8),
        "Solar reflection on glass: vertical rectangle matches human aspect-ratio rule (False Intruder)."
    )

    # 3) Bright smoke: large soft-edged warm blob + small real fire. GT = fire only
    img = _thermal_background(h, w, rng)
    smoke = np.zeros((h, w), np.float32)
    cv2.ellipse(smoke, (200, 80), (110, 55), 0, 0, 360, 1.0, -1)
    smoke = cv2.GaussianBlur(smoke, (61, 61), 0)
    img = img * (1 - smoke) + 225 * smoke
    gt = np.zeros((h, w), np.uint8)
    _draw_fire(img, gt, cx=200, cy=190, radius=18, rng=rng)
    cases["bright_smoke"] = (
        np.clip(img, 0, 255).astype(np.uint8),
        gt,
        "Warm smoke plume exceeds intensity threshold and is misclassified as 'Fire' (False Positive)."
    )

    # 4) Low-contrast human + very hot lamp/engine in scene. GT = human
    #    Global threshold shifts upward due to the bright lamp, missing the human.
    img = _thermal_background(h, w, rng, base=95)
    gt = np.zeros((h, w), np.uint8)
    _draw_person(img, gt, cx=180, cy=130, height=80, temp=135)
    cv2.circle(img, (60, 60), 22, 250, -1)  # hot lamp (distractor, not in GT)
    cases["cold_person"] = (
        np.clip(img, 0, 255).astype(np.uint8),
        gt,
        "Insulated human alongside a very hot lamp: global threshold shifts up, missing the human (False Negative)."
    )
    return cases