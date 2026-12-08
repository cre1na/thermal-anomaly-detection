# =============================================================================
# Cansu Ergün - 240610010
# Image Processing
# Anomaly Detection (Fire/People) in Thermal Camera Images
#
# MODULE 3 - Time Series Analysis / Frame Differencing
#   * Absolute difference between consecutive frames (cv2.absdiff)
#   * Three-frame differencing (reduces ghosting artifacts)
#   * Motion History buffer to preserve slow-moving or briefly pausing targets
#   * ENSEMBLE fusion of static hot-pixel mask (Module 1) and motion mask ->
#     eliminates stationary heat sources (hot walls, radiators) while
#     preserving moving humans and flickering flames.
# =============================================================================

import cv2
import numpy as np


def _to_gray(img):
    """Converts a BGR image to grayscale if needed."""
    if img.ndim == 2:
        return img
    return cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)


# 1) FRAME DIFFERENCING
def compute_frame_difference(prev_frame, curr_frame, threshold=20, blur_ksize=5, dilate_iter=1):
    """
    Computes and thresholds the absolute difference between two consecutive frames.

        D(x, y) = | I_t(x, y) - I_{t-1}(x, y) |
        M(x, y) = 255  if D(x, y) > threshold, else 0

    Stationary warm objects (walls, radiators, sun-heated ground) maintain near-constant
    intensity across frames, yielding ~0 difference and getting filtered out.
    Walking humans or flickering flames produce distinct motion signatures.

    Parameters
    ----------
    prev_frame, curr_frame : uint8 grayscale frames (same dimensions)
    threshold   : difference cutoff (0-255), chosen slightly above sensor noise
    blur_ksize  : Gaussian kernel size applied before differencing for noise suppression
    dilate_iter : dilation iterations to slightly expand the motion mask

    Returns
    -------
    diff : uint8 absolute difference image (for visualization)
    mask : uint8 binary motion mask (0 / 255)
    """
    a = _to_gray(prev_frame)
    b = _to_gray(curr_frame)
    if a.shape != b.shape:
        b = cv2.resize(b, (a.shape[1], a.shape[0]))
    if blur_ksize and blur_ksize > 1:
        k = blur_ksize if blur_ksize % 2 == 1 else blur_ksize + 1
        a = cv2.GaussianBlur(a, (k, k), 0)
        b = cv2.GaussianBlur(b, (k, k), 0)

    diff = cv2.absdiff(a, b)
    _, mask = cv2.threshold(diff, threshold, 255, cv2.THRESH_BINARY)
    if dilate_iter > 0:
        mask = cv2.dilate(mask, np.ones((3, 3), np.uint8), iterations=dilate_iter)
    return diff, mask


def compute_three_frame_difference(f0, f1, f2, threshold=20, blur_ksize=5):
    """
    Three-frame differencing:  M = (|f1 - f0| > T)  AND  (|f2 - f1| > T)

    Two-frame differencing marks both the previous and current positions of a moving
    object ("ghosting" effect). Using three frames isolates the object strictly
    at the middle frame (f1).
    """
    d1, m1 = compute_frame_difference(f0, f1, threshold, blur_ksize, dilate_iter=1)
    d2, m2 = compute_frame_difference(f1, f2, threshold, blur_ksize, dilate_iter=1)
    diff = cv2.max(d1, d2)
    mask = cv2.bitwise_and(m1, m2)
    return diff, mask


# 2) MOTION HISTORY
class MotionHistory:
    """
    Accumulates motion masks over recent frames using a linear decay buffer.

    Why?
      When a uniformly warm human walks slowly, frame differencing only highlights
      the outer edges of the body while the interior remains 0. Furthermore, if a
      person pauses briefly, raw differencing drops to zero. MotionHistory retains
      recent movement over `history` frames so tracking is not lost during brief stops.

    Usage
    -----
        mh = MotionHistory(history=5)
        for frame in frames:
            acc_mask = mh.update(motion_mask)
    """

    def __init__(self, history=5):
        self.history = max(1, int(history))
        self.buffer = None

    def reset(self):
        self.buffer = None

    def update(self, motion_mask):
        m = (motion_mask > 0).astype(np.float32)
        if self.buffer is None:
            self.buffer = m * self.history
        else:
            # Decay existing values by 1 per frame, refresh active motion pixels to `history`
            self.buffer = np.maximum(self.buffer - 1.0, 0.0)
            self.buffer[m > 0] = self.history
        return np.where(self.buffer > 0, 255, 0).astype(np.uint8)


# 3) ENSEMBLE MASK FUSION
def ensemble_anomaly_mask(static_mask, motion_mask, mode="component", min_overlap=0.03,
                          weights=(0.5, 0.5), vote_threshold=0.75, motion_dilate=7):
    """
    Combines the static hot-pixel mask (Module 1) with the temporal motion mask (Module 3).

    Modes:
      "and"       : Pixel-wise intersection. Highly selective, but may leave hollow
                    interiors when motion is only detected along object boundaries.
      "or"        : Pixel-wise union. Inclusive, but does not filter out stationary
                    hot walls (used primarily for baseline comparison).
      "weighted"  : Weighted voting:  w_s*S + w_m*M >= vote_threshold
      "component" : (DEFAULT, recommended) Component-level gating via Connected Components.
                    For each connected component in the static mask, if at least
                    `min_overlap` ratio of its pixels overlaps with the motion mask,
                    the ENTIRE component is preserved; otherwise it is discarded.
                    This ensures:
                      - the full silhouette of a walking human is preserved (not just edges),
                      - flickering flames are retained,
                      - stationary hot walls or radiators are completely eliminated.

    Parameters
    ----------
    static_mask    : uint8 0/255 mask (Otsu / Multi-Otsu output)
    motion_mask    : uint8 0/255 mask (frame differencing output)
    min_overlap    : minimum overlap ratio (0-1) required in "component" mode
    weights        : (static, motion) weights for "weighted" mode
    vote_threshold : decision cutoff for "weighted" mode
    motion_dilate  : dilation kernel size (pixels) applied to motion mask

    Returns
    -------
    uint8 0/255 fused anomaly mask
    """
    s = (static_mask > 0).astype(np.uint8)
    m = (motion_mask > 0).astype(np.uint8)
    if s.shape != m.shape:
        m = cv2.resize(m, (s.shape[1], s.shape[0]), interpolation=cv2.INTER_NEAREST)

    if motion_dilate and motion_dilate > 1:
        m = cv2.dilate(m, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (motion_dilate, motion_dilate)))

    mode = mode.lower()
    if mode == "and":
        out = s & m
    elif mode == "or":
        out = s | m
    elif mode == "weighted":
        score = weights[0] * s.astype(np.float32) + weights[1] * m.astype(np.float32)
        out = (score >= vote_threshold).astype(np.uint8)
    elif mode == "component":
        n, labels, stats, _ = cv2.connectedComponentsWithStats(s, connectivity=8)
        out = np.zeros_like(s)
        if n > 1:
            # Compute overlapping pixel counts per component label in one pass
            overlap_counts = np.bincount(labels[m > 0].ravel(), minlength=n)
            areas = stats[:, cv2.CC_STAT_AREA].astype(np.float64)
            ratios = overlap_counts / np.maximum(areas, 1)
            keep = ratios >= min_overlap
            keep[0] = False  # 0 = background
            out = keep[labels].astype(np.uint8)
    else:
        raise ValueError("mode must be 'and', 'or', 'weighted', or 'component'.")

    return (out * 255).astype(np.uint8)


# 4) H: COMPUTE MOTION MASKS ACROSS AN ENTIRE SEQUENCE
def sequence_motion_masks(frames, threshold=20, blur_ksize=5, history=3):
    """
    Computes accumulated motion masks for each frame in a sequence.
    Returns an empty mask for the first frame since no prior frame exists.

    Returns
    -------
    diffs : list[uint8] absolute difference images
    masks : list[uint8] accumulated motion masks (via MotionHistory)
    """
    mh = MotionHistory(history=history)
    diffs, masks = [], []
    for i, frame in enumerate(frames):
        if i == 0:
            d = np.zeros_like(_to_gray(frame))
            mk = np.zeros_like(d)
        else:
            d, mk = compute_frame_difference(frames[i - 1], frame, threshold, blur_ksize)
        diffs.append(d)
        masks.append(mh.update(mk))
    return diffs, masks