# =============================================================================
# İlknur Armutoğlu - 240610045
# Image Processing
# Anomaly Detection (Fire/People) in Thermal Camera Images
#
# MODULE 4 - Alarm and Alert Mechanism + Evaluation Metrics
#   * Pixel-level metrics : IoU, Precision, Recall, F1-Score
#   * Object-level metrics: P / R / F1 via Bounding Box IoU matching
#   * Ground-truth sources:
#       - Ready GT mask files (load_mask / find_gt_mask)
#       - Masks from manual boxes / polygons (boxes_to_mask / polygons_to_mask)
#       - Automatic "pseudo ground-truth" when GT is missing (auto_reference_mask)
#       - OSU Thermal Pedestrian groundTruth.txt parser
#   * Speed measurement: ms / frame and FPS
#   * AlarmPanel: visual alert banner on threshold breach ("ALARM: FIRE DETECTED",
#     "WARNING: INTRUDER"), labeled Bounding Boxes, and timestamped logging
#     to outputs/logs/alerts.csv
# =============================================================================

import csv
import glob
import os
import re
import time
from datetime import datetime

import cv2
import numpy as np

from .features import draw_detections, to_bgr

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_LOG_PATH = os.path.join(PROJECT_ROOT, "outputs", "logs", "alerts.csv")


# 1) PIXEL-LEVEL METRICS
def _binary(mask):
    return np.asarray(mask) > 0


def confusion_counts(pred_mask, gt_mask):
    """
    Pixel-level confusion matrix counts.
      TP: pred=1, GT=1  (correctly detected hot anomaly pixel)
      FP: pred=1, GT=0  (false alarm pixel)
      FN: pred=0, GT=1  (missed anomaly pixel)
      TN: pred=0, GT=0
    """
    p, g = _binary(pred_mask), _binary(gt_mask)
    if p.shape != g.shape:
        raise ValueError(f"Mask dimensions do not match: pred {p.shape}, GT {g.shape}")
    tp = int(np.count_nonzero(p & g))
    fp = int(np.count_nonzero(p & ~g))
    fn = int(np.count_nonzero(~p & g))
    tn = int(p.size - tp - fp - fn)
    return tp, fp, fn, tn


def metrics_from_counts(tp, fp, fn):
    """
    Computes evaluation metrics from TP/FP/FN counts.

        Precision = TP / (TP + FP)
        Recall    = TP / (TP + FN)
        F1        = 2 * P * R / (P + R)
        IoU       = TP / (TP + FP + FN)    (Jaccard index)

    Special case: if both GT and prediction are empty (no anomaly in scene
    and nothing was falsely detected), all metrics are treated as 1.0.
    """
    if tp + fp + fn == 0:
        return {"IoU": 1.0, "Precision": 1.0, "Recall": 1.0, "F1": 1.0}
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0
    iou = tp / (tp + fp + fn)
    return {"IoU": iou, "Precision": precision, "Recall": recall, "F1": f1}


def pixel_metrics(pred_mask, gt_mask):
    """Computes pixel-level IoU / Precision / Recall / F1 for a single image."""
    tp, fp, fn, _ = confusion_counts(pred_mask, gt_mask)
    out = metrics_from_counts(tp, fp, fn)
    out.update({"TP": tp, "FP": fp, "FN": fn})
    return out


def iou_score(pred_mask, gt_mask):
    """Returns only the IoU (Intersection over Union) score."""
    return pixel_metrics(pred_mask, gt_mask)["IoU"]


# 2) BOUNDING BOX METRICS
def box_iou(a, b):
    """Computes IoU between two boxes in (x, y, w, h[, class]) format."""
    ax, ay, aw, ah = a[:4]
    bx, by, bw, bh = b[:4]
    x1, y1 = max(ax, bx), max(ay, by)
    x2, y2 = min(ax + aw, bx + bw), min(ay + ah, by + bh)
    inter = max(0, x2 - x1) * max(0, y2 - y1)
    union = aw * ah + bw * bh - inter
    return inter / union if union > 0 else 0.0


def match_boxes(pred_boxes, gt_boxes, iou_threshold=0.3, class_aware=False):
    """
    Greedily matches predicted boxes with GT boxes: starts from the highest IoU pair,
    and each box can be matched at most once.

    If class_aware=True, only boxes with the same class label can match
    (boxes must include the class name as their 5th element).

    Returns
    -------
    dict: TP, FP, FN, matches [(pred_idx, gt_idx, iou)], fp_idx, fn_idx
    """
    pairs = []
    for i, p in enumerate(pred_boxes):
        for j, g in enumerate(gt_boxes):
            if class_aware and len(p) > 4 and len(g) > 4 and p[4] != g[4]:
                continue
            iou = box_iou(p, g)
            if iou >= iou_threshold:
                pairs.append((iou, i, j))
    pairs.sort(reverse=True)
    used_p, used_g, matches = set(), set(), []
    for iou, i, j in pairs:
        if i in used_p or j in used_g:
            continue
        used_p.add(i)
        used_g.add(j)
        matches.append((i, j, iou))
    fp_idx = [i for i in range(len(pred_boxes)) if i not in used_p]
    fn_idx = [j for j in range(len(gt_boxes)) if j not in used_g]
    return {
        "TP": len(matches),
        "FP": len(fp_idx),
        "FN": len(fn_idx),
        "matches": matches,
        "fp_idx": fp_idx,
        "fn_idx": fn_idx,
    }


def object_metrics(pred_boxes, gt_boxes, iou_threshold=0.3, class_aware=False):
    """Computes object-level Precision / Recall / F1 and mean IoU of matched boxes."""
    res = match_boxes(pred_boxes, gt_boxes, iou_threshold, class_aware)
    m = metrics_from_counts(res["TP"], res["FP"], res["FN"])
    mean_iou = float(np.mean([x[2] for x in res["matches"]])) if res["matches"] else 0.0
    return {
        "Precision": m["Precision"],
        "Recall": m["Recall"],
        "F1": m["F1"],
        "mean_box_IoU": mean_iou,
        "TP": res["TP"],
        "FP": res["FP"],
        "FN": res["FN"],
    }


# 3) GROUND-TRUTH SOURCES
def load_mask(path, shape=None):
    """Reads a GT mask from disk (any non-zero pixel = anomaly). Optionally resizes."""
    data = np.fromfile(path, dtype=np.uint8)
    m = cv2.imdecode(data, cv2.IMREAD_GRAYSCALE)
    if m is None:
        raise ValueError(f"Failed to read mask: {path}")
    if shape is not None and m.shape[:2] != tuple(shape[:2]):
        m = cv2.resize(m, (shape[1], shape[0]), interpolation=cv2.INTER_NEAREST)
    return np.where(m > 127, 255, 0).astype(np.uint8)


def find_gt_mask(image_path, mask_dir):
    """
    Searches mask_dir for a mask file matching the image filename.
    Example: fire_001.jpg -> masks/fire_001.png or masks/fire_001_mask.png
    Returns None if not found.
    """
    if not mask_dir or not os.path.isdir(mask_dir):
        return None
    stem = os.path.splitext(os.path.basename(image_path))[0]
    for pattern in (stem + ".*", stem + "_mask.*", stem + "-mask.*"):
        hits = glob.glob(os.path.join(mask_dir, pattern))
        if hits:
            return sorted(hits)[0]
    return None


def boxes_to_mask(boxes, shape):
    """
    Creates a binary mask by filling (x, y, w, h) bounding boxes.
    Used for pixel-level IoU calculation on datasets that only provide box annotations
    (such as OSU Pedestrian), treating box interiors as anomaly regions.
    """
    m = np.zeros(shape[:2], np.uint8)
    for b in boxes:
        x, y, w, h = [int(v) for v in b[:4]]
        cv2.rectangle(m, (x, y), (x + w - 1, y + h - 1), 255, -1)
    return m


def mask_to_boxes(mask, min_area=20, label="Object"):
    """
    Converts each connected component in a GT mask into an (x, y, w, h, label) box.
    Used to compute object-level metrics on mask-only datasets.
    """
    m = (np.asarray(mask) > 0).astype(np.uint8)
    n, _, stats, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
    return [
        (int(stats[i, 0]), int(stats[i, 1]), int(stats[i, 2]), int(stats[i, 3]), label)
        for i in range(1, n)
        if stats[i, cv2.CC_STAT_AREA] >= min_area
    ]


def polygons_to_mask(polygons, shape):
    """Creates a mask from manual polygon annotations: [[(x1,y1),(x2,y2),...], ...]"""
    m = np.zeros(shape[:2], np.uint8)
    for poly in polygons:
        cv2.fillPoly(m, [np.asarray(poly, np.int32)], 255)
    return m


def auto_reference_mask(gray, percentile=99.0, min_value=200, open_ksize=3, close_ksize=5):
    """
    Automatic reference mask (pseudo ground-truth).

    When a dataset lacks GT masks, pixels in the RAW (pre-CLAHE) thermal image
    exceeding both a high percentile (e.g., 99%) and an absolute floor (e.g., 200)
    are treated as confirmed hot regions.

    NOTE: This is not a true manual label. Since it relies on intensity thresholding
    similar to the pipelines, metrics may look optimistic. It should be noted as
    "pseudo-GT" in the report and cross-checked with manually labeled samples.
    """
    g = gray if gray.ndim == 2 else cv2.cvtColor(gray, cv2.COLOR_BGR2GRAY)
    thr = max(float(np.percentile(g, percentile)), float(min_value))
    m = np.where(g >= thr, 255, 0).astype(np.uint8)
    if open_ksize > 1:
        m = cv2.morphologyEx(m, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (open_ksize, open_ksize)))
    if close_ksize > 1:
        m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (close_ksize, close_ksize)))
    return m


_IMG_LINE = re.compile(r"([\w\-.]+\.(?:bmp|png|jpg|jpeg|tif|tiff))", re.IGNORECASE)
_BOX_LINE = re.compile(r"[\[(]?\s*(-?\d+)[\s,]+(-?\d+)[\s,]+(-?\d+)[\s,]+(-?\d+)\s*[\])]?")


def parse_osu_groundtruth(path, box_format="xywh"):
    """
    Parses the OSU Thermal Pedestrian Database 'groundTruth.txt' file.

    The file lists each image filename (e.g., img_00012.bmp) followed by pedestrian
    bounding box coordinates. Because formatting varies slightly across versions,
    this tolerant parser handles:
      - Lines with an image extension -> starts a new image entry
      - Lines with 4 integers         -> adds a box to the current image
      - Other lines (comments, counts)-> ignored

    box_format:
      "xywh" -> (x, y, width, height)
      "xyxy" -> (x1, y1, x2, y2), automatically converted to xywh
    Switch box_format if rendered boxes appear misaligned.

    Returns
    -------
    dict: { "img_00012.bmp": [(x, y, w, h, "Human"), ...], ... }
    """
    gt = {}
    if not os.path.isfile(path):
        return gt
    current = None
    with open(path, "r", encoding="utf-8-sig", errors="ignore") as f:
        for raw in f:
            line = raw.strip()
            if not line or line.startswith(("#", "%")):
                continue
            img_m = _IMG_LINE.search(line)
            if img_m:
                current = os.path.basename(img_m.group(1))
                gt.setdefault(current, [])
                rest = line[img_m.end():]
                for bm in _BOX_LINE.finditer(rest):
                    gt[current].append(_mk_box(bm, box_format))
                continue
            if current is None:
                continue
            bm = _BOX_LINE.fullmatch(line)
            if bm:
                gt[current].append(_mk_box(bm, box_format))
    return gt


def _mk_box(match, box_format):
    a, b, c, d = [int(v) for v in match.groups()]
    if box_format == "xyxy":
        return (a, b, max(1, c - a), max(1, d - b), "Human")
    return (a, b, c, d, "Human")


class MetricAccumulator:
    """
    Accumulates evaluation metrics across multiple images.
      - micro : sums all TP/FP/FN first and computes metrics once (weights larger objects more)
      - macro : computes metrics per image and averages them equally
    """

    def __init__(self):
        self.tp = self.fp = self.fn = 0
        self.per_image = []

    def add(self, pred_mask, gt_mask):
        m = pixel_metrics(pred_mask, gt_mask)
        self.tp += m["TP"]
        self.fp += m["FP"]
        self.fn += m["FN"]
        self.per_image.append(m)
        return m

    def micro(self):
        return metrics_from_counts(self.tp, self.fp, self.fn)

    def macro(self):
        if not self.per_image:
            return {"IoU": 0.0, "Precision": 0.0, "Recall": 0.0, "F1": 0.0}
        keys = ("IoU", "Precision", "Recall", "F1")
        return {k: float(np.mean([m[k] for m in self.per_image])) for k in keys}


# 4) SPEED MEASUREMENT
class Timer:
    """
    Simple stopwatch context manager. Usage:
        t = Timer()
        with t:
            pipeline(frame)
        print(t.ms_per_frame, t.fps)
    """

    def __init__(self):
        self.times = []
        self._t0 = None

    def __enter__(self):
        self._t0 = time.perf_counter()
        return self

    def __exit__(self, *exc):
        self.times.append(time.perf_counter() - self._t0)
        return False

    @property
    def ms_per_frame(self):
        return 1000.0 * float(np.mean(self.times)) if self.times else 0.0

    @property
    def fps(self):
        return 1000.0 / self.ms_per_frame if self.ms_per_frame > 0 else 0.0


def measure_fps(func, inputs, warmup=2, repeats=1):
    """
    Runs `func(x)` across all items in `inputs` and measures average execution time.
    The first `warmup` calls are excluded from timing (cache warm-up).

    Returns
    -------
    dict: {"ms_per_frame": float, "FPS": float, "n": int}
    """
    inputs = list(inputs)
    for x in inputs[:warmup]:
        func(x)
    t = Timer()
    for _ in range(repeats):
        for x in inputs:
            with t:
                func(x)
    return {"ms_per_frame": t.ms_per_frame, "FPS": t.fps, "n": len(t.times)}


# 5) ALARM PANEL AND CSV LOGGER
CSV_HEADER = [
    "timestamp", "source", "frame_id", "alert_type", "message",
    "n_objects", "total_area_px", "max_intensity", "bboxes",
]

# CSV format for Turkish-locale Microsoft Excel: ";" column separator, "," decimal mark
CSV_SEP = ";"
CSV_DECIMAL = ","


def _excel_value(v):
    """Writes floats with a comma decimal mark (255.0 -> 255,0); other values unchanged."""
    if isinstance(v, float):
        return repr(v).replace(".", CSV_DECIMAL)
    return v


class AlarmPanel:
    """
    Module 4: Alarm and alert mechanism.

    Rules
    -----
    FIRE ALARM : Triggered if total area of "Fire" regions exceeds `fire_area_ratio`
                 of the image area OR any "Fire" region's max intensity exceeds
                 `fire_intensity`.
    INTRUDER   : Triggered if at least one "Human" region's area exceeds
                 `intruder_area_ratio` of the image area.

    To reduce false alarms, conditions must hold for at least `min_consecutive`
    consecutive frames (use 1 for single-frame images). To avoid duplicate CSV logs,
    repeated alerts of the same type are logged once every `cooldown_frames` frames.

    Usage
    -----
        panel = AlarmPanel(log_path="outputs/logs/alerts.csv")
        annotated, alerts = panel.process(frame, regions, frame_id=12, source="seq01")
    """

    def __init__(self, log_path=DEFAULT_LOG_PATH, fire_area_ratio=0.002, fire_intensity=250,
                 intruder_area_ratio=0.0008, min_consecutive=2, cooldown_frames=15,
                 reset_log=False, colormap=None):
        self.log_path = log_path
        self.fire_area_ratio = fire_area_ratio
        self.fire_intensity = fire_intensity
        self.intruder_area_ratio = intruder_area_ratio
        self.min_consecutive = max(1, int(min_consecutive))
        self.cooldown_frames = max(1, int(cooldown_frames))
        self.colormap = colormap
        self._streak = {"FIRE": 0, "INTRUDER": 0}
        self._last_logged = {"FIRE": -10 ** 9, "INTRUDER": -10 ** 9}
        self._frame_counter = 0
        self.history = []

        os.makedirs(os.path.dirname(os.path.abspath(log_path)), exist_ok=True)
        if reset_log or not os.path.isfile(log_path):
            # utf-8-sig writes a BOM at the start of the new file (Excel then reads it as UTF-8)
            with open(log_path, "w", newline="", encoding="utf-8-sig") as f:
                csv.writer(f, delimiter=CSV_SEP).writerow(CSV_HEADER)

    #decision logic
    def evaluate(self, regions, image_shape):
        """Checks which alert conditions are met on this frame (before streak check)."""
        area = float(image_shape[0] * image_shape[1])
        fires = [r for r in regions if r["class"] == "Fire"]
        humans = [r for r in regions if r["class"] == "Human"]
        fire_area = sum(r["area"] for r in fires)
        fire_hit = bool(fires) and (
            fire_area / area >= self.fire_area_ratio
            or max(r["max_intensity"] for r in fires) >= self.fire_intensity
        )
        intr = [r for r in humans if r["area"] / area >= self.intruder_area_ratio]
        return {"FIRE": (fire_hit, fires), "INTRUDER": (bool(intr), intr)}

    #main processing
    def process(self, image, regions, frame_id=None, source=""):
        """
        Evaluates alert rules for a frame, logs to CSV if active, and returns
        an annotated image with Bounding Boxes and alert banners.

        Returns
        -------
        annotated : BGR image
        alerts    : list[dict] active alerts on this frame
        """
        if frame_id is None:
            frame_id = self._frame_counter
        self._frame_counter += 1

        status = self.evaluate(regions, image.shape)
        alerts = []
        for kind in ("FIRE", "INTRUDER"):
            hit, objs = status[kind]
            self._streak[kind] = self._streak[kind] + 1 if hit else 0
            if self._streak[kind] >= self.min_consecutive:
                msg = "ALARM: FIRE DETECTED" if kind == "FIRE" else "WARNING: INTRUDER"
                alert = {
                    "timestamp": datetime.now().isoformat(timespec="milliseconds"),
                    "source": source,
                    "frame_id": frame_id,
                    "alert_type": kind,
                    "message": msg,
                    "n_objects": len(objs),
                    "total_area_px": int(sum(o["area"] for o in objs)),
                    "max_intensity": round(max(o["max_intensity"] for o in objs), 1),
                    "bboxes": ";".join(f"{o['bbox'][0]},{o['bbox'][1]},{o['bbox'][2]},{o['bbox'][3]}" for o in objs),
                }
                alerts.append(alert)
                if frame_id - self._last_logged[kind] >= self.cooldown_frames or frame_id < self._last_logged[kind]:
                    self._write(alert)
                    self._last_logged[kind] = frame_id

        annotated = draw_detections(image, regions, colormap=self.colormap)
        annotated = self.draw_overlay(annotated, alerts, frame_id, source)
        self.history.append({"frame_id": frame_id, "alerts": [a["alert_type"] for a in alerts]})
        return annotated, alerts

    def _write(self, alert):
        # Plain utf-8 when appending, so no second BOM is written in the middle of the file
        with open(self.log_path, "a", newline="", encoding="utf-8") as f:
            csv.writer(f, delimiter=CSV_SEP).writerow([_excel_value(alert[k]) for k in CSV_HEADER])

    #visualization
    @staticmethod
    def draw_overlay(image_bgr, alerts, frame_id=None, source=""):
        """Draws alert banners at the top and a status footer (timestamp, frame ID) at the bottom."""
        out = to_bgr(image_bgr)
        h, w = out.shape[:2]
        fs = max(0.45, w / 900.0)
        band_h = int(28 * fs / 0.6)
        y = 0
        for a in alerts:
            color = (0, 0, 220) if a["alert_type"] == "FIRE" else (0, 140, 255)
            overlay = out.copy()
            cv2.rectangle(overlay, (0, y), (w, y + band_h), color, -1)
            out = cv2.addWeighted(overlay, 0.75, out, 0.25, 0)
            cv2.putText(
                out, f"{a['message']}  ({a['n_objects']} obj)", (8, y + int(band_h * 0.72)),
                cv2.FONT_HERSHEY_SIMPLEX, fs, (255, 255, 255), 2, cv2.LINE_AA
            )
            y += band_h
        if not alerts:
            cv2.putText(
                out, "STATUS: NORMAL", (8, int(band_h * 0.72)), cv2.FONT_HERSHEY_SIMPLEX,
                fs * 0.8, (0, 200, 0), 2, cv2.LINE_AA
            )
        stamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        footer = f"{stamp} | frame {frame_id} | {source}"
        cv2.rectangle(out, (0, h - band_h + 4), (w, h), (30, 30, 30), -1)
        cv2.putText(out, footer, (6, h - 8), cv2.FONT_HERSHEY_SIMPLEX, fs * 0.7, (230, 230, 230), 1, cv2.LINE_AA)
        return out

    def read_log(self):
        """Returns the CSV log file as a pandas DataFrame."""
        import pandas as pd
        return pd.read_csv(self.log_path, sep=CSV_SEP, decimal=CSV_DECIMAL, encoding="utf-8-sig")


# 6) DASHBOARD COMPOSITION AND VIDEO EXPORT
def compose_dashboard(panels, cols=3, panel_size=None, title_h=24):
    """
    Combines multiple intermediate outputs (raw, mask, diff, result...) into a
    single titled grid image.

    panels     : [(title, image), ...] (grayscale or BGR)
    panel_size : (width, height). Defaults to the first image's dimensions.
    """
    if not panels:
        raise ValueError("At least one panel must be provided.")
    if panel_size is None:
        h0, w0 = panels[0][1].shape[:2]
        panel_size = (w0, h0)
    pw, ph = panel_size
    tiles = []
    for name, img in panels:
        tile = cv2.resize(to_bgr(img), (pw, ph), interpolation=cv2.INTER_NEAREST)
        header = np.full((title_h, pw, 3), 40, np.uint8)
        cv2.putText(header, name, (6, title_h - 7), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
        tiles.append(np.vstack([header, tile]))
    while len(tiles) % cols:
        tiles.append(np.zeros_like(tiles[0]))
    rows = [np.hstack(tiles[i:i + cols]) for i in range(0, len(tiles), cols)]
    return np.vstack(rows)


def save_video(frames, path, fps=10):
    """Saves a list of BGR frames as an MP4 (mp4v) video file."""
    if not frames:
        return None
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    h, w = frames[0].shape[:2]
    writer = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
    for f in frames:
        writer.write(cv2.resize(to_bgr(f), (w, h)))
    writer.release()
    return path


def save_image(path, img):
    """Saves an image safely even when file paths contain non-ASCII characters."""
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    ext = os.path.splitext(path)[1] or ".png"
    ok, buf = cv2.imencode(ext, img)
    if ok:
        buf.tofile(path)
    return ok