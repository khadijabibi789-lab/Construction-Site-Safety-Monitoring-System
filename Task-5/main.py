"""
Construction Site Safety Monitoring System
==========================================
Detects workers (persons) using YOLOv8, then checks each worker's head
region for a hard helmet and torso region for a high-visibility safety
vest using HSV color analysis. Workers missing either piece of PPE are
flagged with a red warning; fully equipped workers get a green label.

Outputs:
  - On-screen live preview (press 'q' to quit early)
  - Saved annotated video next to the source (output_<name>.mp4)
  - Per-frame console summary (total / safe / unsafe counts)
"""

import os
import sys
import glob
import time
from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
DOWNLOADS_DIR = Path(os.path.expanduser("~")) / "Downloads"
MODEL_PATH = Path(os.path.expanduser("~")) / "HUAWEI_HCCDA_AI" / "yolov8n.pt"
OUTPUT_DIR = Path(__file__).resolve().parent / "output"

PERSON_CLASS_ID = 0  # COCO "person"

# Detection confidence thresholds
YOLO_CONF = 0.35
# Minimum fraction of colored pixels in a region to consider PPE present
HELMET_PIXEL_RATIO = 0.04
VEST_PIXEL_RATIO = 0.05

# Display sizing (process large 4K frames faster; output keeps this size)
MAX_DISPLAY_WIDTH = 1280

# Colors (BGR)
COLOR_SAFE = (0, 200, 0)
COLOR_UNSAFE = (0, 0, 255)
COLOR_HELMET = (255, 255, 0)
COLOR_VEST = (0, 165, 255)
COLOR_PERSON = (200, 200, 200)
COLOR_HUD_BG = (30, 30, 45)
COLOR_HUD_TEXT = (255, 255, 255)


# ---------------------------------------------------------------------------
# PPE color masks (HSV)
# ---------------------------------------------------------------------------
def _build_hsv_mask(hsv, ranges):
    mask = np.zeros(hsv.shape[:2], dtype=np.uint8)
    for lo, hi in ranges:
        mask |= cv2.inRange(hsv, np.array(lo, np.uint8), np.array(hi, np.uint8))
    return mask


def helmet_mask(bgr_region):
    """Hard hats: yellow, white, blue, red, orange."""
    hsv = cv2.cvtColor(bgr_region, cv2.COLOR_BGR2HSV)
    ranges = [
        ((20, 100, 100), (35, 255, 255)),    # yellow
        ((0, 0, 180), (180, 40, 255)),       # white
        ((100, 100, 100), (130, 255, 255)),  # blue
        ((0, 100, 100), (10, 255, 255)),     # red-low
        ((170, 100, 100), (180, 255, 255)),  # red-high
        ((11, 100, 100), (19, 255, 255)),    # orange
    ]
    return _build_hsv_mask(hsv, ranges)


def vest_mask(bgr_region):
    """High-visibility vests: orange, yellow-green, bright yellow."""
    hsv = cv2.cvtColor(bgr_region, cv2.COLOR_BGR2HSV)
    ranges = [
        ((11, 120, 120), (25, 255, 255)),    # orange / bright yellow
        ((25, 80, 120), (40, 255, 255)),     # yellow-green hi-vis
        ((45, 100, 100), (75, 255, 255)),    # green hi-vis
    ]
    return _build_hsv_mask(hsv, ranges)


def has_ppe(region_bgr, mask_fn, ratio_threshold):
    if region_bgr.size == 0:
        return False
    mask = mask_fn(region_bgr)
    # light denoise
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    ratio = float(np.count_nonzero(mask)) / mask.size
    return ratio >= ratio_threshold


# ---------------------------------------------------------------------------
# Drawing helpers
# ---------------------------------------------------------------------------
def draw_label(img, text, org, bg_color, text_color=COLOR_HUD_TEXT, scale=0.6, thick=2):
    (tw, th), base = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, thick)
    x, y = org
    cv2.rectangle(img, (x, y - th - base), (x + tw + 6, y + 3), bg_color, -1)
    cv2.putText(img, text, (x + 3, y), cv2.FONT_HERSHEY_SIMPLEX, scale, text_color, thick, cv2.LINE_AA)


def draw_hud(img, total, safe, unsafe, fps):
    h, w = img.shape[:2]
    panel_h = 70
    cv2.rectangle(img, (0, 0), (w, panel_h), COLOR_HUD_BG, -1)
    cv2.line(img, (0, panel_h), (w, panel_h), (90, 90, 120), 1)

    title = "CONSTRUCTION SITE SAFETY MONITOR"
    cv2.putText(img, title, (15, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (180, 180, 255), 2, cv2.LINE_AA)

    stats = f"Workers: {total}   Safe: {safe}   Unsafe: {unsafe}   FPS: {fps:4.1f}"
    cv2.putText(img, stats, (15, 55), cv2.FONT_HERSHEY_SIMPLEX, 0.55, COLOR_HUD_TEXT, 1, cv2.LINE_AA)

    status_text = "ALL CLEAR" if unsafe == 0 else f"!! {unsafe} WORKER(S) MISSING PPE !!"
    status_color = COLOR_SAFE if unsafe == 0 else COLOR_UNSAFE
    (tw, th), base = cv2.getTextSize(status_text, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
    cv2.putText(img, status_text, (w - tw - 15, 45), cv2.FONT_HERSHEY_SIMPLEX, 0.6, status_color, 2, cv2.LINE_AA)


# ---------------------------------------------------------------------------
# Video discovery
# ---------------------------------------------------------------------------
def find_video():
    patterns = ["*.mp4", "*.avi", "*.mov", "*.mkv", "*.wmv", "*.flv"]
    candidates = []
    for pat in patterns:
        candidates.extend(sorted(glob.glob(str(DOWNLOADS_DIR / pat))))
    if not candidates:
        return None
    # Prefer files whose name hints at construction/people; else newest
    for c in candidates:
        low = os.path.basename(c).lower()
        if any(k in low for k in ("construct", "site", "worker", "build", "safety")):
            return c
    return candidates[-1]


# ---------------------------------------------------------------------------
# Main processing
# ---------------------------------------------------------------------------
def process_video(video_path, model_path):
    if not os.path.isfile(video_path):
        print(f"[ERROR] Video not found: {video_path}")
        return
    if not os.path.isfile(model_path):
        print(f"[ERROR] YOLO model not found: {model_path}")
        return

    print(f"[INFO] Loading YOLO model: {model_path}")
    model = YOLO(str(model_path))

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print(f"[ERROR] Cannot open video: {video_path}")
        return

    src_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    src_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    print(f"[INFO] Source: {video_path}")
    print(f"[INFO] Resolution: {src_w}x{src_h} @ {fps:.2f} fps, frames={total_frames}")

    scale = 1.0
    if src_w > MAX_DISPLAY_WIDTH:
        scale = MAX_DISPLAY_WIDTH / src_w
    out_w, out_h = int(src_w * scale), int(src_h * scale)
    print(f"[INFO] Processing/output size: {out_w}x{out_h}")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    stem = Path(video_path).stem
    out_path = OUTPUT_DIR / f"output_{stem}.mp4"
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(out_path), fourcc, fps, (out_w, out_h))
    if not writer.isOpened():
        print("[ERROR] Could not open VideoWriter")
        cap.release()
        return
    print(f"[INFO] Writing output to: {out_path}")

    frame_idx = 0
    prev_t = time.time()
    smoothed_fps = 0.0
    window = "Safety Monitor (press 'q' to quit)"
    display_ok = True
    try:
        cv2.namedWindow(window, cv2.WINDOW_NORMAL)
    except cv2.error:
        display_ok = False
        print("[WARN] OpenCV display unavailable (headless). Output video will still be saved.")

    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            frame_idx += 1

            if scale != 1.0:
                frame = cv2.resize(frame, (out_w, out_h), interpolation=cv2.INTER_AREA)

            results = model.predict(frame, conf=YOLO_CONF, classes=[PERSON_CLASS_ID],
                                    verbose=False, imgsz=640)

            total_workers = 0
            safe_workers = 0
            unsafe_workers = 0

            boxes = results[0].boxes
            if boxes is not None and len(boxes) > 0:
                xyxy = boxes.xyxy.cpu().numpy()
                confs = boxes.conf.cpu().numpy()
                for (x1, y1, x2, y2), conf in zip(xyxy, confs):
                    x1i, y1i, x2i, y2i = map(int, (x1, y1, x2, y2))
                    x1i = max(0, x1i); y1i = max(0, y1i)
                    x2i = min(frame.shape[1], x2i); y2i = min(frame.shape[0], y2i)
                    if x2i - x1i < 10 or y2i - y1i < 10:
                        continue

                    total_workers += 1
                    bw = x2i - x1i
                    bh = y2i - y1i

                    # Head region: top 25% of the person box
                    head_y1 = y1i
                    head_y2 = min(y2i, y1i + int(bh * 0.25))
                    head = frame[head_y1:head_y2, x1i:x2i]
                    helmet = has_ppe(head, helmet_mask, HELMET_PIXEL_RATIO)

                    # Torso region: 25%..70% of the person box
                    torso_y1 = y1i + int(bh * 0.25)
                    torso_y2 = min(y2i, y1i + int(bh * 0.70))
                    torso = frame[torso_y1:torso_y2, x1i:x2i]
                    vest = has_ppe(torso, vest_mask, VEST_PIXEL_RATIO)

                    equipped = helmet and vest
                    if equipped:
                        safe_workers += 1
                    else:
                        unsafe_workers += 1

                    main_color = COLOR_SAFE if equipped else COLOR_UNSAFE
                    cv2.rectangle(frame, (x1i, y1i), (x2i, y2i), main_color, 3)

                    # PPE sub-indicators (thin lines on left edge of box)
                    cv2.rectangle(frame, (x1i, head_y1), (x1i + 6, head_y2),
                                  COLOR_HELMET if helmet else (0, 0, 120), -1)
                    cv2.rectangle(frame, (x1i, torso_y1), (x1i + 6, torso_y2),
                                  COLOR_VEST if vest else (0, 0, 120), -1)

                    if equipped:
                        label = f"SAFE worker ({conf:.2f})"
                        draw_label(frame, label, (x1i, max(20, y1i - 8)), (0, 120, 0))
                    else:
                        missing = []
                        if not helmet:
                            missing.append("HELMET")
                        if not vest:
                            missing.append("VEST")
                        label = f"!! NO {'+'.join(missing)} ({conf:.2f})"
                        draw_label(frame, label, (x1i, max(20, y1i - 8)), (0, 0, 160),
                                   text_color=(255, 255, 255))

            now = time.time()
            inst_fps = 1.0 / max(1e-6, now - prev_t)
            prev_t = now
            smoothed_fps = 0.9 * smoothed_fps + 0.1 * inst_fps if smoothed_fps else inst_fps

            draw_hud(frame, total_workers, safe_workers, unsafe_workers, smoothed_fps)

            writer.write(frame)
            if display_ok:
                try:
                    cv2.imshow(window, frame)
                except cv2.error:
                    display_ok = False

            if frame_idx % 15 == 0:
                print(f"[FRAME {frame_idx}/{total_frames}] "
                      f"workers={total_workers} safe={safe_workers} unsafe={unsafe_workers} "
                      f"fps={smoothed_fps:.1f}")

            if display_ok and (cv2.waitKey(1) & 0xFF) == ord('q'):
                print("[INFO] Quit requested by user.")
                break
    finally:
        cap.release()
        writer.release()
        cv2.destroyAllWindows()

    print(f"[DONE] Processed {frame_idx} frames.")
    print(f"[DONE] Output saved to: {out_path}")


def main():
    video = find_video()
    if not video:
        print(f"[ERROR] No video file found in {DOWNLOADS_DIR}")
        sys.exit(1)
    process_video(video, str(MODEL_PATH))


if __name__ == "__main__":
    main()