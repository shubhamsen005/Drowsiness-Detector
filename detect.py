"""
detect.py
---------
Real-time drowsiness detection via webcam using a trained YOLO26 model.

Logic:
  • Detects eyes in each frame and classifies them as 'open' or 'closed'.
  • If eyes are detected as closed for EYE_CLOSED_FRAMES consecutive frames
    → triggers a full-screen WARNING overlay on screen.
  • Drowsiness state clears as soon as open eyes are detected again.

Usage:
    python detect.py --weights runs/train/drowsiness_v1/weights/best.pt
    python detect.py --weights best.pt --source 0 --conf 0.5
"""

import argparse
import time
import cv2
import numpy as np
from ultralytics import YOLO

# ── Tuneable constants ────────────────────────────────────────────────────────
EYE_CLOSED_FRAMES = 20      # consecutive closed-eye frames before alert fires
CONF_THRESHOLD    = 0.45    # minimum detection confidence to count
FONT              = cv2.FONT_HERSHEY_DUPLEX

# ── Colors (BGR) ──────────────────────────────────────────────────────────────
COLOR_OPEN    = (50, 220, 50)      # green
COLOR_CLOSED  = (0, 100, 255)      # orange
COLOR_ALERT   = (0, 0, 220)        # red
COLOR_WHITE   = (255, 255, 255)
COLOR_BLACK   = (0, 0, 0)


def overlay_warning(frame: np.ndarray, elapsed: float) -> np.ndarray:
    """Draw a semi-transparent red warning overlay with pulsing border."""
    h, w = frame.shape[:2]
    overlay = frame.copy()

    # red tint
    overlay[:, :, 2] = np.clip(overlay[:, :, 2].astype(int) + 80, 0, 255)
    frame = cv2.addWeighted(overlay, 0.55, frame, 0.45, 0)

    # pulsing border
    pulse = int(abs(np.sin(elapsed * 3)) * 10) + 4
    cv2.rectangle(frame, (0, 0), (w - 1, h - 1), COLOR_ALERT, pulse)

    # main warning text
    text = "⚠  DROWSINESS DETECTED  ⚠"
    (tw, th), _ = cv2.getTextSize(text, FONT, 1.4, 2)
    tx = (w - tw) // 2
    ty = h // 2

    # shadow
    cv2.putText(frame, text, (tx + 2, ty + 2), FONT, 1.4, COLOR_BLACK, 3)
    cv2.putText(frame, text, (tx, ty),         FONT, 1.4, COLOR_WHITE,  2)

    # sub-text
    sub = "Please take a break!"
    (sw, _), _ = cv2.getTextSize(sub, FONT, 0.8, 1)
    cv2.putText(frame, sub, ((w - sw) // 2, ty + 50), FONT, 0.8, COLOR_WHITE, 1)

    return frame


def draw_hud(frame: np.ndarray, closed_count: int, fps: float,
             alert_active: bool) -> None:
    """Draws top-left HUD: FPS, closed-eye counter, status bar."""
    h, w = frame.shape[:2]

    bar_w   = 220
    bar_h   = 18
    fill    = min(int(bar_w * closed_count / EYE_CLOSED_FRAMES), bar_w)
    bar_color = COLOR_ALERT if alert_active else COLOR_CLOSED

    # background pill
    cv2.rectangle(frame, (10, 10), (10 + bar_w, 10 + bar_h + 50),
                  (20, 20, 20), -1)

    # progress bar
    cv2.rectangle(frame, (10, 40), (10 + fill, 40 + bar_h), bar_color, -1)
    cv2.rectangle(frame, (10, 40), (10 + bar_w, 40 + bar_h), COLOR_WHITE, 1)

    cv2.putText(frame, f"FPS: {fps:.1f}", (15, 28), FONT, 0.55, COLOR_WHITE, 1)
    cv2.putText(frame,
                f"Closed: {closed_count}/{EYE_CLOSED_FRAMES}",
                (15, 72), FONT, 0.5, COLOR_WHITE, 1)


def run(weights: str, source: int | str, conf: float):
    model  = YOLO(weights)
    cap    = cv2.VideoCapture(source)

    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video source: {source}")

    closed_count  = 0
    alert_active  = False
    alert_start   = 0.0
    prev_time     = time.time()

    cv2.namedWindow("Drowsiness Detector", cv2.WINDOW_NORMAL)
    cv2.resizeWindow("Drowsiness Detector", 960, 720)

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        # ── Inference ────────────────────────────────────────────────────
        results = model(frame, conf=conf, verbose=False)[0]

        has_open   = False
        has_closed = False

        for box in results.boxes:
            cls   = int(box.cls[0])
            score = float(box.conf[0])
            x1, y1, x2, y2 = map(int, box.xyxy[0])

            label = model.names[cls]
            color = COLOR_OPEN if label == "open" else COLOR_CLOSED

            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
            tag = f"{label} {score:.2f}"
            cv2.putText(frame, tag, (x1, y1 - 6), FONT, 0.55, color, 1)

            if label == "open":
                has_open = True
            elif label == "closed":
                has_closed = True

        # ── State machine ────────────────────────────────────────────────
        if has_closed and not has_open:
            closed_count += 1
        else:
            closed_count = max(0, closed_count - 2)   # quick recovery

        if closed_count >= EYE_CLOSED_FRAMES:
            if not alert_active:
                alert_start  = time.time()
                alert_active = True
        else:
            alert_active = False

        # ── Render ───────────────────────────────────────────────────────
        if alert_active:
            frame = overlay_warning(frame, time.time() - alert_start)

        now = time.time()
        fps = 1.0 / max(now - prev_time, 1e-6)
        prev_time = now

        draw_hud(frame, closed_count, fps, alert_active)

        cv2.imshow("Drowsiness Detector", frame)
        if cv2.waitKey(1) & 0xFF in (ord("q"), 27):   # q or ESC to quit
            break

    cap.release()
    cv2.destroyAllWindows()
    print("Detection session ended.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--weights", required=True,
                        help="Path to trained best.pt weights")
    parser.add_argument("--source",  default=0,
                        help="Webcam index (0,1…) or video file path")
    parser.add_argument("--conf",    type=float, default=CONF_THRESHOLD,
                        help="Detection confidence threshold (0-1)")
    args = parser.parse_args()

    # allow numeric string → int for webcam
    source = int(args.source) if str(args.source).isdigit() else args.source
    run(args.weights, source, args.conf)
