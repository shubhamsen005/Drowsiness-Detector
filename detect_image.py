"""
detect_image.py
---------------
Run drowsiness detection on a single image or a folder of images.

Usage:
    python detect_image.py --weights best.pt --source image.jpg
    python detect_image.py --weights best.pt --source images_folder/
    python detect_image.py --weights best.pt --source image.jpg --save
"""

import argparse
import cv2
import os
from pathlib import Path
from ultralytics import YOLO

FONT         = cv2.FONT_HERSHEY_DUPLEX
COLOR_OPEN   = (50, 220, 50)    # green
COLOR_CLOSED = (0, 100, 255)    # orange
COLOR_ALERT  = (0, 0, 220)      # red
COLOR_WHITE  = (255, 255, 255)
COLOR_BLACK  = (0, 0, 0)

IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def process_image(model, img_path: Path, save: bool, conf: float):
    frame = cv2.imread(str(img_path))
    if frame is None:
        print(f"[WARN] Could not read: {img_path}")
        return

    results = model(frame, conf=conf, verbose=False)[0]

    has_closed = False
    has_open   = False

    for box in results.boxes:
        cls   = int(box.cls[0])
        score = float(box.conf[0])
        x1, y1, x2, y2 = map(int, box.xyxy[0])
        label = model.names[cls]
        color = COLOR_OPEN if label == "open" else COLOR_CLOSED

        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
        tag = f"{label} {score:.2f}"
        cv2.putText(frame, tag, (x1, y1 - 6), FONT, 0.6, color, 1)

        if label == "open":   has_open   = True
        if label == "closed": has_closed = True

    # ── Status banner ─────────────────────────────────────────────────────
    h, w = frame.shape[:2]
    if has_closed and not has_open:
        status      = "DROWSY - Eyes Closed"
        banner_col  = COLOR_ALERT
    elif has_open:
        status      = "AWAKE - Eyes Open"
        banner_col  = COLOR_OPEN
    else:
        status      = "No Eyes Detected"
        banner_col  = (100, 100, 100)

    cv2.rectangle(frame, (0, h - 40), (w, h), banner_col, -1)
    (tw, _), _ = cv2.getTextSize(status, FONT, 0.8, 2)
    cv2.putText(frame, status, ((w - tw) // 2, h - 10),
                FONT, 0.8, COLOR_WHITE, 2)

    # ── Save or show ──────────────────────────────────────────────────────
    if save:
        out_dir = Path("detection_results")
        out_dir.mkdir(exist_ok=True)
        out_path = out_dir / img_path.name
        cv2.imwrite(str(out_path), frame)
        print(f"[SAVED] {out_path}  →  {status}")
    else:
        win = f"Result: {img_path.name}"
        cv2.namedWindow(win, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(win, min(w, 960), min(h, 720))
        cv2.imshow(win, frame)
        print(f"[{status}] {img_path.name}  — press any key for next image")
        cv2.waitKey(0)
        cv2.destroyAllWindows()


def run(weights: str, source: str, save: bool, conf: float):
    model  = YOLO(weights)
    source = Path(source)

    if source.is_dir():
        images = [f for f in source.iterdir() if f.suffix.lower() in IMG_EXTS]
        print(f"Found {len(images)} images in {source}")
        for img in sorted(images):
            process_image(model, img, save, conf)
    elif source.is_file() and source.suffix.lower() in IMG_EXTS:
        process_image(model, source, save, conf)
    else:
        print(f"[ERROR] '{source}' is not a valid image or folder.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--weights", required=True,  help="Path to best.pt")
    parser.add_argument("--source",  required=True,  help="Image file or folder path")
    parser.add_argument("--save",    action="store_true",
                        help="Save results to detection_results/ instead of showing")
    parser.add_argument("--conf",    type=float, default=0.45)
    args = parser.parse_args()
    run(args.weights, args.source, args.save, args.conf)
