"""
app.py
------
Full GUI for drowsiness detection with MediaPipe face detection.
Pipeline: Frame → MediaPipe detects face → crop face → YOLO classifies eyes

Supports: Image upload, Video upload, Live Webcam — no terminal needed.

Usage:
    python app.py --weights "path/to/best.pt"
    python app.py  (browse for weights on first run)
"""

import argparse
import threading
import tkinter as tk
from tkinter import filedialog, messagebox
from pathlib import Path
import cv2
import numpy as np
from ultralytics import YOLO
from PIL import Image, ImageTk
import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision as mp_vision
import urllib.request
import os

# ── Colors ────────────────────────────────────────────────────────────────────
BG      = "#0f0f13"
CARD    = "#1a1a24"
ACCENT  = "#6c63ff"
GREEN   = "#22c55e"
RED     = "#ef4444"
ORANGE  = "#f97316"
TEXT    = "#f1f5f9"
SUBTEXT = "#94a3b8"
BORDER  = "#2e2e3e"
YELLOW  = "#eab308"

CONF              = 0.40
EYE_CLOSED_FRAMES = 20
FONT              = cv2.FONT_HERSHEY_DUPLEX
FACE_PAD          = 0.25

MODEL       = None
FACE_DETECT = None


# ── Setup MediaPipe ───────────────────────────────────────────────────────────

FACE_MODEL_PATH = "blaze_face_short_range.tflite"
FACE_MODEL_URL  = "https://storage.googleapis.com/mediapipe-models/face_detector/blaze_face_short_range/float16/1/blaze_face_short_range.tflite"

def init_face_detector():
    global FACE_DETECT
    # Download the tflite model if not already present
    if not os.path.exists(FACE_MODEL_PATH):
        print("Downloading MediaPipe face model (~1MB)...")
        urllib.request.urlretrieve(FACE_MODEL_URL, FACE_MODEL_PATH)
        print("Done.")
    base_options = mp_python.BaseOptions(model_asset_path=FACE_MODEL_PATH)
    options      = mp_vision.FaceDetectorOptions(
        base_options=base_options,
        min_detection_confidence=0.4
    )
    FACE_DETECT = mp_vision.FaceDetector.create_from_options(options)


# ── Model ─────────────────────────────────────────────────────────────────────

def load_model(path: str) -> bool:
    global MODEL
    try:
        MODEL = YOLO(path)
        return True
    except Exception as e:
        messagebox.showerror("Model Error", str(e))
        return False


# ── Core pipeline ─────────────────────────────────────────────────────────────

def detect_faces(frame_bgr: np.ndarray):
    """
    Returns list of (x1, y1, x2, y2) eye-region bounding boxes.
    Uses MediaPipe eye keypoints (left eye + right eye) to crop
    tightly around just the eyes rather than the whole face.
    """
    h, w   = frame_bgr.shape[:2]
    rgb    = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
    mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
    result = FACE_DETECT.detect(mp_img)
    boxes  = []

    for det in result.detections:
        kps = det.keypoints   # list of NormalizedKeypoint
        # keypoint 0 = right eye, keypoint 1 = left eye
        if len(kps) < 2:
            # fallback to face box if keypoints missing
            bb    = det.bounding_box
            pad_x = int(bb.width  * 0.10)
            pad_y = int(bb.height * 0.10)
            boxes.append((
                max(0, bb.origin_x - pad_x),
                max(0, bb.origin_y - pad_y),
                min(w, bb.origin_x + bb.width  + pad_x),
                min(h, bb.origin_y + bb.height + pad_y),
            ))
            continue

        # pixel coords of both eyes
        ex = [int(kps[i].x * w) for i in range(2)]
        ey = [int(kps[i].y * h) for i in range(2)]

        # center and spread of the two eyes
        cx      = (ex[0] + ex[1]) // 2
        cy      = (ey[0] + ey[1]) // 2
        eye_dist = max(abs(ex[0] - ex[1]), 10)   # distance between eyes

        # build a box: wide enough to cover both eyes + padding
        pad_x = int(eye_dist * 0.9)
        pad_y = int(eye_dist * 0.6)

        x1 = max(0, cx - eye_dist - pad_x)
        x2 = min(w, cx + eye_dist + pad_x)
        y1 = max(0, cy - pad_y)
        y2 = min(h, cy + pad_y)

        if x2 > x1 and y2 > y1:
            boxes.append((x1, y1, x2, y2))

    return boxes


def run_inference(frame: np.ndarray):
    """
    Full pipeline:
      1. MediaPipe detects faces in the full frame
      2. Each face crop is passed to YOLO
      3. Results are drawn back onto the full frame
    Returns (annotated_frame, status_text, status_color)
    """
    out      = frame.copy()
    h, w     = frame.shape[:2]
    has_open = has_closed = False

    face_boxes = detect_faces(frame)

    if not face_boxes:
        # No face found — fall back to running YOLO on full frame
        face_boxes = [(0, 0, w, h)]
        fallback = True
    else:
        fallback = False

    for (fx1, fy1, fx2, fy2) in face_boxes:
        face_crop = frame[fy1:fy2, fx1:fx2]
        if face_crop.size == 0:
            continue

        # Draw face box (subtle blue) so user can see what was detected
        if not fallback:
            cv2.rectangle(out, (fx1, fy1), (fx2, fy2), (255, 180, 0), 1)

        # Run YOLO on the face crop
        results = MODEL(face_crop, conf=CONF, verbose=False)[0]

        for box in results.boxes:
            cls   = int(box.cls[0])
            score = float(box.conf[0])
            # translate crop coords back to full frame coords
            ex1, ey1, ex2, ey2 = map(int, box.xyxy[0])
            ex1 += fx1; ey1 += fy1
            ex2 += fx1; ey2 += fy1

            label = MODEL.names[cls]
            color = (50, 220, 50) if label == "open" else (0, 100, 255)
            cv2.rectangle(out, (ex1, ey1), (ex2, ey2), color, 2)
            cv2.putText(out, f"{label} {score:.2f}",
                        (ex1, max(ey1 - 6, 10)), FONT, 0.55, color, 1)

            if label == "open":   has_open   = True
            if label == "closed": has_closed = True

    if has_closed and not has_open:
        return out, "😴  DROWSY — Eyes Closed", RED
    elif has_open:
        return out, "✅  AWAKE — Eyes Open", GREEN
    return out, "🔍  No Face / Eyes Detected", ORANGE


def overlay_warning(frame: np.ndarray, tick: int) -> np.ndarray:
    h, w    = frame.shape[:2]
    overlay = frame.copy()
    overlay[:, :, 2] = np.clip(overlay[:, :, 2].astype(int) + 80, 0, 255)
    frame   = cv2.addWeighted(overlay, 0.55, frame, 0.45, 0)
    pulse   = int(abs(np.sin(tick * 0.3)) * 10) + 4
    cv2.rectangle(frame, (0, 0), (w - 1, h - 1), (0, 0, 200), pulse)
    text    = "! DROWSINESS DETECTED !"
    (tw, _), _ = cv2.getTextSize(text, FONT, 1.2, 2)
    tx, ty  = (w - tw) // 2, h // 2
    cv2.putText(frame, text, (tx + 2, ty + 2), FONT, 1.2, (0, 0, 0),    3)
    cv2.putText(frame, text, (tx,     ty),     FONT, 1.2, (255,255,255), 2)
    sub     = "Please take a break!"
    (sw, _), _ = cv2.getTextSize(sub, FONT, 0.75, 1)
    cv2.putText(frame, sub, ((w - sw) // 2, ty + 45), FONT, 0.75, (255,255,255), 1)
    return frame


def cv2_to_tk(img_bgr: np.ndarray, max_w: int, max_h: int) -> ImageTk.PhotoImage:
    h, w   = img_bgr.shape[:2]
    scale  = min(max_w / w, max_h / h, 1.0)
    nw, nh = max(int(w * scale), 1), max(int(h * scale), 1)
    rgb    = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    pil    = Image.fromarray(rgb).resize((nw, nh), Image.LANCZOS)
    return ImageTk.PhotoImage(pil)


# ── App ───────────────────────────────────────────────────────────────────────

class App(tk.Tk):
    def __init__(self, weights: str):
        super().__init__()
        self.title("Drowsiness Detector")
        self.configure(bg=BG)
        self.resizable(True, True)
        self.minsize(750, 660)

        self._video_running  = False
        self._webcam_running = False
        self._cap            = None
        self._result_bgr     = None
        self._closed_count   = 0
        self._alert_tick     = 0

        self._build_ui()
        self._center()
        self.protocol("WM_DELETE_WINDOW", self._on_close)

        if weights:
            self._set_weights(weights)
        else:
            self.after(200, self._browse_weights)

    # ── UI ────────────────────────────────────────────────────────────────

    def _build_ui(self):
        hdr = tk.Frame(self, bg=CARD, pady=14)
        hdr.pack(fill="x")
        tk.Label(hdr, text="😴  Drowsiness Detector",
                 font=("Segoe UI", 18, "bold"), bg=CARD, fg=TEXT).pack()
        tk.Label(hdr, text="Image • Video • Webcam  |  Face-aware detection",
                 font=("Segoe UI", 10), bg=CARD, fg=SUBTEXT).pack()

        wbar = tk.Frame(self, bg=BORDER, pady=1)
        wbar.pack(fill="x")
        wf = tk.Frame(wbar, bg=CARD, padx=12, pady=8)
        wf.pack(fill="x")
        tk.Label(wf, text="Model:", font=("Segoe UI", 9),
                 bg=CARD, fg=SUBTEXT).pack(side="left")
        self.weights_lbl = tk.Label(wf, text="No model loaded",
                                    font=("Segoe UI", 9), bg=CARD, fg=ORANGE)
        self.weights_lbl.pack(side="left", padx=6)
        tk.Button(wf, text="Change Model", font=("Segoe UI", 9),
                  bg=ACCENT, fg=TEXT, relief="flat", cursor="hand2",
                  padx=10, command=self._browse_weights).pack(side="right")

        self.canvas_frame = tk.Frame(self, bg=BG, padx=20, pady=16)
        self.canvas_frame.pack(fill="both", expand=True)
        self.canvas_lbl = tk.Label(
            self.canvas_frame,
            text="📂\n\nUpload an image or video\nor start your webcam below",
            font=("Segoe UI", 13), bg=CARD, fg=SUBTEXT, relief="flat", bd=0)
        self.canvas_lbl.pack(fill="both", expand=True)

        self.status_var = tk.StringVar(value="")
        self.status_lbl = tk.Label(self, textvariable=self.status_var,
                                   font=("Segoe UI", 13, "bold"),
                                   bg=BG, fg=TEXT, pady=4)
        self.status_lbl.pack()

        bf = tk.Frame(self, bg=BG, pady=12)
        bf.pack()

        self.img_btn = tk.Button(
            bf, text="📸  Image", font=("Segoe UI", 10, "bold"),
            bg=ACCENT, fg=TEXT, relief="flat", padx=18, pady=9,
            cursor="hand2", command=self._upload_image)
        self.img_btn.pack(side="left", padx=6)

        self.vid_btn = tk.Button(
            bf, text="🎥  Video", font=("Segoe UI", 10, "bold"),
            bg="#0ea5e9", fg=TEXT, relief="flat", padx=18, pady=9,
            cursor="hand2", command=self._upload_video)
        self.vid_btn.pack(side="left", padx=6)

        self.cam_btn = tk.Button(
            bf, text="📷  Webcam", font=("Segoe UI", 10, "bold"),
            bg="#10b981", fg=TEXT, relief="flat", padx=18, pady=9,
            cursor="hand2", command=self._toggle_webcam)
        self.cam_btn.pack(side="left", padx=6)

        self.save_btn = tk.Button(
            bf, text="💾  Save", font=("Segoe UI", 10),
            bg=CARD, fg=TEXT, relief="flat", padx=18, pady=9,
            cursor="hand2", state="disabled", command=self._save_result)
        self.save_btn.pack(side="left", padx=6)

    # ── Helpers ───────────────────────────────────────────────────────────

    def _center(self):
        sw, sh = self.winfo_screenwidth(), self.winfo_screenheight()
        w, h   = 860, 700
        self.geometry(f"{w}x{h}+{(sw-w)//2}+{(sh-h)//2}")

    def _set_status(self, text, color=TEXT):
        self.status_var.set(text)
        self.status_lbl.config(fg=color)

    def _show_frame(self, bgr):
        cw = max(self.canvas_frame.winfo_width()  - 10, 400)
        ch = max(self.canvas_frame.winfo_height() - 10, 300)
        tk_img = cv2_to_tk(bgr, cw, ch)
        self.canvas_lbl.config(image=tk_img, text="")
        self.canvas_lbl.image = tk_img

    def _stop_all(self):
        self._video_running  = False
        self._webcam_running = False
        if self._cap:
            self._cap.release()
            self._cap = None
        self._closed_count = 0
        self._alert_tick   = 0
        self.cam_btn.config(text="📷  Webcam", bg="#10b981")
        self.vid_btn.config(text="🎥  Video",  bg="#0ea5e9")

    def _check_model(self):
        if MODEL is None:
            messagebox.showwarning("No Model", "Please load a model first.")
            self._browse_weights()
            return False
        return True

    # ── Model ─────────────────────────────────────────────────────────────

    def _browse_weights(self):
        path = filedialog.askopenfilename(
            title="Select best.pt",
            filetypes=[("PyTorch weights", "*.pt"), ("All files", "*.*")])
        if path:
            self._set_weights(path)

    def _set_weights(self, path):
        self._set_status("Loading model…", ORANGE)
        self.update()
        if load_model(path):
            self.weights_lbl.config(text=Path(path).name, fg=GREEN)
            self._set_status("✅  Model loaded — ready!", GREEN)
        else:
            self._set_status("❌  Failed to load model", RED)

    # ── Image ─────────────────────────────────────────────────────────────

    def _upload_image(self):
        if not self._check_model(): return
        self._stop_all()
        path = filedialog.askopenfilename(
            title="Select an image",
            filetypes=[("Images", "*.jpg *.jpeg *.png *.bmp *.webp"),
                       ("All files", "*.*")])
        if not path: return
        self._set_status("Analysing…", SUBTEXT)
        self.img_btn.config(state="disabled")

        def task():
            bgr = cv2.imread(path)
            if bgr is None:
                self.after(0, lambda: messagebox.showerror("Error", f"Cannot read:\n{path}"))
                self.after(0, lambda: self.img_btn.config(state="normal"))
                return
            result, status, color = run_inference(bgr)
            self._result_bgr = result
            def ui():
                self._show_frame(result)
                self._set_status(status, color)
                self.img_btn.config(state="normal")
                self.save_btn.config(state="normal")
            self.after(0, ui)

        threading.Thread(target=task, daemon=True).start()

    # ── Video ─────────────────────────────────────────────────────────────

    def _upload_video(self):
        if not self._check_model(): return
        if self._video_running:
            self._stop_all()
            self._set_status("Video stopped.", SUBTEXT)
            return
        self._stop_all()
        path = filedialog.askopenfilename(
            title="Select a video",
            filetypes=[("Videos", "*.mp4 *.avi *.mov *.mkv *.wmv"),
                       ("All files", "*.*")])
        if not path: return
        self._cap           = cv2.VideoCapture(path)
        self._video_running = True
        self.vid_btn.config(text="⏹  Stop", bg=RED)
        self._set_status("▶  Playing video…", YELLOW)
        self._play_frame()

    def _play_frame(self):
        if not self._video_running or self._cap is None:
            return
        ret, frame = self._cap.read()
        if not ret:
            self._stop_all()
            self._set_status("✅  Video finished.", GREEN)
            return
        self._process_stream_frame(frame)
        self.after(33, self._play_frame)

    # ── Webcam ────────────────────────────────────────────────────────────

    def _toggle_webcam(self):
        if self._webcam_running:
            self._stop_all()
            self._set_status("Webcam stopped.", SUBTEXT)
            return
        if not self._check_model(): return
        self._stop_all()
        self._cap = cv2.VideoCapture(0)
        if not self._cap.isOpened():
            messagebox.showerror("Webcam Error", "Could not open webcam.")
            self._cap = None
            return
        self._webcam_running = True
        self.cam_btn.config(text="⏹  Stop", bg=RED)
        self._set_status("📷  Webcam active…", GREEN)
        self._webcam_frame()

    def _webcam_frame(self):
        if not self._webcam_running or self._cap is None:
            return
        ret, frame = self._cap.read()
        if not ret:
            self._stop_all()
            self._set_status("Webcam disconnected.", RED)
            return
        self._process_stream_frame(frame)
        self.after(30, self._webcam_frame)

    # ── Shared stream processing ──────────────────────────────────────────

    def _process_stream_frame(self, frame):
        result, status, color = run_inference(frame)

        if "DROWSY" in status:
            self._closed_count += 1
        else:
            self._closed_count = 0      # instant recovery when eyes open

        if self._closed_count >= EYE_CLOSED_FRAMES:
            self._alert_tick += 1
            result = overlay_warning(result, self._alert_tick)
            status, color = "😴  DROWSY — Eyes Closed!", RED
        else:
            self._alert_tick = 0

        self._result_bgr = result
        self._show_frame(result)
        self._set_status(status, color)
        self.save_btn.config(state="normal")

    # ── Save ──────────────────────────────────────────────────────────────

    def _save_result(self):
        if self._result_bgr is None: return
        path = filedialog.asksaveasfilename(
            defaultextension=".jpg",
            filetypes=[("JPEG", "*.jpg"), ("PNG", "*.png")],
            title="Save result")
        if path:
            cv2.imwrite(path, self._result_bgr)
            messagebox.showinfo("Saved", f"Saved to:\n{path}")

    def _on_close(self):
        self._stop_all()
        self.destroy()


# ── Entry ─────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--weights", default="",
                        help="Path to best.pt (optional)")
    args = parser.parse_args()

    init_face_detector()    # start MediaPipe before launching GUI
    App(args.weights).mainloop()
