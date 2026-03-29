# 😴 Drowsiness Detector — YOLO26

Real-time driver drowsiness detection using YOLO26 and a webcam.  
Detects **open** vs **closed** eyes and triggers an on-screen warning when eyes stay closed too long.

---

## 📁 Project Structure

```
drowsiness_detector/
├── data/
│   ├── images/
│   │   ├── train/   ← training images (auto-filled by prepare_dataset.py)
│   │   ├── val/
│   │   └── test/
│   └── labels/
│       ├── train/   ← YOLO .txt labels (auto-filled)
│       ├── val/
│       └── test/
├── runs/            ← created during training (weights, plots, metrics)
├── dataset.yaml     ← class config
├── prepare_dataset.py
├── train.py
├── detect.py
└── requirements.txt
```

---

## ⚡ Quick Start

### 1. Install dependencies
```bash
pip install -r requirements.txt
```
> CUDA 12+ required for GPU training. Install PyTorch with CUDA support from https://pytorch.org/get-started/locally/

---

### 2. Prepare your dataset

Your downloaded dataset should look like this:
```
raw_dataset/
    open/
        img1.jpg  img2.jpg ...
    closed/
        img1.jpg  img2.jpg ...
```

Then run:
```bash
python prepare_dataset.py --src raw_dataset --split 0.8 0.1 0.1
```
This auto-creates all `data/images/` and `data/labels/` folders with YOLO-format labels.

---

### 3. Train the model
```bash
python train.py
```

Optional flags:
```bash
python train.py --model yolo26s.pt   # larger = more accurate, slower
python train.py --epochs 50          # fewer epochs for quick tests
python train.py --imgsz 320          # smaller image = faster training
```

Training results saved to: `runs/train/drowsiness_v1/`  
Best weights at: `runs/train/drowsiness_v1/weights/best.pt`

---

### 4. Run real-time detection
```bash
python detect.py --weights runs/train/drowsiness_v1/weights/best.pt
```

Optional flags:
```bash
python detect.py --weights best.pt --source 1    # use second webcam
python detect.py --weights best.pt --conf 0.6    # stricter confidence
python detect.py --weights best.pt --source video.mp4  # run on video file
```

Press **Q** or **ESC** to quit.

---

## ⚙️ How the Alert Works

| Parameter | Default | Description |
|-----------|---------|-------------|
| `EYE_CLOSED_FRAMES` | 20 | Consecutive frames with closed eyes before alert fires |
| `CONF_THRESHOLD` | 0.45 | Minimum confidence to count a detection |

To change these, edit the constants at the top of `detect.py`.

---

## 🏷️ Classes

| ID | Name | Meaning |
|----|------|---------|
| 0 | `closed` | Eyes closed → drowsy |
| 1 | `open` | Eyes open → awake |

---

## 💡 Tips

- **Low accuracy?** Train for more epochs or use `yolo26s.pt` instead of nano.
- **Too many false alerts?** Increase `EYE_CLOSED_FRAMES` in `detect.py`.
- **Slow on GPU?** Make sure CUDA is available: `python -c "import torch; print(torch.cuda.is_available())"`.
- **Dataset has different folder names?** Edit `CLASS_MAP` in `prepare_dataset.py`.
