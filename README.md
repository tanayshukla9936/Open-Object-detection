# Real-Time Object Detection System using YOLO

A beginner-friendly computer vision project that uses your laptop's webcam
(or an image/video file) to detect multiple objects at once, drawing a
bounding box, object name, and confidence percentage around each one — in
real time.

---

## 1. Project Overview

This project uses **YOLO (You Only Look Once)**, a fast object-detection
neural network, together with **OpenCV** for handling video/webcam frames.
You point it at a webcam feed, an image, or a video file, and it tells you
*what* objects are in view, *where* they are, and *how confident* it is
about each guess — all live, at multiple frames per second.

---

## 2. How YOLO Works (High Level)

Most older object detection systems worked in two slow steps: first guess
*regions* that might contain an object, then classify each region
separately. YOLO's big idea is to do both in **one single pass** of a
neural network over the whole image ("You Only Look Once").

Conceptually:
1. The image is divided into a grid.
2. For each grid cell, the network predicts: "is there an object here,
   what shape/size is its box, and what class is it most likely to be?"
3. All of this happens in one forward pass through the network, which is
   why YOLO is fast enough to run in real time on ordinary laptops.
4. A final cleanup step (see **NMS** below) removes duplicate/overlapping
   boxes so each real object ends up with just one box.

We use **Ultralytics YOLOv8**, a modern, well-maintained Python
implementation of this idea that comes with models already pretrained on
the COCO dataset (80 everyday object classes: person, car, dog, phone,
chair, etc.).

---

## 3. Core Concepts Explained

**Object Detection** — Unlike simple image classification (which just
answers "what is the main thing in this picture?"), object detection
answers "what objects are in this picture, and where exactly is each
one?" It can find and label *multiple* objects in a single image.

**Bounding Box** — A rectangle, defined by its top-left and bottom-right
corner coordinates `(x1, y1, x2, y2)`, that tightly wraps around a
detected object. It's how the model communicates *where* something is.

**Confidence Score** — A number between 0 and 1 (shown as a percentage)
representing how sure the model is that a given box actually contains the
object it claims to. A score of `0.92` means "92% confident." We filter
out low-confidence boxes using `CONFIDENCE_THRESHOLD` in `config.py` so
the screen isn't cluttered with shaky guesses.

**Non-Maximum Suppression (NMS)** — Raw YOLO output often proposes
*several overlapping boxes* for the very same object (e.g. three
slightly-different rectangles all around one dog). NMS is a cleanup
algorithm that: (1) looks at all boxes predicted for a class, (2) keeps
the one with the highest confidence, and (3) discards other boxes that
overlap it too much (measured by "Intersection over Union"). The
Ultralytics library runs NMS internally, so by the time our code receives
`results`, duplicates are already gone.

**FPS (Frames Per Second)** — How many video frames the program manages
to fully process (capture → detect → draw → display) each second. We
calculate it by timing how long each loop iteration takes and computing
`1 / time_per_frame`, then smoothing that number so it doesn't jitter on
screen (see `src/fps_counter.py`).

---

## 4. From Webcam to Screen: The Full Pipeline

1. **OpenCV opens the webcam** — `cv2.VideoCapture(0)` connects to your
   default camera and lets us pull frames from it one at a time with
   `cap.read()`. Each frame is just a NumPy array of pixel values (height
   × width × 3 color channels).
2. **The frame reaches YOLO** — We pass that NumPy array directly into
   `model.predict(frame)`. Internally, Ultralytics resizes/normalizes the
   image into the format the neural network expects.
3. **YOLO returns detections** — The model outputs, for every object it
   found: a bounding box, a class ID, and a confidence score. Duplicate
   boxes have already been removed by NMS at this point.
4. **We draw the boxes** — `src/drawing.py` loops through each detection
   and uses `cv2.rectangle()` and `cv2.putText()` to draw the box outline
   and a `"name  92.3%"` label directly onto the frame.
5. **FPS is calculated & drawn** — `src/fps_counter.py` measures the time
   between frames and we display the result in the corner.
6. **The frame is shown** — `cv2.imshow()` displays the finished frame in
   a window; this repeats in a loop, which is what creates the illusion
   of smooth real-time video.
7. **Exit safely** — `cv2.waitKey(1)` checks for a keypress every
   millisecond; pressing **Q** breaks the loop, after which we properly
   release the camera and close windows (in a `finally` block, so this
   still happens even if an error occurs mid-loop).

---

## 5. Features

- Real-time webcam object detection with bounding boxes
- Class name + confidence percentage shown per object
- Live FPS counter and detected-object count (on-screen HUD)
- Adjustable confidence threshold (one line in `config.py`)
- Lightweight default model (`yolov8n.pt`) tuned for normal laptops
- Also works on static images and pre-recorded video files
- Optional saving of processed output (image/video)
- Clean, commented, modular code — easy to read and extend

---

## 6. Technologies Used

| Technology         | Purpose                                   |
|---------------------|--------------------------------------------|
| Python 3            | Core language                              |
| Ultralytics YOLOv8   | Pretrained object detection model          |
| OpenCV (opencv-python) | Webcam access, frame handling, drawing, display |
| NumPy                | Underlying array format for image frames   |
| PyTorch              | Deep learning backend that runs the model  |

---

## 7. Project Folder Structure

```
yolo-object-detection/
├── main.py                 # Entry point — run this file
├── config.py                # All adjustable settings (model, threshold, etc.)
├── requirements.txt          # Python dependencies
├── README.md                 # This file
├── .gitignore
├── .vscode/
│   └── launch.json           # One-click "Run" config for VS Code
├── src/
│   ├── __init__.py
│   ├── detector.py           # YOLO model wrapper (loads model, runs inference)
│   ├── drawing.py             # Draws bounding boxes, labels, FPS/count HUD
│   └── fps_counter.py         # Calculates smoothed real-time FPS
└── outputs/                  # Saved images/videos land here (auto-created)
```

---

## 8. Installation Steps

### Step 1 — Install Python
Make sure you have **Python 3.9+** installed. Check with:
```bash
python --version
```

### Step 2 — Create a virtual environment
A virtual environment keeps this project's packages separate from the
rest of your system.

**Windows:**
```bash
python -m venv venv
venv\Scripts\activate
```

**macOS / Linux:**
```bash
python3 -m venv venv
source venv/bin/activate
```
You'll know it worked when you see `(venv)` at the start of your terminal
prompt.

### Step 3 — Install dependencies
```bash
pip install -r requirements.txt
```
This installs Ultralytics, OpenCV, NumPy, and PyTorch. It may take a few
minutes the first time (PyTorch is a large package).

### Step 4 — Open in VS Code
```bash
code .
```
When VS Code opens, select the `venv` interpreter: press
`Ctrl+Shift+P` (or `Cmd+Shift+P` on Mac) → **"Python: Select Interpreter"**
→ choose the one inside your `venv` folder. Then you can either:
- Press **F5** (uses the included `.vscode/launch.json`), or
- Open a terminal in VS Code and run `python main.py` directly.

---

## 9. How to Run the Project

From the project root, with your virtual environment activated:
```bash
python main.py
```
You'll see a menu:
```
1) Webcam detection
2) Image detection
3) Video file detection
Choose an option (1/2/3):
```
- **Option 1**: opens your webcam and starts detecting live. Press **Q**
  in the video window to quit.
- **Option 2**: asks for a path to an image file (e.g.
  `C:\Users\you\Pictures\photo.jpg` or `sample.jpg` if it's in the
  project folder), runs detection once, and shows the result.
- **Option 3**: asks for a path to a video file and processes it
  frame-by-frame, same as the webcam mode.

You'll also be asked **"Save the output? (y/n)"** — answer `y` if you
want the processed image/video written to the `outputs/` folder.

The very first time you run any mode, Ultralytics will automatically
download the `yolov8n.pt` model weights (a few MB) — this needs an
internet connection once, and the file is then cached locally.

---

## 10. Example Usage

```
==================================================
 Real-Time Object Detection System - YOLO
==================================================
1) Webcam detection
2) Image detection
3) Video file detection
Choose an option (1/2/3): 1
Save the output? (y/n): n
Loading YOLO model 'yolov8n.pt' ... (first run may take a moment to download it)
Model loaded successfully.
Webcam started. Press 'Q' in the video window to quit.
```
A window opens showing your live webcam feed with colored boxes around
detected objects, each labeled like `person 94.2%`, plus an FPS and
object-count readout in the top-left corner.

---

## 11. Adjusting Performance / Behavior

All in `config.py`:
- `MODEL_PATH` — switch to `"yolov8s.pt"` or larger for more accuracy
  (slower); keep `"yolov8n.pt"` for best speed on a normal laptop.
- `CONFIDENCE_THRESHOLD` — raise it (e.g. `0.6`) to reduce false
  positives; lower it (e.g. `0.3`) to catch more (sometimes shaky)
  detections.
- `DEVICE` — set to `"cuda"` if you have an NVIDIA GPU with CUDA/PyTorch
  set up, for a big speed boost.
- `WEBCAM_INDEX` — change if your default camera isn't at index `0`.

---

## 12. Common Errors and Fixes

| Problem | Likely Cause | Fix |
|---|---|---|
| `Could not open webcam` | Camera in use by another app, or wrong index | Close other apps using the camera; try `WEBCAM_INDEX = 1` in `config.py` |
| Very low FPS / laggy video | Running a large model on CPU | Use `yolov8n.pt` (default) and lower resolution; consider `DEVICE = "cuda"` if you have a GPU |
| `ModuleNotFoundError: No module named 'ultralytics'` (or cv2/torch) | Dependencies not installed, or venv not activated | Re-activate the venv and run `pip install -r requirements.txt` |
| Model download fails/hangs on first run | No internet connection | Connect to the internet once; the model is cached after that |
| Video window opens but freezes | Webcam driver issue or antivirus blocking camera access | Restart the laptop/camera app, check camera privacy permissions |
| `Could not read image` | Wrong file path or unsupported format | Double-check the path; use common formats like `.jpg` / `.png` |
| Colors look swapped (blue looks orange, etc.) | Rare — usually only if you manually convert color spaces elsewhere | Don't add extra `cv2.cvtColor` calls; OpenCV's BGR is handled correctly already |

---

## 13. Future Improvements

- Add object **tracking** (assign consistent IDs to objects across frames)
- Add a simple **GUI** (e.g. Tkinter or Streamlit) instead of the terminal menu
- Support **multiple simultaneous camera streams**
- Add **alerting** (e.g. notify when a specific object like "person" appears)
- Fine-tune YOLO on a **custom dataset** for specialized objects
- Export detection results to a **CSV/JSON log** for later analysis
- Add a **GPU auto-detect** so `DEVICE` picks `"cuda"` automatically when available

---

## License / Credits
Built on top of the open-source [Ultralytics YOLOv8](https://github.com/ultralytics/ultralytics)
and [OpenCV](https://opencv.org/) libraries. Pretrained weights are trained
on the [COCO dataset](https://cocodataset.org/) (80 common object classes).

---

## Author

**Tanay Shukla**

## Language

Python
