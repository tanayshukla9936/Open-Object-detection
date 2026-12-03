"""
config.py
----------
Central configuration for the Real-Time Object Detection project.
Change values HERE instead of digging through the rest of the code.
"""

# ---------------------------------------------------------------------------
# MODEL SETTINGS
# ---------------------------------------------------------------------------
# Which YOLO model to use.
#   "yolov8n.pt" = Nano   -> smallest & fastest, best for normal laptops (default)
#   "yolov8s.pt" = Small  -> a bit more accurate, still fast
#   "yolov8m.pt" = Medium -> more accurate, needs a decent CPU/GPU
#   "yolov8l.pt" / "yolov8x.pt" = Large / Extra-Large -> most accurate, slowest
# The file is downloaded automatically the first time you run the project.
MODEL_PATH = "yolov8n.pt"

# Minimum confidence score (0.0 - 1.0) for a detection to be shown.
#   Lower value  -> more boxes shown, but more false positives
#   Higher value -> fewer, more confident boxes
CONFIDENCE_THRESHOLD = 0.5

# Device to run inference on: "cpu", "cuda" (NVIDIA GPU), or "mps" (Apple Silicon)
DEVICE = "cpu"

# ---------------------------------------------------------------------------
# WEBCAM / DISPLAY SETTINGS
# ---------------------------------------------------------------------------
# Webcam device index. 0 is almost always the built-in laptop camera.
# If you have multiple cameras, try 1, 2, etc.
WEBCAM_INDEX = 0

# Title of the OpenCV display window
WINDOW_NAME = "Real-Time Object Detection - YOLO"

# Folder where processed images/videos get saved when you choose "save output"
OUTPUT_DIR = "outputs"
