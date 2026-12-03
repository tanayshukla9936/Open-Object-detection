"""
detector.py
-----------
A thin wrapper around the Ultralytics YOLO model. Keeping this logic in
its own class means the webcam, image, and video code in main.py can all
reuse the exact same detection function.
"""

from ultralytics import YOLO


class ObjectDetector:
    def __init__(self, model_path="yolov8n.pt", confidence=0.5, device="cpu"):
        """
        Loads the YOLO model ONE time when the program starts.
        Loading takes a few seconds, so we never want to do it per-frame.
        On the very first run, Ultralytics will also download the model
        weights automatically (needs an internet connection once).
        """
        print(f"Loading YOLO model '{model_path}' ... (first run may take a moment to download it)")
        self.model = YOLO(model_path)
        self.confidence = confidence
        self.device = device
        # self.model.names is a dict like {0: "person", 1: "bicycle", 2: "car", ...}
        self.class_names = self.model.names
        print("Model loaded successfully.")

    def detect(self, frame):
        """
        Runs YOLO on a single frame (a NumPy array / OpenCV image) and
        returns a clean list of detections:
            [{"xyxy": (x1, y1, x2, y2), "conf": 0.91, "class_id": 0}, ...]

        Behind the scenes, Ultralytics already applies Non-Maximum
        Suppression (NMS) for us, so overlapping duplicate boxes for the
        same object are automatically removed before we get the results.
        """
        results = self.model.predict(
            source=frame,
            conf=self.confidence,
            device=self.device,
            verbose=False,  # stops Ultralytics from printing a log line per frame
        )

        detections = []
        result = results[0]  # we passed in exactly one frame, so one result

        for box in result.boxes:
            x1, y1, x2, y2 = box.xyxy[0].tolist()   # top-left / bottom-right corners
            conf = float(box.conf[0])               # confidence score, 0.0 - 1.0
            class_id = int(box.cls[0])              # which class this box belongs to

            detections.append({
                "xyxy": (int(x1), int(y1), int(x2), int(y2)),
                "conf": conf,
                "class_id": class_id,
            })

        return detections
