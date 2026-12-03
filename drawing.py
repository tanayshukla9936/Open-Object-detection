"""
drawing.py
----------
Everything related to drawing on top of a video frame with OpenCV:
bounding boxes, class name + confidence labels, and a small on-screen
"HUD" showing FPS and object count.
"""

import cv2

# A palette of colors so different object classes get visually distinct boxes.
# NOTE: OpenCV uses BGR order (Blue, Green, Red), not RGB.
COLOR_PALETTE = [
    (255, 56, 56), (255, 157, 151), (255, 112, 31), (255, 178, 29),
    (207, 210, 49), (72, 249, 10), (146, 204, 23), (61, 219, 134),
    (26, 147, 52), (0, 212, 187), (44, 153, 168), (0, 194, 255),
    (52, 69, 147), (100, 115, 255), (0, 24, 236), (132, 56, 255),
    (82, 0, 133), (203, 56, 255), (255, 149, 200), (255, 55, 199),
]


def get_color(class_id):
    """Always returns the same color for the same class_id (consistent per object type)."""
    return COLOR_PALETTE[class_id % len(COLOR_PALETTE)]


def draw_detections(frame, boxes, class_names):
    """
    Draws a rectangle + label ("name  92.3%") for every detected object.

    boxes: list of dicts, each like:
        {"xyxy": (x1, y1, x2, y2), "conf": 0.87, "class_id": 0}
    class_names: dict mapping class_id -> human-readable name, e.g. {0: "person"}
    """
    for box in boxes:
        x1, y1, x2, y2 = box["xyxy"]
        conf = box["conf"]
        class_id = box["class_id"]
        color = get_color(class_id)
        label = f'{class_names[class_id]} {conf * 100:.1f}%'

        # The bounding box itself
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)

        # A filled rectangle behind the text so the label is readable on any background
        (text_w, text_h), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 2)
        label_y1 = max(y1 - text_h - 10, 0)
        cv2.rectangle(frame, (x1, label_y1), (x1 + text_w + 6, y1), color, -1)

        # The label text
        cv2.putText(
            frame, label, (x1 + 3, y1 - 5 if y1 - 5 > 0 else 15),
            cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2, cv2.LINE_AA
        )

    return frame


def draw_hud(frame, fps, num_objects):
    """Draws a small black box in the top-left corner with FPS and object count."""
    cv2.rectangle(frame, (0, 0), (220, 70), (0, 0, 0), -1)
    cv2.putText(frame, f"FPS: {fps:.1f}", (10, 25),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2, cv2.LINE_AA)
    cv2.putText(frame, f"Objects: {num_objects}", (10, 55),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2, cv2.LINE_AA)
    return frame
