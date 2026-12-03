"""
main.py
-------
Entry point for the Real-Time Object Detection project.

Run this file and choose between:
  1) Webcam detection   (live, real-time)
  2) Image detection    (single picture)
  3) Video file detection (an .mp4/.avi you already have)

Usage (from the project root, with your virtual environment activated):
    python main.py
"""

import os
import sys

import cv2

import config
from src.detector import ObjectDetector
from src.drawing import draw_detections, draw_hud
from src.fps_counter import FPSCounter


def ensure_output_dir():
    os.makedirs(config.OUTPUT_DIR, exist_ok=True)


def run_webcam(detector: ObjectDetector, save: bool = False):
    """Real-time detection using the laptop's webcam."""
    cap = cv2.VideoCapture(config.WEBCAM_INDEX)

    if not cap.isOpened():
        print("ERROR: Could not open the webcam.")
        print("- Is another app (Zoom, Teams, etc.) already using it?")
        print(f"- Try changing WEBCAM_INDEX in config.py (currently {config.WEBCAM_INDEX})")
        return

    writer = None
    if save:
        ensure_output_dir()
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        out_path = os.path.join(config.OUTPUT_DIR, "webcam_output.avi")
        fourcc = cv2.VideoWriter_fourcc(*"XVID")
        writer = cv2.VideoWriter(out_path, fourcc, 20.0, (width, height))
        print(f"Recording will be saved to: {out_path}")

    fps_counter = FPSCounter()
    print("Webcam started. Press 'Q' in the video window to quit.")

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                print("ERROR: Failed to grab a frame from the webcam.")
                break

            # ---- The core detection pipeline, one frame at a time ----
            detections = detector.detect(frame)                     # 1. run YOLO
            frame = draw_detections(frame, detections, detector.class_names)  # 2. draw boxes
            fps = fps_counter.update()                               # 3. measure speed
            frame = draw_hud(frame, fps, len(detections))            # 4. draw FPS/count

            if writer is not None:
                writer.write(frame)

            cv2.imshow(config.WINDOW_NAME, frame)

            # waitKey(1) waits 1ms for a keypress so the video keeps playing smoothly.
            # 0xFF masks the result so it compares correctly across OSes.
            if cv2.waitKey(1) & 0xFF in (ord("q"), ord("Q")):
                print("Quitting webcam detection.")
                break
    finally:
        # This always runs, even if something crashes above --
        # it guarantees the camera and windows are released properly.
        cap.release()
        if writer is not None:
            writer.release()
        cv2.destroyAllWindows()


def run_video_file(detector: ObjectDetector, video_path: str, save: bool = False):
    """Detection on a pre-recorded video file (.mp4, .avi, .mov, ...)."""
    if not os.path.isfile(video_path):
        print(f"ERROR: Video file not found: {video_path}")
        return

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print(f"ERROR: Could not open video file (unsupported codec?): {video_path}")
        return

    writer = None
    if save:
        ensure_output_dir()
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps_in = cap.get(cv2.CAP_PROP_FPS) or 20.0
        out_path = os.path.join(config.OUTPUT_DIR, "video_output.avi")
        fourcc = cv2.VideoWriter_fourcc(*"XVID")
        writer = cv2.VideoWriter(out_path, fourcc, fps_in, (width, height))
        print(f"Processed video will be saved to: {out_path}")

    fps_counter = FPSCounter()
    print("Processing video. Press 'Q' in the video window to stop early.")

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                print("Finished processing video (end of file reached).")
                break

            detections = detector.detect(frame)
            frame = draw_detections(frame, detections, detector.class_names)
            fps = fps_counter.update()
            frame = draw_hud(frame, fps, len(detections))

            if writer is not None:
                writer.write(frame)

            cv2.imshow(config.WINDOW_NAME, frame)

            if cv2.waitKey(1) & 0xFF in (ord("q"), ord("Q")):
                print("Stopped early by user.")
                break
    finally:
        cap.release()
        if writer is not None:
            writer.release()
        cv2.destroyAllWindows()


def run_image(detector: ObjectDetector, image_path: str, save: bool = False):
    """Detection on a single static image (.jpg, .png, ...)."""
    if not os.path.isfile(image_path):
        print(f"ERROR: Image file not found: {image_path}")
        return

    frame = cv2.imread(image_path)
    if frame is None:
        print(f"ERROR: Could not read image (unsupported or corrupt file?): {image_path}")
        return

    detections = detector.detect(frame)
    frame = draw_detections(frame, detections, detector.class_names)

    print(f"Detected {len(detections)} object(s):")
    for det in detections:
        name = detector.class_names[det["class_id"]]
        print(f"  - {name}: {det['conf'] * 100:.1f}%")

    if save:
        ensure_output_dir()
        out_path = os.path.join(config.OUTPUT_DIR, "image_output.jpg")
        cv2.imwrite(out_path, frame)
        print(f"Saved result to: {out_path}")

    cv2.imshow(config.WINDOW_NAME, frame)
    print("Press any key on the image window to close it.")
    cv2.waitKey(0)
    cv2.destroyAllWindows()


def main():
    print("=" * 50)
    print(" Real-Time Object Detection System - YOLO")
    print("=" * 50)
    print("1) Webcam detection")
    print("2) Image detection")
    print("3) Video file detection")
    choice = input("Choose an option (1/2/3): ").strip()

    save_choice = input("Save the output? (y/n): ").strip().lower() == "y"

    # The model is loaded once here and reused by whichever mode is chosen.
    detector = ObjectDetector(
        model_path=config.MODEL_PATH,
        confidence=config.CONFIDENCE_THRESHOLD,
        device=config.DEVICE,
    )

    if choice == "1":
        run_webcam(detector, save=save_choice)
    elif choice == "2":
        path = input("Enter path to the image file: ").strip()
        run_image(detector, path, save=save_choice)
    elif choice == "3":
        path = input("Enter path to the video file: ").strip()
        run_video_file(detector, path, save=save_choice)
    else:
        print("Invalid choice. Please run again and enter 1, 2, or 3.")
        sys.exit(1)


if __name__ == "__main__":
    main()
