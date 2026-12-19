"""
wrist_tracker.py - control soundscape_controller_02 with your RIGHT WRIST.

Right wrist X (left -> right)  ->  norm_x  (flutter speed / beep rate)
Right wrist Y (bottom -> top)  ->  norm_y  (low-pass cutoff / timbre)

Setup:
    pip install mediapipe opencv-python

Put this file in the same folder as soundscape_controller_02.py, then run:
    python wrist_tracker.py
    python wrist_tracker.py --audio path/to/track.wav --mode 2

Keys in the preview window:  M = switch mode   S = skeleton on/off   Q / Esc = quit

The pose model (~6 MB) is downloaded automatically on first run.
"""

import argparse
import os
import time
import urllib.request

import cv2
import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision

import soundscape_controller_02 as sc

# ------------------------------------------------------------------------------
# Settings you will probably want to tweak
# ------------------------------------------------------------------------------
MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/pose_landmarker/"
    "pose_landmarker_lite/float16/latest/pose_landmarker_lite.task"
)
MODEL_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "pose_landmarker_lite.task")

RIGHT_WRIST = 16          # MediaPipe pose landmark index for the right wrist
MIN_VISIBILITY = 0.5      # below this, tracking is considered lost (last value is held)

# Part of the camera frame that maps to the full 0..1 range.
# Narrower = you reach the extremes of the sound without stretching.
X_RANGE = (0.15, 0.85)
Y_RANGE = (0.15, 0.85)

POSE_CONNECTIONS = vision.PoseLandmarksConnections.POSE_LANDMARKS  # bone list for the skeleton


def ensure_model() -> None:
    if os.path.isfile(MODEL_PATH):
        return
    print(f"Downloading pose model to {MODEL_PATH} ...")
    urllib.request.urlretrieve(MODEL_URL, MODEL_PATH)
    print("Done.")


def remap(value: float, lo: float, hi: float) -> float:
    """Stretch [lo, hi] to [0, 1] and clamp."""
    return max(0.0, min(1.0, (value - lo) / (hi - lo)))


class WristTracker:
    """Reads the webcam and returns the right wrist as normalized (x, y)."""

    def __init__(self, camera_index: int = 0):
        ensure_model()
        options = vision.PoseLandmarkerOptions(
            base_options=mp_python.BaseOptions(model_asset_path=MODEL_PATH),
            running_mode=vision.RunningMode.VIDEO,
            num_poses=1,
        )
        self.landmarker = vision.PoseLandmarker.create_from_options(options)

        self.cap = cv2.VideoCapture(camera_index)
        if not self.cap.isOpened():
            raise RuntimeError(f"Could not open camera {camera_index}")

        self._t0 = time.monotonic()
        self._last_ts = -1

    def read(self):
        """
        Returns (frame, wrist, landmarks) where:
          frame     = mirrored BGR image for display (None if the camera failed)
          wrist     = (norm_x, norm_y, draw_x, draw_y) or None if the wrist isn't visible
                      norm_* are remapped to 0..1 and ready for update_filter()
                      draw_* are 0..1 positions in the mirrored preview image
          landmarks = all 33 pose landmarks (for the debug skeleton) or None
        """
        ok, frame = self.cap.read()
        if not ok:
            return None, None, None

        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)

        # Timestamps passed to MediaPipe in VIDEO mode must strictly increase.
        ts = int((time.monotonic() - self._t0) * 1000)
        if ts <= self._last_ts:
            ts = self._last_ts + 1
        self._last_ts = ts

        result = self.landmarker.detect_for_video(mp_image, ts)
        display = cv2.flip(frame, 1)  # mirror so moving right looks like moving right

        if not result.pose_landmarks:
            return display, None, None

        landmarks = result.pose_landmarks[0]
        lm = landmarks[RIGHT_WRIST]
        if lm.visibility is not None and lm.visibility < MIN_VISIBILITY:
            return display, None, landmarks

        # MediaPipe: x=0 is the left of the UNmirrored image, y=0 is the top.
        mirrored_x = 1.0 - lm.x
        norm_x = remap(mirrored_x, *X_RANGE)
        norm_y = remap(1.0 - lm.y, *Y_RANGE)   # flip so up = high
        return display, (norm_x, norm_y, mirrored_x, lm.y), landmarks

    def close(self) -> None:
        self.cap.release()
        self.landmarker.close()


def draw_skeleton(frame, landmarks) -> None:
    """Debug view: draw all detected bones and joints on the mirrored preview."""
    if landmarks is None:
        return
    h, w = frame.shape[:2]

    def point(i):
        lm = landmarks[i]
        return int((1.0 - lm.x) * w), int(lm.y * h)   # mirrored like the preview

    def seen(i):
        v = landmarks[i].visibility
        return v is None or v >= MIN_VISIBILITY

    for c in POSE_CONNECTIONS:
        if seen(c.start) and seen(c.end):
            cv2.line(frame, point(c.start), point(c.end), (255, 200, 0), 2)

    for i in range(len(landmarks)):
        if not seen(i):
            continue
        if i == RIGHT_WRIST:
            cv2.circle(frame, point(i), 9, (0, 0, 255), -1)       # right wrist = red
            cv2.putText(frame, "R wrist", (point(i)[0] + 12, point(i)[1] - 8),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 1)
        else:
            cv2.circle(frame, point(i), 4, (0, 255, 255), -1)


def draw_overlay(frame, wrist, mode: int) -> None:
    h, w = frame.shape[:2]

    # Active range box
    x0, x1 = int(X_RANGE[0] * w), int(X_RANGE[1] * w)
    y0, y1 = int((1 - Y_RANGE[1]) * h), int((1 - Y_RANGE[0]) * h)
    cv2.rectangle(frame, (x0, y0), (x1, y1), (120, 120, 120), 1)

    if wrist is None:
        cv2.putText(frame, "Right wrist not visible (holding last value)", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
    else:
        nx, ny, dx, dy = wrist
        cv2.circle(frame, (int(dx * w), int(dy * h)), 12, (0, 255, 0), -1)
        cv2.putText(frame, f"X={nx:.2f}  Y={ny:.2f}", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

    cv2.putText(frame, f"Mode {mode}   [M] mode   [S] skeleton   [Q] quit", (10, h - 15),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1)


def main() -> None:
    parser = argparse.ArgumentParser(description="Right-wrist control for the soundscape engine")
    parser.add_argument("--audio", type=str, default=None, help="Path to audio file")
    parser.add_argument("--mode", type=int, default=1, choices=[1, 2], help="Initial mode")
    parser.add_argument("--camera", type=int, default=0, help="Camera index")
    args = parser.parse_args()

    engine = sc.start_audio(args.audio)
    engine.set_mode(args.mode)
    tracker = WristTracker(args.camera)
    show_skeleton = True

    try:
        while True:
            frame, wrist, landmarks = tracker.read()
            if frame is None:
                print("Camera frame failed, stopping.")
                break

            if wrist is not None:
                norm_x, norm_y, _, _ = wrist
                sc.update_filter(norm_y, norm_x)
            # If the wrist is lost we simply don't update, so the sound holds.

            mode = engine.get_visual_data()["active_mode"]
            if show_skeleton:
                draw_skeleton(frame, landmarks)
            draw_overlay(frame, wrist, mode)
            cv2.imshow("Wrist Tracker", frame)

            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):
                break
            if key == ord("m"):
                sc.toggle_mode()
            if key == ord("s"):
                show_skeleton = not show_skeleton
    finally:
        tracker.close()
        sc.stop_audio()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
