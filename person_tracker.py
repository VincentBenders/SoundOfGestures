import argparse
from collections import deque
import math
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
MODEL_PATH = os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "pose_landmarker_lite.task"
)

MIN_VISIBILITY = 0.5  # a landmark below this is ignored when building the box
MIN_LANDMARKS = 5  # need at least this many visible landmarks to call it a person
BOX_PADDING = 0.03  # extra margin around the landmarks (fraction of the frame)
BOX_SMOOTHING = 0.5  # 0 = no smoothing, closer to 1 = smoother but laggier

# Part of the camera frame that maps to the full 0..1 range.
X_RANGE = (0.15, 0.85)  # box center X
Y_RANGE = (0.15, 0.85)  # box center Y (used in "center" mode)
SIZE_RANGE = (
    0.35,
    0.95,
)  # box height as a fraction of the frame (used in "size" mode)

Y_SOURCES = ("size", "center")  # B key cycles through these

# Dance style detection settings
STYLE_WINDOW_SIZE = 35  # number of frames (~1.2 seconds at 30 FPS)
STYLE_HOLD_FRAMES = 15  # minimum frames before switching style label (reduces flicker)


def ensure_model() -> None:
  if os.path.isfile(MODEL_PATH):
    return
  print(f"Downloading pose model to {MODEL_PATH} ...")
  urllib.request.urlretrieve(MODEL_URL, MODEL_PATH)
  print("Done.")


def remap(value: float, lo: float, hi: float) -> float:
  """Stretch [lo, hi] to [0, 1] and clamp."""
  return max(0.0, min(1.0, (value - lo) / (hi - lo)))


class DanceStyleAnalyzer:
  """Classifies general dance movement qualities from a rolling window of 33 pose landmarks."""

  def __init__(
      self,
      window_size: int = STYLE_WINDOW_SIZE,
      hold_frames: int = STYLE_HOLD_FRAMES,
  ):
    self.history = deque(maxlen=window_size)
    self.hold_frames = hold_frames
    self.current_style = "Idle / Still"
    self._candidate_style = "Idle / Still"
    self._candidate_count = 0
    self.metrics = {
        "speed": 0.0,
        "sharpness": 0.0,
        "arm_span": 0.0,
        "bounce": 0.0,
    }

  def update(self, landmarks) -> str:
    if landmarks is None:
      self.history.clear()
      self.current_style = "Idle / Still"
      self._candidate_style = "Idle / Still"
      self._candidate_count = 0
      return self.current_style

    pts = [(lm.x, lm.y) for lm in landmarks]
    self.history.append(pts)

    if len(self.history) < 10:
      return self.current_style

    # 1. Overall Movement Speed (wrists, hips, ankles)
    key_indices = [15, 16, 23, 24, 27, 28]
    speeds = []
    for t in range(1, len(self.history)):
      frame_dist = sum(
          math.hypot(
              self.history[t][i][0] - self.history[t - 1][i][0],
              self.history[t][i][1] - self.history[t - 1][i][1],
          )
          for i in key_indices
      ) / len(key_indices)
      speeds.append(frame_dist)

    avg_speed = sum(speeds) / len(speeds)

    # 2. Sharpness / Jerk (peak speed relative to average speed)
    peak_speed = max(speeds)
    sharpness = peak_speed / (avg_speed + 1e-6)

    # 3. Limb Extension (wrist distance from torso center, normalized by torso height)
    latest = self.history[-1]
    torso_x = (
        latest[11][0] + latest[12][0] + latest[23][0] + latest[24][0]
    ) / 4.0
    torso_y = (
        latest[11][1] + latest[12][1] + latest[23][1] + latest[24][1]
    ) / 4.0
    torso_height = (
        math.hypot(
            latest[11][0] - latest[23][0], latest[11][1] - latest[23][1]
        )
        + 1e-6
    )

    arm_span = (
        (
            math.hypot(latest[15][0] - torso_x, latest[15][1] - torso_y)
            + math.hypot(latest[16][0] - torso_x, latest[16][1] - torso_y)
        )
        / 2.0
        / torso_height
    )

    # 4. Vertical Bounce (vertical range of hip midpoint across window)
    hip_ys = [(frame[23][1] + frame[24][1]) / 2.0 for frame in self.history]
    hip_bounce = max(hip_ys) - min(hip_ys)

    self.metrics = {
        "speed": avg_speed,
        "sharpness": sharpness,
        "arm_span": arm_span,
        "bounce": hip_bounce,
    }

    # Determine raw style for current window
    if avg_speed < 0.006:
      detected = "Idle / Still"
    elif sharpness > 2.4 and avg_speed > 0.015:
      detected = "Sharp / Percussive"
    elif hip_bounce > 0.06 and arm_span < 1.1:
      detected = "Groove / Bounce"
    elif arm_span >= 1.1 and sharpness <= 2.4:
      detected = "Flowing / Expansive"
    else:
      detected = "Rhythmic / Free"

    # Debounce style transitions so labels and audio modes stay steady
    if detected == self._candidate_style:
      self._candidate_count += 1
      if self._candidate_count >= self.hold_frames:
        self.current_style = detected
    else:
      self._candidate_style = detected
      self._candidate_count = 1

    return self.current_style


class PersonTracker:
  """Reads the webcam, finds one person and returns a bounding box around them."""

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

    self.y_source = "size"
    self._t0 = time.monotonic()
    self._last_ts = -1
    self._rect = None  # smoothed (x0, y0, x1, y1) in mirrored 0..1 coordinates

  def toggle_y_source(self) -> str:
    i = Y_SOURCES.index(self.y_source)
    self.y_source = Y_SOURCES[(i + 1) % len(Y_SOURCES)]
    return self.y_source

  def _compute_rect(self, landmarks):
    """Bounding box around all visible landmarks, in mirrored 0..1 coordinates."""
    pts = [
        lm
        for lm in landmarks
        if lm.visibility is None or lm.visibility >= MIN_VISIBILITY
    ]
    if len(pts) < MIN_LANDMARKS:
      return None

    xs = [1.0 - lm.x for lm in pts]  # mirrored
    ys = [lm.y for lm in pts]
    x0 = max(0.0, min(xs) - BOX_PADDING)
    x1 = min(1.0, max(xs) + BOX_PADDING)
    y0 = max(0.0, min(ys) - BOX_PADDING)
    y1 = min(1.0, max(ys) + BOX_PADDING)
    return (x0, y0, x1, y1)

  def read(self):
    """
    Returns (frame, box, landmarks) where:
      frame     = mirrored BGR image for display (None if the camera failed)
      box       = dict or None if no person is found:
                    rect   = (x0, y0, x1, y1) 0..1 in the mirrored preview
                    norm_x = 0..1 from the box center X
                    norm_y = 0..1 from box height or box center Y
      landmarks = all 33 pose landmarks (for the debug skeleton & style analyzer) or None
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
      self._rect = None
      return display, None, None

    landmarks = result.pose_landmarks[0]
    rect = self._compute_rect(landmarks)
    if rect is None:
      self._rect = None
      return display, None, landmarks

    # Smooth the box so the sound doesn't jitter with every landmark wobble.
    if self._rect is None:
      self._rect = rect
    else:
      a = BOX_SMOOTHING
      self._rect = tuple(
          a * old + (1 - a) * new for old, new in zip(self._rect, rect)
      )

    x0, y0, x1, y1 = self._rect
    cx = (x0 + x1) / 2
    cy = (y0 + y1) / 2

    norm_x = remap(cx, *X_RANGE)
    if self.y_source == "size":
      norm_y = remap(y1 - y0, *SIZE_RANGE)  # bigger box = closer = higher
    else:
      norm_y = remap(1.0 - cy, *Y_RANGE)  # flip so up = high

    box = {"rect": self._rect, "norm_x": norm_x, "norm_y": norm_y}
    return display, box, landmarks

  def close(self) -> None:
    self.cap.release()
    self.landmarker.close()


def draw_skeleton(frame, landmarks) -> None:
  if landmarks is None:
    return
  h, w = frame.shape[:2]
  for lm in landmarks:
    if lm.visibility is not None and lm.visibility < MIN_VISIBILITY:
      continue
    cv2.circle(
        frame, (int((1.0 - lm.x) * w), int(lm.y * h)), 3, (0, 255, 255), -1
    )


def draw_overlay(
    frame,
    box,
    mode: int,
    y_source: str,
    dance_style: str,
    auto_dance_mode: bool,
) -> None:
  h, w = frame.shape[:2]

  if box is None:
    cv2.putText(
        frame,
        "No person detected (holding last value)",
        (10, 30),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        (0, 0, 255),
        2,
    )
  else:
    x0, y0, x1, y1 = box["rect"]
    p0 = (int(x0 * w), int(y0 * h))
    p1 = (int(x1 * w), int(y1 * h))
    center = ((p0[0] + p1[0]) // 2, (p0[1] + p1[1]) // 2)
    cv2.rectangle(frame, p0, p1, (0, 255, 0), 2)
    cv2.circle(frame, center, 8, (0, 255, 0), -1)
    cv2.putText(
        frame,
        f"person ({dance_style})",
        (p0[0], max(15, p0[1] - 8)),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (0, 255, 0),
        2,
    )
    cv2.putText(
        frame,
        f"X={box['norm_x']:.2f}  Y={box['norm_y']:.2f}  (Y from {y_source})",
        (10, 30),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (0, 255, 0),
        2,
    )

  auto_tag = "ON" if auto_dance_mode else "OFF"
  cv2.putText(
      frame,
      f"Style: {dance_style}  [Auto-Mode: {auto_tag}]",
      (10, 60),
      cv2.FONT_HERSHEY_SIMPLEX,
      0.65,
      (255, 220, 0),
      2,
  )
  cv2.putText(
      frame,
      f"Mode {mode}   [M] mode  [B] Y source  [D] auto-dance  [S] skeleton  [Q] quit",
      (10, h - 15),
      cv2.FONT_HERSHEY_SIMPLEX,
      0.5,
      (255, 255, 255),
      1,
  )


def main() -> None:
  parser = argparse.ArgumentParser(
      description="Person bounding-box & dance-style control for the soundscape engine"
  )
  parser.add_argument(
      "--audio", type=str, default=None, help="Path to audio file"
  )
  parser.add_argument(
      "--mode", type=int, default=1, choices=[1, 2], help="Initial mode"
  )
  parser.add_argument("--camera", type=int, default=0, help="Camera index")
  parser.add_argument(
      "--auto-dance",
      action="store_true",
      help="Automatically switch sound modes based on detected dance style",
  )
  args = parser.parse_args()

  engine = sc.start_audio(args.audio)
  engine.set_mode(args.mode)
  tracker = PersonTracker(args.camera)
  style_analyzer = DanceStyleAnalyzer()
  show_skeleton = False
  auto_dance_mode = args.auto_dance
  last_auto_mode = args.mode

  try:
    while True:
      frame, box, landmarks = tracker.read()
      if frame is None:
        print("Camera frame failed, stopping.")
        break

      dance_style = style_analyzer.update(landmarks)

      if auto_dance_mode and box is not None:
        # Map sharp/percussive movement to Mode 2, flowing/groove movement to Mode 1
        target_mode = (
            2 if dance_style in ("Sharp / Percussive", "Groove / Bounce") else 1
        )
        if target_mode != last_auto_mode:
          engine.set_mode(target_mode)
          last_auto_mode = target_mode

      if box is not None:
        sc.update_filter(box["norm_y"], box["norm_x"])
      # If the person is lost we simply don't update, so the sound holds.

      mode = engine.get_visual_data()["active_mode"]

      if show_skeleton:
        draw_skeleton(frame, landmarks)
      draw_overlay(
          frame, box, mode, tracker.y_source, dance_style, auto_dance_mode
      )
      cv2.imshow("Person Tracker", frame)

      key = cv2.waitKey(1) & 0xFF
      if key in (ord("q"), 27):
        break
      if key == ord("m"):
        sc.toggle_mode()
      if key == ord("b"):
        tracker.toggle_y_source()
      if key == ord("d"):
        auto_dance_mode = not auto_dance_mode
      if key == ord("s"):
        show_skeleton = not show_skeleton
  finally:
    tracker.close()
    sc.stop_audio()
    cv2.destroyAllWindows()


if __name__ == "__main__":
  main()