"""
Pose Tracker & 9-Feature Movement Extractor (MediaPipe Pose)
============================================================

Cleanly separated tracking layer for Sound of Gestures:
  Tracker (this file) -> bridge.py -> DemoSoundEngine (audio_engine.py)

Outputs normalized floats in [0.0, 1.0] matching bridge.py's data contract:
  - norm_x        : horizontal center in mirrored frame (0.0 left -> 1.0 right)
  - distance      : closeness to camera inverted (0.0 close -> 1.0 far back)
  - body_height   : vertical body height (0.0 crouched -> 0.5 normal -> 1.0 high/jumping)
  - hand_distance : distance between wrists, normalized by shoulder width
                    (0.0 hands together -> ~0.35 relaxed -> 1.0 wide apart)
  - wrist_height  : average height of visible wrists (0.0 low -> 1.0 overhead)
  - arm_span      : wrist reach from torso center (0.0 arms closed -> 1.0 arms wide)
  - speed         : overall movement speed (0.0 still -> 1.0 fast)
  - sharpness     : percussive burst intensity (0.0 smooth/still -> 1.0 sharp hit)
  - hip_bounce    : vertical hip (or shoulder fallback) bounce (0.0 steady -> 1.0 bouncing)

Supports up to 3 people simultaneously (`num_poses=3`), ordered left-to-right in
the mirrored frame for Multiple People stem control.
"""

from collections import deque
import math
import os
import time
import urllib.request
from typing import Any, Deque, Dict, List, Optional, Sequence, Tuple

import cv2
import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision

HERE = os.path.dirname(os.path.abspath(__file__))

MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/pose_landmarker/"
    "pose_landmarker_lite/float16/latest/pose_landmarker_lite.task"
)
MODEL_PATH = os.path.join(HERE, "pose_landmarker_lite.task")

# MediaPipe Pose landmark indices
LEFT_SHOULDER = 11
RIGHT_SHOULDER = 12
LEFT_WRIST = 15
RIGHT_WRIST = 16
LEFT_HIP = 23
RIGHT_HIP = 24
LEFT_KNEE = 25
RIGHT_KNEE = 26
LEFT_ANKLE = 27
RIGHT_ANKLE = 28

SPEED_KEY_INDICES = (
    LEFT_SHOULDER, RIGHT_SHOULDER,
    LEFT_WRIST, RIGHT_WRIST,
    LEFT_HIP, RIGHT_HIP,
    LEFT_ANKLE, RIGHT_ANKLE,
    LEFT_KNEE, RIGHT_KNEE,
)

# Detection & calibration constants
MIN_VISIBILITY = 0.5
MIN_LANDMARKS = 5
BOX_PADDING = 0.03
BOX_SMOOTHING = 0.45       # EMA weight on previous box (0 = raw, closer to 1 = smoother)
FEATURE_SMOOTHING = 0.35   # EMA weight on new value for positional features

# Frame calibration ranges -> [0.0, 1.0]
X_RANGE = (0.15, 0.85)          # mirrored horizontal travel
SIZE_RANGE = (0.30, 0.92)       # bounding-box height (close = 0.92, far = 0.30)
BODY_Y_DEADZONE = 0.025         # idle deadzone around locked body Y (locks varispeed at 0.5)
BODY_Y_SPAN = 0.22              # vertical travel from idle to reach 0.0 or 1.0
WRIST_Y_RANGE = (0.12, 0.88)    # flipped wrist Y (hips/waist ~= 0.0, overhead ~= 1.0)
BELLY_TORSO_FRAC = 0.72         # belly / 90-deg elbow height along shoulder->hip torso
WRIST_BELLY_DEADZONE = 0.12     # deadzone (in torso_h units) around belly -> exact 0.5
WRIST_BELLY_DOWN_SPAN = 0.70    # torso_h below belly to reach 0.0 (arms down)
WRIST_BELLY_UP_SPAN = 0.85      # torso_h above belly to reach 1.0 (hands high)
IDLE_CALIB_FRAMES = 10          # initial still frames averaged to lock idle baseline
ARM_SPAN_RANGE = (0.35, 1.65)   # avg wrist-to-torso distance / torso_h
SPEED_RANGE = (0.12, 1.55)      # normalized units / second
BOUNCE_RANGE = (0.015, 0.14)    # vertical hip travel over rolling window

ARM_RAISE_RANGE = (-0.8, 0.9)   # wrist above shoulder, in torso heights
LEG_RAISE_RANGE = (0.12, 0.75)  # height gap between knees/ankles, in torso heights
FASTEST_POINTS = 3              # speed follows the fastest points, so one limb counts

HISTORY_SECONDS = 1.1           # rolling window for baseline & hip_bounce
SPEED_WINDOW_SECONDS = 0.35     # shorter window for responsive speed
SHARPNESS_PEAK_WINDOW_SECONDS = 0.14  # short window so sharpness stops right after a hit

POSE_CONNECTIONS = vision.PoseLandmarksConnections.POSE_LANDMARKS


def clamp01(value: float) -> float:
    return max(0.0, min(1.0, float(value)))


def remap(value: float, lo: float, hi: float) -> float:
    if hi <= lo:
        return 0.0
    return clamp01((value - lo) / (hi - lo))


def _centered_deadzone(
    delta: float,
    deadzone: float,
    span_up: float,
    span_down: Optional[float] = None,
) -> float:
    """Map signed delta around 0 -> [0.0, 1.0], locking exact 0.5 inside +/-deadzone."""
    if abs(delta) <= deadzone:
        return 0.5
    if delta > 0.0:
        mag = (delta - deadzone) / max(span_up, 1e-6)
        return clamp01(0.5 + 0.5 * mag)
    down = span_up if span_down is None else span_down
    mag = (-delta - deadzone) / max(down, 1e-6)
    return clamp01(0.5 - 0.5 * mag)


def ensure_model(model_path: str = MODEL_PATH) -> str:
    if os.path.isfile(model_path):
        return model_path
    print(f"Downloading pose model to {model_path} ...")
    urllib.request.urlretrieve(MODEL_URL, model_path)
    print("Done.")
    return model_path


def _is_visible(lm: Any, min_vis: float = MIN_VISIBILITY) -> bool:
    vis = getattr(lm, "visibility", None)
    return vis is None or vis >= min_vis


def compute_bounding_rect(
    landmarks: Sequence[Any],
    min_vis: float = MIN_VISIBILITY,
) -> Optional[Tuple[float, float, float, float]]:
    """Return mirrored bounding box (x0, y0, x1, y1) in [0, 1], or None."""
    pts = [lm for lm in landmarks if _is_visible(lm, min_vis)]
    if len(pts) < MIN_LANDMARKS:
        return None
    xs = [1.0 - lm.x for lm in pts]
    ys = [lm.y for lm in pts]
    return (
        max(0.0, min(xs) - BOX_PADDING),
        max(0.0, min(ys) - BOX_PADDING),
        min(1.0, max(xs) + BOX_PADDING),
        min(1.0, max(ys) + BOX_PADDING),
    )


class PoseFeatureExtractor:
    """
    Converts a single person's MediaPipe pose landmarks into the 9 normalized
    [0.0, 1.0] movement features expected by bridge.py.
    """

    def __init__(self, min_visibility: float = MIN_VISIBILITY):
        self.min_visibility = min_visibility
        self._rect: Optional[Tuple[float, float, float, float]] = None
        self._smoothed: Dict[str, float] = {}
        # Rolling history entries: (timestamp_s, key_points_dict, bounce_y)
        self._history: Deque[Tuple[float, Dict[int, Tuple[float, float]], Optional[float]]] = deque()
        # Instantaneous speed samples: (timestamp_s, units_per_sec)
        self._speed_samples: Deque[Tuple[float, float]] = deque()
        self._sharpness_smooth: float = 0.0
        # Idle baseline calibration (locks neutral 0.5 for body_height and wrist_height_rel)
        self._idle_body_samples: List[float] = []
        self._idle_wrist_samples: List[float] = []
        self._idle_body_y: Optional[float] = None
        self._idle_wrist_y: Optional[float] = None

    def recalibrate(self) -> None:
        """Clear locked idle baseline so the next still frames become the new 0.5 zero point."""
        self._idle_body_samples.clear()
        self._idle_wrist_samples.clear()
        self._idle_body_y = None
        self._idle_wrist_y = None

    def reset(self) -> None:
        self._rect = None
        self._smoothed.clear()
        self._history.clear()
        self._speed_samples.clear()
        self._sharpness_smooth = 0.0
        self.recalibrate()

    def _ema(self, key: str, raw: float, alpha: float = FEATURE_SMOOTHING) -> float:
        val = clamp01(raw)
        prev = self._smoothed.get(key)
        if prev is None:
            self._smoothed[key] = val
        else:
            self._smoothed[key] = prev * (1.0 - alpha) + val * alpha
        return self._smoothed[key]

    def update(
        self,
        landmarks: Optional[Sequence[Any]],
        timestamp_s: Optional[float] = None,
    ) -> Tuple[Optional[Tuple[float, float, float, float]], Optional[Dict[str, float]]]:
        """
        Update extractor with one frame of 33 pose landmarks.
        Returns (smoothed_rect, features_dict) or (None, None) if invalid.
        """
        if landmarks is None or len(landmarks) < 29:
            return None, None

        rect = compute_bounding_rect(landmarks, self.min_visibility)
        if rect is None:
            return None, None

        now = time.monotonic() if timestamp_s is None else float(timestamp_s)

        # Smooth bounding rect
        if self._rect is None:
            self._rect = rect
        else:
            a = BOX_SMOOTHING
            self._rect = tuple(a * old + (1.0 - a) * new for old, new in zip(self._rect, rect))
        x0, y0, x1, y1 = self._rect

        vis = lambda idx: _is_visible(landmarks[idx], self.min_visibility)

        # 1. norm_x: mirrored horizontal center
        raw_norm_x = remap((x0 + x1) * 0.5, *X_RANGE)
        norm_x = self._ema("norm_x", raw_norm_x)

        # 2. distance: 0.0 close to camera -> 1.0 far back
        closeness = remap(y1 - y0, *SIZE_RANGE)
        distance = self._ema("distance", 1.0 - closeness)

        # 3. body_height: vertical upper-body height relative to locked idle baseline
        #    (idle = locked 0.50, crouched -> 0.0, jumping/reaching -> 1.0)
        box_center_y = (y0 + y1) * 0.5
        if vis(LEFT_SHOULDER) and vis(RIGHT_SHOULDER):
            shoulder_y = (landmarks[LEFT_SHOULDER].y + landmarks[RIGHT_SHOULDER].y) * 0.5
            ref_y = 0.5 * box_center_y + 0.5 * shoulder_y
        else:
            ref_y = box_center_y

        if self._idle_body_y is None:
            self._idle_body_samples.append(ref_y)
            idle_body_ref = sum(self._idle_body_samples) / len(self._idle_body_samples)
            if len(self._idle_body_samples) >= IDLE_CALIB_FRAMES:
                self._idle_body_y = idle_body_ref
        else:
            idle_body_ref = self._idle_body_y

        # Image Y grows downward, so moving UP gives positive (idle_body_ref - ref_y)
        raw_body_height = _centered_deadzone(idle_body_ref - ref_y, BODY_Y_DEADZONE, BODY_Y_SPAN)
        body_height = self._ema("body_height", raw_body_height)

        # Torso geometry helpers for scale-invariant hand_distance & arm_span
        has_shoulders = vis(LEFT_SHOULDER) and vis(RIGHT_SHOULDER)
        has_hips = vis(LEFT_HIP) and vis(RIGHT_HIP)
        shoulder_w: Optional[float] = None
        if has_shoulders:
            ls, rs = landmarks[LEFT_SHOULDER], landmarks[RIGHT_SHOULDER]
            shoulder_w = math.hypot(ls.x - rs.x, ls.y - rs.y)

        torso_center: Optional[Tuple[float, float]] = None
        torso_h: Optional[float] = None
        if has_shoulders and has_hips:
            ls, rs = landmarks[LEFT_SHOULDER], landmarks[RIGHT_SHOULDER]
            lh, rh = landmarks[LEFT_HIP], landmarks[RIGHT_HIP]
            sx, sy = (ls.x + rs.x) * 0.5, (ls.y + rs.y) * 0.5
            hx, hy = (lh.x + rh.x) * 0.5, (lh.y + rh.y) * 0.5
            torso_center = ((sx + hx) * 0.5, (sy + hy) * 0.5)
            torso_h = max(math.hypot(sx - hx, sy - hy), 0.08)
        elif has_shoulders and shoulder_w is not None:
            ls, rs = landmarks[LEFT_SHOULDER], landmarks[RIGHT_SHOULDER]
            sx, sy = (ls.x + rs.x) * 0.5, (ls.y + rs.y) * 0.5
            # Estimate torso center slightly below mid-shoulder when hips are out of frame
            est_torso_h = max(shoulder_w * 1.4, 0.12)
            torso_center = (sx, sy + est_torso_h * 0.45)
            torso_h = est_torso_h

        # 4. hand_distance: wrist-to-wrist distance normalized by 3x shoulder width
        #    (hands together ~= 0.05, normal relaxed stance ~= 0.35-0.40, wide arms ~= 1.0)
        if vis(LEFT_WRIST) and vis(RIGHT_WRIST):
            lw, rw = landmarks[LEFT_WRIST], landmarks[RIGHT_WRIST]
            wrist_dist = math.hypot(lw.x - rw.x, lw.y - rw.y)
            if shoulder_w is not None and shoulder_w > 0.05:
                raw_hand_dist = clamp01(wrist_dist / (3.0 * shoulder_w))
            else:
                raw_hand_dist = clamp01(wrist_dist)
            hand_distance = self._ema("hand_distance", raw_hand_dist)
        else:
            hand_distance = self._smoothed.get("hand_distance", 0.40)

        # 5. wrist_height (absolute 0..1 for multi-person stems)
        #    & wrist_height_rel (anchored at belly / 90-deg elbow height = 0.5;
        #    lower -> 0.0, higher -> 1.0)
        wrist_ys = [landmarks[i].y for i in (LEFT_WRIST, RIGHT_WRIST) if vis(i)]
        if wrist_ys:
            avg_wrist_y = sum(wrist_ys) / len(wrist_ys)
            wrist_height = self._ema("wrist_height", remap(1.0 - avg_wrist_y, *WRIST_Y_RANGE))

            # Anatomical belly / 90-degree elbow reference height
            if has_shoulders and torso_h is not None:
                sh_y = (landmarks[LEFT_SHOULDER].y + landmarks[RIGHT_SHOULDER].y) * 0.5
                belly_y = sh_y + BELLY_TORSO_FRAC * torso_h
                rel_torso = (belly_y - avg_wrist_y) / max(torso_h, 0.08)
                raw_wrist_rel = _centered_deadzone(
                    rel_torso, WRIST_BELLY_DEADZONE, WRIST_BELLY_UP_SPAN, WRIST_BELLY_DOWN_SPAN
                )
            else:
                # Fallback if shoulders aren't visible: center around box middle
                belly_y = y0 + 0.55 * (y1 - y0)
                span_y = max((y1 - y0) * 0.35, 0.15)
                raw_wrist_rel = _centered_deadzone(belly_y - avg_wrist_y, 0.03, span_y)
            wrist_height_rel = self._ema("wrist_height_rel", raw_wrist_rel)
        else:
            wrist_height = self._smoothed.get("wrist_height", 0.5)
            wrist_height_rel = self._ema("wrist_height_rel", 0.5)

        # 6. arm_span: average wrist distance from torso center / torso height
        visible_wrists = [landmarks[i] for i in (LEFT_WRIST, RIGHT_WRIST) if vis(i)]
        if visible_wrists and torso_center is not None and torso_h is not None:
            tx, ty = torso_center
            avg_reach = sum(math.hypot(w.x - tx, w.y - ty) for w in visible_wrists) / len(visible_wrists)
            raw_arm_span = remap(avg_reach / torso_h, *ARM_SPAN_RANGE)
            arm_span = self._ema("arm_span", raw_arm_span)
        else:
            arm_span = self._smoothed.get("arm_span", 0.5)

        # Limb features. The higher arm / lifted leg wins, so one limb is enough.
        raised = [
            (landmarks[sh].y - landmarks[wr].y) / torso_h
            for sh, wr in ((LEFT_SHOULDER, LEFT_WRIST), (RIGHT_SHOULDER, RIGHT_WRIST))
            if torso_h is not None and vis(sh) and vis(wr)
        ]
        if raised:
            arm_raise = self._ema("arm_raise", remap(max(raised), *ARM_RAISE_RANGE), alpha=0.5)
        else:
            arm_raise = self._smoothed.get("arm_raise", 0.0)

        gaps = [
            abs(landmarks[a].y - landmarks[b].y) / torso_h
            for a, b in ((LEFT_KNEE, RIGHT_KNEE), (LEFT_ANKLE, RIGHT_ANKLE))
            if torso_h is not None and vis(a) and vis(b)
        ]
        # Legs out of view fall back to 0 so an effect never stays stuck on
        leg_raise = self._ema("leg_raise", remap(max(gaps, default=0.0), *LEG_RAISE_RANGE), alpha=0.5)

        # --- Temporal features (speed, sharpness, hip_bounce) ---
        key_pts: Dict[int, Tuple[float, float]] = {
            idx: (landmarks[idx].x, landmarks[idx].y)
            for idx in SPEED_KEY_INDICES
            if vis(idx)
        }

        bounce_y: Optional[float] = None
        if has_hips:
            bounce_y = (landmarks[LEFT_HIP].y + landmarks[RIGHT_HIP].y) * 0.5
        elif has_shoulders:
            bounce_y = (landmarks[LEFT_SHOULDER].y + landmarks[RIGHT_SHOULDER].y) * 0.5

        if self._history:
            prev_t, prev_pts, _ = self._history[-1]
            dt = now - prev_t
            if dt > 1e-4:
                common = [i for i in key_pts if i in prev_pts]
                if common:
                    moves = sorted(
                        (math.hypot(key_pts[i][0] - prev_pts[i][0], key_pts[i][1] - prev_pts[i][1])
                         for i in common),
                        reverse=True,
                    )[:FASTEST_POINTS]
                    disp = sum(moves) / len(moves)
                    inst_speed = disp / dt
                    self._speed_samples.append((now, inst_speed))

        self._history.append((now, key_pts, bounce_y))

        # Trim rolling windows
        cutoff_hist = now - HISTORY_SECONDS
        while self._history and self._history[0][0] < cutoff_hist:
            self._history.popleft()
        while self._speed_samples and self._speed_samples[0][0] < cutoff_hist:
            self._speed_samples.popleft()

        # 7. speed: recent average movement speed (responsive ~0.35s window)
        cutoff_speed = now - SPEED_WINDOW_SECONDS
        recent_speeds = [s for t, s in self._speed_samples if t >= cutoff_speed]
        if recent_speeds:
            avg_recent_speed = sum(recent_speeds) / len(recent_speeds)
            speed = self._ema("speed", remap(avg_recent_speed, *SPEED_RANGE), alpha=0.35)
        else:
            speed = self._ema("speed", 0.0, alpha=0.35)

        # 8. sharpness: burstiness (only measures peak over the last ~0.14s so beeps stop promptly)
        if len(self._speed_samples) >= 4:
            cutoff_sharp = now - SHARPNESS_PEAK_WINDOW_SECONDS
            recent_burst = [s for t, s in self._speed_samples if t >= cutoff_sharp]
            all_speeds = [s for _, s in self._speed_samples]
            avg_all = sum(all_speeds) / len(all_speeds)
            peak_speed = max(recent_burst) if recent_burst else 0.0
            if peak_speed < 0.45:
                raw_sharp = 0.0
            else:
                burst_ratio = peak_speed / (avg_all + 0.15)
                ratio_score = remap(burst_ratio, 1.5, 3.2)
                mag_score = remap(peak_speed, 0.45, 2.2)
                raw_sharp = clamp01(ratio_score * (0.45 + 0.55 * mag_score))
        else:
            raw_sharp = 0.0

        # Fast attack and fast decay so sharp hits trigger crisply and stop right away
        sharp_alpha = 0.70 if raw_sharp > self._sharpness_smooth else 0.45
        self._sharpness_smooth = (
            self._sharpness_smooth * (1.0 - sharp_alpha) + raw_sharp * sharp_alpha
        )
        sharpness = clamp01(self._sharpness_smooth)

        # 9. hip_bounce: vertical travel of hips (or shoulders fallback) over rolling window
        bounce_vals = [by for _, _, by in self._history if by is not None]
        if len(bounce_vals) >= 4:
            travel = max(bounce_vals) - min(bounce_vals)
            hip_bounce = self._ema("hip_bounce", remap(travel, *BOUNCE_RANGE), alpha=0.30)
        else:
            hip_bounce = self._ema("hip_bounce", 0.0, alpha=0.30)

        features: Dict[str, float] = {
            "norm_x": norm_x,
            "distance": distance,
            "body_height": body_height,
            "hand_distance": hand_distance,
            "wrist_height": wrist_height,
            "wrist_height_rel": wrist_height_rel,
            "arm_span": arm_span,
            "arm_raise": arm_raise,
            "leg_raise": leg_raise,
            "speed": speed,
            "sharpness": sharpness,
            "hip_bounce": hip_bounce,
        }
        return self._rect, features


class MultiPersonTracker:
    """
    Webcam + MediaPipe Pose tracker supporting up to `max_poses` people (default 3).
    People are returned sorted left-to-right in the mirrored camera frame.
    """

    def __init__(self, camera_index: int = 0, max_poses: int = 3):
        self.max_poses = max(1, int(max_poses))
        model_path = ensure_model()
        options = vision.PoseLandmarkerOptions(
            base_options=mp_python.BaseOptions(model_asset_path=model_path),
            running_mode=vision.RunningMode.VIDEO,
            num_poses=self.max_poses,
        )
        self.landmarker = vision.PoseLandmarker.create_from_options(options)

        self.cap = cv2.VideoCapture(camera_index)
        if not self.cap.isOpened():
            self.landmarker.close()
            raise RuntimeError(f"Could not open camera {camera_index}")

        self._t0 = time.monotonic()
        self._last_ts_ms = -1
        self._extractors: List[PoseFeatureExtractor] = [
            PoseFeatureExtractor() for _ in range(self.max_poses)
        ]

    def read(self) -> Tuple[Optional[Any], List[Dict[str, Any]]]:
        """
        Read one webcam frame and detect up to `max_poses` people.
        Returns (mirrored_bgr_frame, people_list), where `people_list` is sorted
        left-to-right and each item contains:
            {"rect": (x0,y0,x1,y1), "landmarks": [...], "features": {...}}
        """
        ok, frame = self.cap.read()
        if not ok:
            return None, []

        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)

        now = time.monotonic()
        ts_ms = int((now - self._t0) * 1000)
        if ts_ms <= self._last_ts_ms:
            ts_ms = self._last_ts_ms + 1
        self._last_ts_ms = ts_ms

        result = self.landmarker.detect_for_video(mp_image, ts_ms)
        display = cv2.flip(frame, 1)

        if not result.pose_landmarks:
            for ext in self._extractors:
                ext.reset()
            return display, []

        # Sort raw detections left-to-right in mirrored space so slot assignment stays stable
        raw_detections: List[Tuple[float, Sequence[Any]]] = []
        for lm_list in result.pose_landmarks[: self.max_poses]:
            rect = compute_bounding_rect(lm_list)
            if rect is not None:
                center_x = (rect[0] + rect[2]) * 0.5
                raw_detections.append((center_x, lm_list))
        raw_detections.sort(key=lambda item: item[0])

        people: List[Dict[str, Any]] = []
        for slot, (_, lm_list) in enumerate(raw_detections):
            rect, features = self._extractors[slot].update(lm_list, timestamp_s=now)
            if rect is not None and features is not None:
                people.append({
                    "slot": slot,
                    "rect": rect,
                    "landmarks": lm_list,
                    "features": features,
                })

        for unused_slot in range(len(raw_detections), self.max_poses):
            self._extractors[unused_slot].reset()

        return display, people

    @staticmethod
    def pick_primary_person(people: Sequence[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
        """Return the closest/largest detected person for Single-Person mode."""
        if not people:
            return None
        return max(
            people,
            key=lambda p: (p["rect"][2] - p["rect"][0]) * (p["rect"][3] - p["rect"][1]),
        )

    def recalibrate(self) -> None:
        """Re-lock the idle zero position for all tracked people."""
        for ext in self._extractors:
            ext.recalibrate()

    def close(self) -> None:
        self.cap.release()
        self.landmarker.close()


# ==============================================================================
# SELF-TEST (run `python pose_tracker.py` to verify all 9 features without camera)
# ==============================================================================

def _make_synthetic_pose(
    cx: float = 0.5,
    shoulder_y: float = 0.36,
    shoulder_w: float = 0.22,
    torso_h: float = 0.26,
    wrist_dx: float = 0.14,
    wrist_y: float = 0.56,
) -> List[Any]:
    """Create 33 synthetic MediaPipe-like landmarks (unmirrored x, y, visibility)."""
    class _LM:
        __slots__ = ("x", "y", "visibility")
        def __init__(self, x: float, y: float, visibility: float = 0.99):
            self.x = x
            self.y = y
            self.visibility = visibility

    lms = [_LM(cx, shoulder_y - 0.10, 0.95) for _ in range(33)]
    hip_y = shoulder_y + torso_h
    ankle_y = min(0.96, hip_y + torso_h * 1.1)

    # Shoulders
    lms[LEFT_SHOULDER] = _LM(cx + shoulder_w * 0.5, shoulder_y)
    lms[RIGHT_SHOULDER] = _LM(cx - shoulder_w * 0.5, shoulder_y)
    # Wrists
    lms[LEFT_WRIST] = _LM(cx + wrist_dx, wrist_y)
    lms[RIGHT_WRIST] = _LM(cx - wrist_dx, wrist_y)
    # Hips
    lms[LEFT_HIP] = _LM(cx + shoulder_w * 0.35, hip_y)
    lms[RIGHT_HIP] = _LM(cx - shoulder_w * 0.35, hip_y)
    # Knees
    lms[LEFT_KNEE] = _LM(cx + shoulder_w * 0.32, hip_y + torso_h * 0.55)
    lms[RIGHT_KNEE] = _LM(cx - shoulder_w * 0.32, hip_y + torso_h * 0.55)
    # Ankles
    lms[LEFT_ANKLE] = _LM(cx + shoulder_w * 0.30, ankle_y)
    lms[RIGHT_ANKLE] = _LM(cx - shoulder_w * 0.30, ankle_y)
    return lms


if __name__ == "__main__":
    ext = PoseFeatureExtractor()
    t = 0.0

    # 1. Still standing with hands at belly / 90-degree elbows (shoulder=0.36, hip=0.62 -> belly~=0.55)
    for _ in range(15):
        t += 1.0 / 30.0
        _, f_relaxed = ext.update(_make_synthetic_pose(wrist_dx=0.14, wrist_y=0.55), t)
    assert f_relaxed is not None
    expected_keys = {
        "norm_x", "distance", "body_height", "hand_distance",
        "wrist_height", "wrist_height_rel", "arm_span", "arm_raise", "leg_raise", "speed", "sharpness", "hip_bounce",
    }
    assert set(f_relaxed.keys()) == expected_keys
    assert all(0.0 <= v <= 1.0 for v in f_relaxed.values())
    assert abs(f_relaxed["body_height"] - 0.5) < 1e-6, f"Expected idle body_height==0.5, got {f_relaxed['body_height']}"
    assert abs(f_relaxed["wrist_height_rel"] - 0.5) < 1e-6, f"Expected belly wrist_height_rel==0.5, got {f_relaxed['wrist_height_rel']}"
    assert f_relaxed["hand_distance"] >= 0.35, f"Expected relaxed hand_distance>=0.35, got {f_relaxed['hand_distance']}"
    assert f_relaxed["speed"] < 0.05, f"Expected still speed<0.05, got {f_relaxed['speed']}"
    assert f_relaxed["sharpness"] == 0.0, f"Expected still sharpness==0.0, got {f_relaxed['sharpness']}"

    # Lowering hands below belly -> wrist_height_rel < 0.5; raising above belly -> > 0.5
    ext_hl = PoseFeatureExtractor()
    for k in range(12):
        _, f_low = ext_hl.update(_make_synthetic_pose(wrist_y=0.72), (k + 1) / 30.0)
    assert f_low is not None and f_low["wrist_height_rel"] < 0.25, f"Expected low hands < 0.25, got {f_low['wrist_height_rel']}"
    for k in range(12):
        _, f_high = ext_hl.update(_make_synthetic_pose(wrist_y=0.25), (k + 13) / 30.0)
    assert f_high is not None and f_high["wrist_height_rel"] > 0.85, f"Expected high hands > 0.85, got {f_high['wrist_height_rel']}"

    # 2. Hands close together -> hand_distance near 0
    for _ in range(15):
        t += 1.0 / 30.0
        _, f_closed = ext.update(_make_synthetic_pose(wrist_dx=0.01, wrist_y=0.48), t)
    assert f_closed is not None and f_closed["hand_distance"] < 0.08

    # 3. Sharp percussive hit -> sharpness crosses 0.45 gate
    ext_hit = PoseFeatureExtractor()
    th = 0.0
    for _ in range(15):
        th += 1.0 / 30.0
        ext_hit.update(_make_synthetic_pose(wrist_dx=0.10, wrist_y=0.55), th)
    # Sudden snap outward & up in 2 frames
    th += 1.0 / 30.0
    ext_hit.update(_make_synthetic_pose(wrist_dx=0.42, wrist_y=0.22), th)
    th += 1.0 / 30.0
    _, f_hit = ext_hit.update(_make_synthetic_pose(wrist_dx=0.45, wrist_y=0.18), th)
    assert f_hit is not None and f_hit["sharpness"] >= 0.45, f"Expected sharp hit >= 0.45, got {f_hit}"
    # Holding still for ~0.25s (8 frames) should quickly silence sharpness below the 0.45 gate
    f_after = None
    for _ in range(8):
        th += 1.0 / 30.0
        _, f_after = ext_hit.update(_make_synthetic_pose(wrist_dx=0.45, wrist_y=0.18), th)
    assert f_after is not None and f_after["sharpness"] < 0.45, (
        f"Expected sharpness to decay below 0.45 quickly, got {f_after['sharpness']}"
    )

    # 4. Vertical hip bounce
    ext_b = PoseFeatureExtractor()
    tb = 0.0
    f_bounce = None
    for k in range(25):
        tb += 1.0 / 30.0
        sy = 0.36 + 0.07 * math.sin(k * 0.6)
        _, f_bounce = ext_b.update(_make_synthetic_pose(shoulder_y=sy), tb)
    assert f_bounce is not None and f_bounce["hip_bounce"] > 0.6, f"Expected high bounce, got {f_bounce}"

    print("pose_tracker.py self-test PASSED:")
    print("  Relaxed:     ", {k: round(v, 3) for k, v in f_relaxed.items()})
    print("  Hands close: ", round(f_closed["hand_distance"], 3))
    print("  Sharp hit:   ", round(f_hit["sharpness"], 3))
    print("  Hip bounce:  ", round(f_bounce["hip_bounce"], 3))