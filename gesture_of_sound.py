"""
Gesture of Sound: camera-controlled dual-mode soundscape (single file)

A webcam tracks one person with MediaPipe Pose. Their position drives a looping
audio file in real time, and their dance style can switch the sound mode.

Audio modes:
  MODE 1 (Ambient Drone + Flutter)
    Y: 4-pole low-pass cutoff (80 Hz deep rumble -> 8 kHz bright) + make-up gain
    X: rhythmic flutter (0 = smooth drone -> 15 Hz pulsing)
  MODE 2 (Sample & Hold computer beeps)
    Y: beep timbre (warm wood <-> pure sine <-> sharp/crystalline)
    X: beep trigger rate (2 Hz slow pings -> 22 Hz fast data stream)

Controls: [M] mode  [B] Y source  [D] auto-dance  [S] skeleton  [Q]/Esc quit
"""

import argparse
from collections import deque
import math
import os
import random
import threading
import time
import urllib.request
from typing import Optional, Tuple

import cv2
import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision
import numpy as np
import sounddevice as sd
import soundfile as sf
from scipy import signal

HERE = os.path.dirname(os.path.abspath(__file__))

# ==============================================================================
# SETTINGS
# ==============================================================================

# --- Camera / tracking ---
MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/pose_landmarker/"
    "pose_landmarker_lite/float16/latest/pose_landmarker_lite.task"
)
MODEL_PATH = os.path.join(HERE, "pose_landmarker_lite.task")

MIN_VISIBILITY = 0.5  # landmarks below this are ignored when building the box
MIN_LANDMARKS = 5  # visible landmarks needed to count as a person
BOX_PADDING = 0.03  # extra margin around the landmarks (fraction of frame)
BOX_SMOOTHING = 0.5  # 0 = no smoothing, closer to 1 = smoother but laggier

# Part of the camera frame that maps to the full 0..1 range.
X_RANGE = (0.15, 0.85)  # box center X
Y_RANGE = (0.15, 0.85)  # box center Y (used in "center" mode)
SIZE_RANGE = (0.35, 0.95)  # box height as fraction of frame ("size" mode)
Y_SOURCES = ("size", "center")  # B key cycles through these

# --- Dance style detection ---
STYLE_WINDOW_SIZE = 35  # frames (~1.2 s at 30 FPS)
STYLE_HOLD_FRAMES = 15  # frames before switching style label (reduces flicker)

# --- Audio ---
AUDIO_EXTS = (".wav", ".flac", ".mp3", ".ogg", ".aiff")
PREFERRED_AUDIO = (
    "DreamyDrone.wav", "DreamyDrone.flac", "DarkCinematic.wav",
    "Forest.flac", "Drums.wav", "Harmony.mp3", "Techno.wav",
)


# ==============================================================================
# AUDIO ENGINE
# ==============================================================================

class AudioEngine:
    """Streams a looping audio file through one of two switchable modes."""

    MODE_AMBIENT_FLUTTER = 1
    MODE_SAMPLE_AND_HOLD = 2

    # Mode 1
    MIN_LP_FREQ = 80.0
    MAX_LP_FREQ = 8000.0
    MIN_FLUTTER_RATE = 1.5
    MAX_FLUTTER_RATE = 15.0
    GAIN_BOOST_MAX = 3.2
    FILTER_ORDER = 4  # 4-pole (-24 dB/oct)

    # Mode 2
    M2_MIN_BEEP_RATE = 2.0
    M2_MAX_BEEP_RATE = 22.0
    PITCHES = np.array([
        220.00, 261.63, 293.66, 329.63, 392.00, 440.00, 523.25, 587.33,
        659.25, 783.99, 880.00, 1046.50, 1174.66, 1318.51, 1567.98, 1760.00,
    ], dtype=np.float32)

    # Input smoothing (exponential moving average)
    SMOOTHING_PREV = 0.85
    SMOOTHING_NEW = 0.15

    def __init__(self, audio_path: Optional[str] = None, block_size: int = 1024):
        self.block_size = block_size
        self.audio_path = self._resolve_audio_file(audio_path)

        self.audio_data, self.sample_rate = sf.read(self.audio_path, dtype="float32")
        if self.audio_data.ndim == 1:
            self.audio_data = self.audio_data[:, np.newaxis]
        self.channels = self.audio_data.shape[1]
        self.total_frames = len(self.audio_data)

        self.active_mode = self.MODE_AMBIENT_FLUTTER
        self.is_running = False
        self.stream: Optional[sd.OutputStream] = None
        self._lock = threading.Lock()
        self._playhead = 0

        # Control state (x starts at 0 so flutter is OFF)
        self.smooth_y = 0.5
        self.smooth_x = 0.0

        # Mode 1 state
        self.current_gain = self._calc_gain(self.smooth_y)
        self._lp_sos = signal.butter(
            self.FILTER_ORDER, self._calc_cutoff(self.smooth_y),
            btype="low", fs=self.sample_rate, output="sos",
        )
        zi = signal.sosfilt_zi(self._lp_sos)
        self._lp_zi = np.repeat(zi[:, np.newaxis, :], self.channels, axis=1)
        self._flutter_phase = 0.0

        # Mode 2 state
        self.beep_rate_hz = self._calc_m2_beep_rate(self.smooth_x)
        self._sh_sos = signal.butter(
            self.FILTER_ORDER, self._calc_m2_cutoff(self.smooth_y),
            btype="low", fs=self.sample_rate, output="sos",
        )
        self._sh_zi = np.zeros((self._sh_sos.shape[0], 2, self.channels), dtype=np.float32)
        self._sh_clock_phase = 0.0
        self._beep_osc_phase = 0.0
        self._beep_env = 0.0
        self._beep_attack_phase = 0
        self._current_beep_pitch = float(self.PITCHES[5])  # 440 Hz

    # --- file handling -------------------------------------------------------
    @staticmethod
    def _resolve_audio_file(preferred: Optional[str]) -> str:
        if preferred:
            for p in (preferred, os.path.join("audio", preferred),
                      os.path.join(HERE, "audio", preferred)):
                if os.path.isfile(p):
                    return os.path.abspath(p)

        folders = (os.path.join(HERE, "audio"), "audio", HERE, ".")
        for name in PREFERRED_AUDIO:
            for folder in folders:
                p = os.path.join(folder, name)
                if os.path.isfile(p):
                    return os.path.abspath(p)

        for folder in folders:
            if os.path.isdir(folder):
                for fname in sorted(os.listdir(folder)):
                    if fname.lower().endswith(AUDIO_EXTS):
                        return os.path.abspath(os.path.join(folder, fname))

        raise FileNotFoundError("No audio file found in 'audio/' or the script folder.")

    # --- control mappings ----------------------------------------------------
    @staticmethod
    def _clamp(v: float) -> float:
        return max(0.0, min(1.0, float(v)))

    def _calc_cutoff(self, v: float) -> float:
        return float(self.MIN_LP_FREQ * (self.MAX_LP_FREQ / self.MIN_LP_FREQ) ** self._clamp(v))

    def _calc_gain(self, v: float) -> float:
        return float(1.0 + self.GAIN_BOOST_MAX * (1.0 - self._clamp(v)) ** 1.6)

    def _calc_m2_cutoff(self, v: float) -> float:
        return float(350.0 + self._clamp(v) ** 1.4 * (8500.0 - 350.0))

    def _calc_m2_beep_rate(self, v: float) -> float:
        return float(self.M2_MIN_BEEP_RATE
                     + self._clamp(v) ** 1.2 * (self.M2_MAX_BEEP_RATE - self.M2_MIN_BEEP_RATE))

    # --- public API ----------------------------------------------------------
    def set_mode(self, mode: int) -> None:
        if mode in (self.MODE_AMBIENT_FLUTTER, self.MODE_SAMPLE_AND_HOLD):
            with self._lock:
                self.active_mode = mode

    def toggle_mode(self) -> int:
        new = (self.MODE_SAMPLE_AND_HOLD
               if self.active_mode == self.MODE_AMBIENT_FLUTTER
               else self.MODE_AMBIENT_FLUTTER)
        self.set_mode(new)
        return new

    def update_filter(self, norm_y: float, norm_x: float = 0.0) -> None:
        """Thread-safe update from normalized [0..1] coordinates, with smoothing."""
        y, x = self._clamp(norm_y), self._clamp(norm_x)
        sm_y = self.smooth_y * self.SMOOTHING_PREV + y * self.SMOOTHING_NEW
        sm_x = self.smooth_x * self.SMOOTHING_PREV + x * self.SMOOTHING_NEW

        new_lp = signal.butter(self.FILTER_ORDER, self._calc_cutoff(sm_y),
                               btype="low", fs=self.sample_rate, output="sos")
        new_sh = signal.butter(self.FILTER_ORDER, self._calc_m2_cutoff(sm_y),
                               btype="low", fs=self.sample_rate, output="sos")

        with self._lock:
            self.smooth_y, self.smooth_x = sm_y, sm_x
            self.current_gain = self._calc_gain(sm_y)
            self.beep_rate_hz = self._calc_m2_beep_rate(sm_x)
            self._lp_sos = new_lp
            self._sh_sos = new_sh

    def start(self) -> None:
        if self.is_running:
            return
        self.stream = sd.OutputStream(
            samplerate=self.sample_rate, channels=self.channels,
            blocksize=self.block_size, callback=self._audio_callback, dtype="float32",
        )
        self.stream.start()
        self.is_running = True

    def stop(self) -> None:
        if not self.is_running:
            return
        if self.stream:
            self.stream.stop()
            self.stream.close()
            self.stream = None
        self.is_running = False

    # --- audio thread --------------------------------------------------------
    def _read_loop(self, frames: int) -> np.ndarray:
        """Next `frames` samples of the audio file, wrapping seamlessly."""
        pos = self._playhead
        end = pos + frames
        if end <= self.total_frames:
            self._playhead = end % self.total_frames
            return self.audio_data[pos:end]
        part1 = self.audio_data[pos:]
        rem = frames - len(part1)
        self._playhead = rem
        return np.concatenate((part1, self.audio_data[:rem]), axis=0)

    def _audio_callback(self, outdata, frames, time_info, status):
        with self._lock:
            chunk = self._read_loop(frames)
            if self.active_mode == self.MODE_AMBIENT_FLUTTER:
                out = self._render_mode1(chunk, frames)
            else:
                out = self._render_mode2(chunk, frames)
        outdata[:] = out

    def _render_mode1(self, chunk: np.ndarray, frames: int) -> np.ndarray:
        """4-pole low-pass + make-up gain + depth-modulated flutter gate."""
        filtered, self._lp_zi = signal.sosfilt(self._lp_sos, chunk, axis=0, zi=self._lp_zi)
        out = filtered * self.current_gain

        sm_x = self.smooth_x
        if sm_x >= 0.04:
            rate = self.MIN_FLUTTER_RATE + (sm_x ** 1.8) * (self.MAX_FLUTTER_RATE - self.MIN_FLUTTER_RATE)
            t = np.arange(frames) / self.sample_rate
            lfo = 0.5 + 0.5 * np.cos(2.0 * np.pi * rate * t + self._flutter_phase)
            gate = np.clip((lfo - 0.35) * 5.0, 0.0, 1.0)
            depth = min(1.0, sm_x * 1.35)
            mod = (1.0 - depth) + depth * gate
            out = out * mod[:, np.newaxis]
            self._flutter_phase = (
                self._flutter_phase + 2.0 * np.pi * rate * frames / self.sample_rate
            ) % (2.0 * np.pi)
        else:
            self._flutter_phase = 0.0
        return out

    def _render_mode2(self, chunk: np.ndarray, frames: int) -> np.ndarray:
        """Filtered ambient bed + sample-and-hold beeps (timbre set by Y)."""
        sr = float(self.sample_rate)
        sm_y = self.smooth_y

        bed, self._sh_zi = signal.sosfilt(self._sh_sos, chunk, axis=0, zi=self._sh_zi)
        bed = bed * 0.35

        # Y = 0.5 pure sine; above = bright harmonics; below = warm mallet + sub-octave
        if sm_y >= 0.5:
            y_harm = ((sm_y - 0.5) / 0.5) ** 1.3
            y_warm = 0.0
            attack_frames = int(sr * 0.003)
            decay_time = 0.045
            gain_eq = 1.0 / (1.0 + y_harm * 0.35)
        else:
            y_harm = 0.0
            y_warm = (0.5 - sm_y) / 0.5
            attack_frames = int(sr * (0.003 + y_warm * 0.013))
            decay_time = 0.045 + y_warm * 0.025
            gain_eq = 1.0 / (1.0 + y_warm * 0.20)

        env_decay = math.exp(-1.0 / (sr * decay_time))
        clock_step = float(self.beep_rate_hz) / sr

        clock_p = self._sh_clock_phase
        osc_p = self._beep_osc_phase
        env_v = self._beep_env
        env_att = self._beep_attack_phase
        pitch = self._current_beep_pitch

        beeps = np.zeros((frames, 1), dtype=np.float32)
        for i in range(frames):
            clock_p += clock_step
            if clock_p >= 1.0:
                clock_p -= 1.0
                pitch = float(random.choice(self.PITCHES))
                osc_p = 0.0  # phase reset for click-free start
                env_v = 1.0
                env_att = 0

            if env_att < attack_frames:
                att_gain = env_att / float(attack_frames)
                env_att += 1
            else:
                att_gain = 1.0

            osc_p += 2.0 * math.pi * pitch / sr
            if osc_p > 2.0 * math.pi:
                osc_p -= 2.0 * math.pi

            if sm_y >= 0.5:
                wave = (math.sin(osc_p) + y_harm * (
                    0.45 * math.sin(2.0 * osc_p) + 0.30 * math.sin(3.0 * osc_p)
                    + 0.20 * math.sin(4.0 * osc_p) + 0.15 * math.sin(5.0 * osc_p)))
            else:
                wave = math.sin(osc_p) + y_warm * 0.38 * math.sin(0.5 * osc_p)

            beeps[i, 0] = wave * gain_eq * env_v * att_gain
            env_v *= env_decay

        self._sh_clock_phase = clock_p
        self._beep_osc_phase = osc_p
        self._beep_env = env_v
        self._beep_attack_phase = env_att
        self._current_beep_pitch = pitch

        return bed + np.repeat(beeps, self.channels, axis=1) * 0.45


# ==============================================================================
# DANCE STYLE ANALYSIS
# ==============================================================================

class DanceStyleAnalyzer:
    """Classifies general movement quality from a rolling window of pose landmarks."""

    def __init__(self, window_size: int = STYLE_WINDOW_SIZE,
                 hold_frames: int = STYLE_HOLD_FRAMES):
        self.history = deque(maxlen=window_size)
        self.hold_frames = hold_frames
        self.current_style = "Idle / Still"
        self._candidate_style = "Idle / Still"
        self._candidate_count = 0

    def update(self, landmarks) -> str:
        if landmarks is None:
            self.history.clear()
            self.current_style = self._candidate_style = "Idle / Still"
            self._candidate_count = 0
            return self.current_style

        self.history.append([(lm.x, lm.y) for lm in landmarks])
        if len(self.history) < 10:
            return self.current_style

        # 1. Speed (wrists, hips, ankles)
        key_indices = [15, 16, 23, 24, 27, 28]
        speeds = []
        for t in range(1, len(self.history)):
            cur, prev = self.history[t], self.history[t - 1]
            speeds.append(sum(
                math.hypot(cur[i][0] - prev[i][0], cur[i][1] - prev[i][1])
                for i in key_indices
            ) / len(key_indices))
        avg_speed = sum(speeds) / len(speeds)

        # 2. Sharpness (peak speed relative to average)
        sharpness = max(speeds) / (avg_speed + 1e-6)

        # 3. Arm extension (wrist distance from torso center / torso height)
        latest = self.history[-1]
        torso_x = (latest[11][0] + latest[12][0] + latest[23][0] + latest[24][0]) / 4.0
        torso_y = (latest[11][1] + latest[12][1] + latest[23][1] + latest[24][1]) / 4.0
        torso_h = math.hypot(latest[11][0] - latest[23][0],
                             latest[11][1] - latest[23][1]) + 1e-6
        arm_span = (
            math.hypot(latest[15][0] - torso_x, latest[15][1] - torso_y)
            + math.hypot(latest[16][0] - torso_x, latest[16][1] - torso_y)
        ) / 2.0 / torso_h

        # 4. Vertical bounce (range of hip midpoint across the window)
        hip_ys = [(f[23][1] + f[24][1]) / 2.0 for f in self.history]
        hip_bounce = max(hip_ys) - min(hip_ys)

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

        # Debounce so labels and audio modes stay steady
        if detected == self._candidate_style:
            self._candidate_count += 1
            if self._candidate_count >= self.hold_frames:
                self.current_style = detected
        else:
            self._candidate_style = detected
            self._candidate_count = 1
        return self.current_style


# ==============================================================================
# CAMERA TRACKING
# ==============================================================================

def ensure_model() -> None:
    if os.path.isfile(MODEL_PATH):
        return
    print(f"Downloading pose model to {MODEL_PATH} ...")
    urllib.request.urlretrieve(MODEL_URL, MODEL_PATH)
    print("Done.")


def remap(value: float, lo: float, hi: float) -> float:
    """Stretch [lo, hi] to [0, 1] and clamp."""
    return max(0.0, min(1.0, (value - lo) / (hi - lo)))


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
        self._rect = None  # smoothed (x0, y0, x1, y1), mirrored 0..1

    def toggle_y_source(self) -> str:
        i = Y_SOURCES.index(self.y_source)
        self.y_source = Y_SOURCES[(i + 1) % len(Y_SOURCES)]
        return self.y_source

    @staticmethod
    def _compute_rect(landmarks):
        pts = [lm for lm in landmarks
               if lm.visibility is None or lm.visibility >= MIN_VISIBILITY]
        if len(pts) < MIN_LANDMARKS:
            return None
        xs = [1.0 - lm.x for lm in pts]  # mirrored
        ys = [lm.y for lm in pts]
        return (
            max(0.0, min(xs) - BOX_PADDING),
            max(0.0, min(ys) - BOX_PADDING),
            min(1.0, max(xs) + BOX_PADDING),
            min(1.0, max(ys) + BOX_PADDING),
        )

    def read(self):
        """
        Returns (frame, box, landmarks):
          frame     = mirrored BGR image (None if the camera failed)
          box       = None, or dict with rect (x0,y0,x1,y1), norm_x, norm_y (0..1)
          landmarks = the 33 pose landmarks, or None
        """
        ok, frame = self.cap.read()
        if not ok:
            return None, None, None

        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)

        # VIDEO-mode timestamps must strictly increase.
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
            self._rect = tuple(a * old + (1 - a) * new for old, new in zip(self._rect, rect))

        x0, y0, x1, y1 = self._rect
        norm_x = remap((x0 + x1) / 2, *X_RANGE)
        if self.y_source == "size":
            norm_y = remap(y1 - y0, *SIZE_RANGE)  # bigger box = closer = higher
        else:
            norm_y = remap(1.0 - (y0 + y1) / 2, *Y_RANGE)  # flip so up = high

        return display, {"rect": self._rect, "norm_x": norm_x, "norm_y": norm_y}, landmarks

    def close(self) -> None:
        self.cap.release()
        self.landmarker.close()


# ==============================================================================
# DRAWING
# ==============================================================================

def _text(frame, msg, pos, scale, color, thick=2):
    cv2.putText(frame, msg, pos, cv2.FONT_HERSHEY_SIMPLEX, scale, color, thick)


def draw_skeleton(frame, landmarks) -> None:
    if landmarks is None:
        return
    h, w = frame.shape[:2]
    for lm in landmarks:
        if lm.visibility is not None and lm.visibility < MIN_VISIBILITY:
            continue
        cv2.circle(frame, (int((1.0 - lm.x) * w), int(lm.y * h)), 3, (0, 255, 255), -1)


def draw_overlay(frame, box, mode, y_source, dance_style, auto_dance_mode) -> None:
    h, w = frame.shape[:2]

    if box is None:
        _text(frame, "No person detected (holding last value)", (10, 30), 0.6, (0, 0, 255))
    else:
        x0, y0, x1, y1 = box["rect"]
        p0 = (int(x0 * w), int(y0 * h))
        p1 = (int(x1 * w), int(y1 * h))
        center = ((p0[0] + p1[0]) // 2, (p0[1] + p1[1]) // 2)
        cv2.rectangle(frame, p0, p1, (0, 255, 0), 2)
        cv2.circle(frame, center, 8, (0, 255, 0), -1)
        _text(frame, f"person ({dance_style})", (p0[0], max(15, p0[1] - 8)), 0.55, (0, 255, 0))
        _text(frame, f"X={box['norm_x']:.2f}  Y={box['norm_y']:.2f}  (Y from {y_source})",
              (10, 30), 0.7, (0, 255, 0))

    auto_tag = "ON" if auto_dance_mode else "OFF"
    _text(frame, f"Style: {dance_style}  [Auto-Mode: {auto_tag}]", (10, 60), 0.65, (255, 220, 0))
    _text(frame,
          f"Mode {mode}   [M] mode  [B] Y source  [D] auto-dance  [S] skeleton  [Q] quit",
          (10, h - 15), 0.5, (255, 255, 255), 1)


# ==============================================================================
# MAIN
# ==============================================================================

def main() -> None:
    parser = argparse.ArgumentParser(
        description="Camera-controlled dual-mode soundscape with dance-style detection")
    parser.add_argument("--audio", type=str, default=None, help="Path to audio file")
    parser.add_argument("--mode", type=int, default=1, choices=[1, 2], help="Initial mode")
    parser.add_argument("--camera", type=int, default=0, help="Camera index")
    parser.add_argument("--auto-dance", action="store_true",
                        help="Switch sound modes automatically from detected dance style")
    args = parser.parse_args()

    engine = AudioEngine(args.audio)
    engine.set_mode(args.mode)
    engine.start()

    tracker = None
    try:
        tracker = PersonTracker(args.camera)
        style_analyzer = DanceStyleAnalyzer()
        show_skeleton = False
        auto_dance_mode = args.auto_dance
        last_auto_mode = args.mode

        while True:
            frame, box, landmarks = tracker.read()
            if frame is None:
                print("Camera frame failed, stopping.")
                break

            dance_style = style_analyzer.update(landmarks)

            if auto_dance_mode and box is not None:
                # Sharp/percussive/groove -> Mode 2, everything else -> Mode 1
                target = 2 if dance_style in ("Sharp / Percussive", "Groove / Bounce") else 1
                if target != last_auto_mode:  # only act on style changes, so manual [M] sticks
                    engine.set_mode(target)
                    last_auto_mode = target

            # If the person is lost we simply don't update, so the sound holds.
            if box is not None:
                engine.update_filter(box["norm_y"], box["norm_x"])

            if show_skeleton:
                draw_skeleton(frame, landmarks)
            draw_overlay(frame, box, engine.active_mode, tracker.y_source,
                         dance_style, auto_dance_mode)
            cv2.imshow("Gesture of Sound", frame)

            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):
                break
            elif key == ord("m"):
                engine.toggle_mode()
            elif key == ord("b"):
                tracker.toggle_y_source()
            elif key == ord("d"):
                auto_dance_mode = not auto_dance_mode
            elif key == ord("s"):
                show_skeleton = not show_skeleton
    finally:
        if tracker is not None:
            tracker.close()
        engine.stop()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
