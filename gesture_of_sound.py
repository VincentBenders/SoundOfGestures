"""
Gesture of Sound: camera-controlled seven-mode soundscape (single file)

A webcam tracks one person with MediaPipe Pose. Their position in the frame
drives a looping audio file in real time, and their dance style can switch
the sound mode automatically.

Camera -> sound mapping (X = left/right, Y = size/closeness or height):
  1  Drone + Flutter   Y: low-pass cutoff (80 Hz -> 8 kHz)   X: flutter (smooth -> 15 Hz)
  2  S&H Beeps         Y: timbre (warm wood <-> sine <-> sharp)   X: beep rate (2 -> 22 Hz)
  3  Volume            Y: master volume (0 -> 100 %)
  4  Panning           X: stereo pan (L <-> R)
  5  Tape Pitch        Y: varispeed pitch + speed (-12 st -> +12 st)
  6  Pitch + Speed     Y: pitch (-12 -> +12 st)   X: speed (0.5x -> 2x), via phase vocoder
  7  Reverb            Y: dry -> hall -> cathedral

Keys: [1-7] pick mode  [M] next mode  [V] mute  [B] Y source
      [D] auto-dance   [S] skeleton   [Q]/Esc quit
"""

import argparse
from collections import deque
import math
import os
import random
import threading
import time
import urllib.request
from typing import Dict, Optional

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

# Mode number -> (name, what the camera controls)
MODE_INFO = {
    1: ("Drone + Flutter", "Y: filter  X: flutter"),
    2: ("S&H Beeps", "Y: timbre  X: beep rate"),
    3: ("Volume", "Y: volume"),
    4: ("Panning", "X: left/right pan"),
    5: ("Tape Pitch", "Y: pitch + speed"),
    6: ("Pitch + Speed", "Y: pitch  X: speed"),
    7: ("Reverb", "Y: reverb amount"),
}
NUM_MODES = len(MODE_INFO)


# ==============================================================================
# AUDIO ENGINE
# ==============================================================================

class AudioEngine:
    """Streams a looping audio file through one of seven switchable modes."""

    MODE_AMBIENT_FLUTTER = 1
    MODE_SAMPLE_AND_HOLD = 2
    MODE_VOLUME = 3
    MODE_PANNING = 4
    MODE_PITCH = 5
    MODE_PITCH_SPEED = 6
    MODE_REVERB = 7

    # Modes 1-2: filter / flutter / beeps
    MIN_LP_FREQ = 80.0
    MAX_LP_FREQ = 8000.0
    MIN_FLUTTER_RATE = 1.5
    MAX_FLUTTER_RATE = 15.0
    GAIN_BOOST_MAX = 3.2
    FILTER_ORDER = 4  # 4-pole (-24 dB/oct)
    M2_MIN_BEEP_RATE = 2.0
    M2_MAX_BEEP_RATE = 22.0
    PITCHES = np.array([
        220.00, 261.63, 293.66, 329.63, 392.00, 440.00, 523.25, 587.33,
        659.25, 783.99, 880.00, 1046.50, 1174.66, 1318.51, 1567.98, 1760.00,
    ], dtype=np.float32)

    # Mode 6: phase vocoder
    PV_FFT_SIZE = 2048  # analysis window (~42 ms @ 48 kHz)
    PV_HOP_SYNTH = 512  # 4x Hann overlap-add (constant gain 1.5)

    # Mode 7: stereo comb reverb (prime delays, all > block_size so it's vectorized)
    REVERB_DELAYS_L = (1117, 1361, 1559, 1783, 2027, 2293)
    REVERB_DELAYS_R = (1153, 1399, 1597, 1823, 2069, 2339)

    # Input smoothing for modes 1-2 (exponential moving average)
    SMOOTHING_PREV = 0.85
    SMOOTHING_NEW = 0.15

    # Time constant for the smoothed volume / pan / pitch / speed / reverb / mute
    PARAM_TAU = 0.045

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
        self._float_playhead = 0.0  # fractional playhead used by modes 5-6

        # Normalized [0..1] parameters for modes 3-7
        self.params: Dict[str, float] = {
            "volume": 1.0,  # 0 = silent, 1 = full
            "pan": 0.5,  # 0 = hard left, 0.5 = center, 1 = hard right
            "pitch": 0.5,  # 0 = -12 st, 0.5 = 0 st, 1 = +12 st
            "speed": 0.5,  # 0 = 0.5x, 0.5 = 1x, 1 = 2x (mode 6)
            "reverb": 0.0,  # 0 = dry, 1 = cathedral
        }
        self.muted = False
        self._mute_gain = 1.0
        self._current_volume_gain = 1.0
        self._current_pan = 0.5
        self._current_pitch_st = 0.0
        self._current_speed_ratio = 1.0
        self._current_reverb = 0.0

        # Modes 1-2 control state (x starts at 0 so flutter is OFF)
        self.smooth_y = 0.5
        self.smooth_x = 0.0

        # Mode 1 state
        self.current_gain = self._calc_gain(self.smooth_y)
        self._lp_sos = signal.butter(
            self.FILTER_ORDER, self._calc_cutoff(self.smooth_y),
            btype="low", fs=self.sample_rate, output="sos",
        )
        zi = signal.sosfilt_zi(self._lp_sos)
        self._lp_zi = np.repeat(zi[:, :, np.newaxis], self.channels, axis=2)  # (sections, 2, channels)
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

        # Mode 6 state (phase vocoder)
        self._pv_win = signal.windows.hann(self.PV_FFT_SIZE, sym=False).astype(np.float32)
        self._pv_omega = (2.0 * np.pi * np.arange(self.PV_FFT_SIZE // 2 + 1, dtype=np.float64)
                          / float(self.PV_FFT_SIZE))
        self._reset_pv()

        # Mode 7 state (reverb)
        self._rev_bufs_l = [np.zeros(d, dtype=np.float32) for d in self.REVERB_DELAYS_L]
        self._rev_bufs_r = [np.zeros(d, dtype=np.float32) for d in self.REVERB_DELAYS_R]
        self._rev_idx_l = [0] * len(self.REVERB_DELAYS_L)
        self._rev_idx_r = [0] * len(self.REVERB_DELAYS_R)
        self._rev_damp_sos = signal.butter(1, 4200.0, btype="low", fs=self.sample_rate, output="sos")
        self._rev_damp_zi = np.zeros((self._rev_damp_sos.shape[0], 2, 2), dtype=np.float32)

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

    # --- state resets --------------------------------------------------------
    def _reset_pv(self) -> None:
        bins = self.PV_FFT_SIZE // 2 + 1
        self._pv_prev_phase = np.zeros((bins, self.channels), dtype=np.float64)
        self._pv_prev_mag = np.zeros((bins, self.channels), dtype=np.float64)
        self._pv_sum_phase = np.zeros((bins, self.channels), dtype=np.float64)
        self._pv_avg_flux = 0.0
        self._pv_ola = np.zeros((self.PV_FFT_SIZE, self.channels), dtype=np.float32)
        self._pv_ready = np.zeros((0, self.channels), dtype=np.float32)
        self._pv_read_pos = 0.0
        self._pv_frac_accum = 0.0
        self._pv_last_ha = self.PV_HOP_SYNTH
        self._pv_initialized = False

    def _reset_reverb(self) -> None:
        for b in self._rev_bufs_l + self._rev_bufs_r:
            b.fill(0.0)
        self._rev_idx_l = [0] * len(self._rev_bufs_l)
        self._rev_idx_r = [0] * len(self._rev_bufs_r)
        self._rev_damp_zi.fill(0.0)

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

    def _approach(self, current: float, target: float, frames: int,
                  tau: Optional[float] = None, eps: float = 1e-4) -> float:
        """One-pole smoothing of `current` toward `target` over a block of `frames`."""
        tau = self.PARAM_TAU if tau is None else tau
        alpha = 1.0 - math.exp(-frames / (float(self.sample_rate) * tau))
        new = current + (target - current) * alpha
        return target if abs(target - new) < eps else new

    # --- public API ----------------------------------------------------------
    def set_mode(self, mode: int) -> None:
        if mode not in MODE_INFO:
            return
        with self._lock:
            was_float = self.active_mode in (self.MODE_PITCH, self.MODE_PITCH_SPEED)
            now_float = mode in (self.MODE_PITCH, self.MODE_PITCH_SPEED)
            if now_float and not was_float:
                self._float_playhead = float(self._playhead)
                self._reset_pv()
            elif mode == self.MODE_PITCH_SPEED and self.active_mode != self.MODE_PITCH_SPEED:
                self._reset_pv()
            elif was_float and not now_float:
                self._playhead = int(self._float_playhead) % max(1, self.total_frames)
            if mode == self.MODE_REVERB and self.active_mode != self.MODE_REVERB:
                self._reset_reverb()
            self.active_mode = mode

    def toggle_mode(self) -> int:
        """Cycle 1 -> 2 -> ... -> 7 -> 1."""
        new = (self.active_mode % NUM_MODES) + 1
        self.set_mode(new)
        return new

    def set_params(self, updates: Dict[str, float]) -> None:
        """Thread-safe update of named [0..1] parameters (volume/pan/pitch/speed/reverb)."""
        with self._lock:
            for key, val in updates.items():
                if key in self.params:
                    self.params[key] = self._clamp(val)

    def toggle_mute(self) -> bool:
        """Smoothly mute/unmute in every mode."""
        with self._lock:
            self.muted = not self.muted
            return self.muted

    def update_filter(self, norm_y: float, norm_x: float = 0.0) -> None:
        """Modes 1-2: thread-safe update from normalized coordinates, with smoothing."""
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

    def apply_control(self, norm_y: float, norm_x: float) -> None:
        """Route camera X/Y (both 0..1) to whatever the active mode listens to."""
        mode = self.active_mode
        if mode in (self.MODE_AMBIENT_FLUTTER, self.MODE_SAMPLE_AND_HOLD):
            self.update_filter(norm_y, norm_x)
        elif mode == self.MODE_VOLUME:
            self.set_params({"volume": norm_y})
        elif mode == self.MODE_PANNING:
            self.set_params({"pan": norm_x})
        elif mode == self.MODE_PITCH:
            self.set_params({"pitch": norm_y})
        elif mode == self.MODE_PITCH_SPEED:
            self.set_params({"pitch": norm_y, "speed": norm_x})
        else:  # MODE_REVERB
            self.set_params({"reverb": norm_y})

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
            mode = self.active_mode
            if mode == self.MODE_PITCH:
                out = self._render_pitch(frames)
            elif mode == self.MODE_PITCH_SPEED:
                out = self._render_pitch_speed(frames)
            else:
                chunk = self._read_loop(frames)
                if mode == self.MODE_AMBIENT_FLUTTER:
                    out = self._render_flutter(chunk, frames)
                elif mode == self.MODE_SAMPLE_AND_HOLD:
                    out = self._render_beeps(chunk, frames)
                elif mode == self.MODE_VOLUME:
                    out = self._render_volume(chunk, frames)
                elif mode == self.MODE_PANNING:
                    out = self._render_pan(chunk, frames)
                else:
                    out = self._render_reverb(chunk, frames)

            # Global mute (smooth, so there are no clicks), applied in every mode
            start = self._mute_gain
            end = self._approach(start, 0.0 if self.muted else 1.0, frames)
            self._mute_gain = end
            if start != 1.0 or end != 1.0:
                out = out * np.linspace(start, end, frames, dtype=np.float32)[:, np.newaxis]
        outdata[:] = out

    # Mode 1 ------------------------------------------------------------------
    def _render_flutter(self, chunk: np.ndarray, frames: int) -> np.ndarray:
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

    # Mode 2 ------------------------------------------------------------------
    def _render_beeps(self, chunk: np.ndarray, frames: int) -> np.ndarray:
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

    # Mode 3 ------------------------------------------------------------------
    def _render_volume(self, chunk: np.ndarray, frames: int) -> np.ndarray:
        start = self._current_volume_gain
        end = self._approach(start, self.params["volume"] ** 2.0, frames)
        self._current_volume_gain = end
        return chunk * np.linspace(start, end, frames, dtype=np.float32)[:, np.newaxis]

    # Mode 4 ------------------------------------------------------------------
    def _render_pan(self, chunk: np.ndarray, frames: int) -> np.ndarray:
        out = chunk.copy()
        if self.channels >= 2:
            start = self._current_pan
            end = self._approach(start, self.params["pan"], frames)
            self._current_pan = end
            ramp = np.linspace(start, end, frames, dtype=np.float32)
            out[:, 0] *= np.sqrt(np.clip(2.0 * (1.0 - ramp), 0.0, 1.0))
            out[:, 1] *= np.sqrt(np.clip(2.0 * ramp, 0.0, 1.0))
        return out

    # Mode 5 ------------------------------------------------------------------
    def _render_pitch(self, frames: int) -> np.ndarray:
        """Varispeed tape: pitch and speed change together (-12..+12 semitones)."""
        target_st = (self.params["pitch"] - 0.5) * 24.0
        start_st = self._current_pitch_st
        end_st = self._approach(start_st, target_st, frames, eps=1e-3)
        self._current_pitch_st = end_st

        st_ramp = np.linspace(start_st, end_st, frames, dtype=np.float64)
        ratios = np.power(2.0, st_ramp / 12.0)
        offsets = np.cumsum(ratios) - ratios[0]
        positions = (self._float_playhead + offsets) % float(self.total_frames)
        self._float_playhead = float((self._float_playhead + np.sum(ratios)) % float(self.total_frames))
        self._playhead = int(self._float_playhead) % self.total_frames

        # Vectorized linear interpolation with seamless loop wrap
        idx0 = np.floor(positions).astype(np.int64) % self.total_frames
        idx1 = (idx0 + 1) % self.total_frames
        frac = (positions - np.floor(positions)).astype(np.float32)[:, np.newaxis]
        return self.audio_data[idx0] * (1.0 - frac) + self.audio_data[idx1] * frac

    # Mode 6 ------------------------------------------------------------------
    def _render_pitch_speed(self, frames: int) -> np.ndarray:
        """
        Independent pitch (Y) + speed (X).
        1. A streaming phase vocoder time-stretches by (speed / pitch_ratio) at the original pitch.
        2. A resampler reads the vocoder output at pitch_ratio -> exact target pitch and speed.
        """
        target_st = (self.params["pitch"] - 0.5) * 24.0
        target_speed = 2.0 ** ((self.params["speed"] - 0.5) * 2.0)  # 0.5x .. 1x .. 2x

        end_st = self._approach(self._current_pitch_st, target_st, frames, eps=1e-3)
        self._current_pitch_st = end_st
        end_speed = self._approach(self._current_speed_ratio, target_speed, frames, eps=1e-3)
        self._current_speed_ratio = end_speed

        pitch_ratio = 2.0 ** (end_st / 12.0)
        N = self.PV_FFT_SIZE
        Hs = self.PV_HOP_SYNTH
        Ha = Hs * (end_speed / pitch_ratio)
        tot = self.total_frames

        # Produce enough vocoder frames to resample `frames` samples at `pitch_ratio`
        needed = int(math.ceil(self._pv_read_pos + frames * pitch_ratio)) + 2
        produced = []
        have = len(self._pv_ready)
        cur_idx = int(self._float_playhead) % tot
        # Anti-aliasing cutoff bin when pitching up (prevents HF foldback noise)
        nyq_bin = int((N // 2) / pitch_ratio * 0.90) if pitch_ratio > 1.0 else (N // 2 + 1)

        while have < needed:
            idx = (cur_idx + np.arange(N)) % tot
            spec = np.fft.rfft(self.audio_data[idx] * self._pv_win[:, np.newaxis], axis=0)
            mag = np.abs(spec)
            phase = np.angle(spec)
            if nyq_bin < len(mag):
                mag[nyq_bin:] = 0.0

            if not self._pv_initialized:
                self._pv_sum_phase = phase.copy()
                self._pv_prev_phase = phase
                self._pv_prev_mag = mag
                self._pv_avg_flux = 0.0
                self._pv_initialized = True
            else:
                # Transient detection: keep sharp attacks crisp instead of smearing them
                flux = float(np.sum(np.maximum(0.0, mag - self._pv_prev_mag)))
                self._pv_avg_flux = 0.90 * self._pv_avg_flux + 0.10 * flux
                is_transient = (self._pv_avg_flux > 1e-6) and (flux > 2.2 * self._pv_avg_flux)

                if is_transient:
                    self._pv_sum_phase = phase.copy()
                else:
                    # Identity phase locking (Laroche & Dolson): lock bins to spectral peaks
                    actual_ha = float(max(1, self._pv_last_ha))
                    dphi = phase - self._pv_prev_phase - self._pv_omega[:, np.newaxis] * actual_ha
                    dphi = dphi - 2.0 * np.pi * np.round(dphi / (2.0 * np.pi))
                    true_freq = self._pv_omega[:, np.newaxis] + dphi / actual_ha

                    m_mono = np.mean(mag, axis=1)
                    peaks = np.zeros(len(m_mono), dtype=bool)
                    peaks[1:-1] = (m_mono[1:-1] >= m_mono[:-2]) & (m_mono[1:-1] >= m_mono[2:])
                    peak_idx = np.flatnonzero(peaks)
                    if len(peak_idx) > 0:
                        self._pv_sum_phase[peak_idx] += true_freq[peak_idx] * Hs
                        rot = self._pv_sum_phase[peak_idx] - phase[peak_idx]
                        bins = np.arange(len(m_mono))
                        pos_p = np.clip(np.searchsorted(peak_idx, bins), 0, len(peak_idx) - 1)
                        prev_p = np.clip(pos_p - 1, 0, len(peak_idx) - 1)
                        choose_prev = np.abs(bins - peak_idx[prev_p]) < np.abs(bins - peak_idx[pos_p])
                        nearest = np.where(choose_prev, prev_p, pos_p)
                        self._pv_sum_phase = phase + rot[nearest]
                    else:
                        self._pv_sum_phase += true_freq * Hs

                self._pv_prev_phase = phase
                self._pv_prev_mag = mag

            synth = np.fft.irfft(mag * np.exp(1j * self._pv_sum_phase), n=N, axis=0).astype(np.float32)
            self._pv_ola += (synth * self._pv_win[:, np.newaxis]) / 1.5
            produced.append(self._pv_ola[:Hs].copy())
            self._pv_ola[:-Hs] = self._pv_ola[Hs:]
            self._pv_ola[-Hs:] = 0.0
            have += Hs

            # Integer analysis hop with a fractional accumulator -> no phase jitter
            step_f = Ha + self._pv_frac_accum
            ha_int = max(1, int(round(step_f)))
            self._pv_frac_accum = step_f - ha_int
            self._pv_last_ha = ha_int
            cur_idx = (cur_idx + ha_int) % tot

        self._float_playhead = float(cur_idx)
        if produced:
            self._pv_ready = np.vstack(([self._pv_ready] if len(self._pv_ready) else []) + produced)

        # Linearly resample `frames` samples from the vocoder buffer at `pitch_ratio`
        pos = self._pv_read_pos + np.arange(frames, dtype=np.float64) * pitch_ratio
        i0 = np.floor(pos).astype(np.int64)
        fr = (pos - i0).astype(np.float32)[:, np.newaxis]
        out = self._pv_ready[i0] * (1.0 - fr) + self._pv_ready[i0 + 1] * fr

        # Advance the read pointer and discard consumed samples
        self._pv_read_pos += frames * pitch_ratio
        drop = int(self._pv_read_pos)
        if drop > 0:
            self._pv_ready = self._pv_ready[drop:]
            self._pv_read_pos -= drop

        self._playhead = int(self._float_playhead) % tot
        return out

    # Mode 7 ------------------------------------------------------------------
    @staticmethod
    def _comb(buf: np.ndarray, pos: int, inp: np.ndarray, fb: float, frames: int):
        """One feedback comb filter over a block. Returns (output, new position)."""
        d = len(buf)
        if pos + frames <= d:
            out = buf[pos:pos + frames].copy()
            buf[pos:pos + frames] = inp + out * fb
        else:
            n1 = d - pos
            out = np.concatenate((buf[pos:], buf[:frames - n1]))
            new = inp + out * fb
            buf[pos:] = new[:n1]
            buf[:frames - n1] = new[n1:]
        return out, (pos + frames) % d

    def _render_reverb(self, chunk: np.ndarray, frames: int) -> np.ndarray:
        """6-comb stereo reverb: dry -> room -> cathedral."""
        start = self._current_reverb
        end = self._approach(start, self.params["reverb"], frames, tau=0.05)
        self._current_reverb = end

        fb = 0.38 + (end ** 0.75) * 0.48  # feedback: small room -> huge cathedral
        in_l = chunk[:, 0]
        in_r = chunk[:, 1] if self.channels > 1 else in_l

        wet_l = np.zeros(frames, dtype=np.float32)
        wet_r = np.zeros(frames, dtype=np.float32)
        for c in range(len(self._rev_bufs_l)):
            out_l, self._rev_idx_l[c] = self._comb(self._rev_bufs_l[c], self._rev_idx_l[c], in_l, fb, frames)
            out_r, self._rev_idx_r[c] = self._comb(self._rev_bufs_r[c], self._rev_idx_r[c], in_r, fb, frames)
            wet_l += out_l
            wet_r += out_r

        # Normalize, cross-diffuse the channels, and damp the highs
        scale = 1.0 / 3.8
        wet = np.stack([(0.82 * wet_l + 0.18 * wet_r) * scale,
                        (0.82 * wet_r + 0.18 * wet_l) * scale], axis=1)
        wet, self._rev_damp_zi = signal.sosfilt(self._rev_damp_sos, wet, axis=0, zi=self._rev_damp_zi)

        wet_ramp = np.linspace(start, end, frames, dtype=np.float32)[:, np.newaxis] * 0.78
        dry_ramp = 1.0 - wet_ramp * 0.55
        wet = wet[:, :1] if self.channels == 1 else wet
        return np.clip(chunk * dry_ramp + wet * wet_ramp, -1.0, 1.0)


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


def draw_overlay(frame, box, mode, muted, y_source, dance_style, auto_dance_mode) -> None:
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

    name, controls = MODE_INFO[mode]
    auto_tag = "ON" if auto_dance_mode else "OFF"
    _text(frame, f"Mode {mode}: {name}  ({controls})", (10, 60), 0.65, (255, 220, 0))
    _text(frame, f"Style: {dance_style}  [Auto-Mode: {auto_tag}]", (10, 88), 0.55, (255, 220, 0), 1)
    if muted:
        _text(frame, "MUTED", (w - 110, 30), 0.8, (0, 0, 255))

    _text(frame, "[1-7] mode  [M] next  [V] mute  [B] Y source", (10, h - 38), 0.5, (255, 255, 255), 1)
    _text(frame, "[D] auto-dance  [S] skeleton  [Q] quit", (10, h - 15), 0.5, (255, 255, 255), 1)


# ==============================================================================
# MAIN
# ==============================================================================

def main() -> None:
    parser = argparse.ArgumentParser(
        description="Camera-controlled seven-mode soundscape with dance-style detection")
    parser.add_argument("--audio", type=str, default=None, help="Path to audio file")
    parser.add_argument("--mode", type=int, default=1, choices=range(1, NUM_MODES + 1),
                        metavar=f"{{1..{NUM_MODES}}}", help="Initial mode (1-7)")
    parser.add_argument("--camera", type=int, default=0, help="Camera index")
    parser.add_argument("--auto-dance", action="store_true",
                        help="Switch between modes 1 and 2 automatically from detected dance style")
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
                if target != last_auto_mode:  # only act on style changes, so manual picks stick
                    engine.set_mode(target)
                    last_auto_mode = target

            # If the person is lost we simply don't update, so the sound holds.
            if box is not None:
                engine.apply_control(box["norm_y"], box["norm_x"])

            if show_skeleton:
                draw_skeleton(frame, landmarks)
            draw_overlay(frame, box, engine.active_mode, engine.muted, tracker.y_source,
                         dance_style, auto_dance_mode)
            cv2.imshow("Gesture of Sound", frame)

            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):
                break
            elif ord("1") <= key <= ord(str(NUM_MODES)):
                engine.set_mode(key - ord("0"))
            elif key == ord("m"):
                engine.toggle_mode()
            elif key == ord("v"):
                engine.toggle_mute()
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