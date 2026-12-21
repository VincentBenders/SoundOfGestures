"""
Interactive Multi-Person Ambient Stem Mixer Prototype (stemmixer_audio_gui.py)
========================================================================

Self-contained 2D room GUI & real-time audio engine for testing multi-person
zone-based stem control before plugging in MediaPipe pose tracking.

Architecture (cleanly decoupled for MediaPipe drop-in):
  1. ZoneStemEngine & update_people(people_dict)
     - Pure Python + NumPy + SciPy + sounddevice + soundfile (no pygame dependency).
     - Uses the exact normalized feature names from pose_tracker.py:
         people_dict = {
             pid: {
                 "norm_x": 0..1,        # Left <-> Right position (zone & pan)
                 "wrist_height": 0..1,  # Hand height (stem volume / swell)
                 "arm_span": 0..1,      # Arm openness (Low-Pass 150-8000 Hz)
                 "speed": 0..1,         # Movement speed (brightness & shimmer)
             },
             ...
         }
  2. RoomGUI (Pygame)
     - Visualizes the 2D room, 3 zones (A/B/C), person dots, tether aura,
       mode toggle (Fixed Zones vs Dynamic Zones), and bottom debug telemetry bar.

Controls:
  - Left-click empty space : Spawn person (up to 3: P1, P2, P3)
  - Left-drag person       : Walk (norm_x), raise/lower hands (wrist_height), speed
  - Mouse wheel / +/- key  : Arm span of hovered/selected person (Low-Pass 150-8000 Hz)
  - Right-click person     : Remove person
  - Tab / M                : Toggle FIXED vs TETHERED zone mode
  - R                      : Reset room
  - V                      : Mute / Unmute
  - Esc / Q                : Quit
"""

from __future__ import annotations

import math
import os
import threading
import time
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import scipy.signal as signal
import sounddevice as sd
import soundfile as sf


# ==============================================================================
# CONSTANTS & CONFIGURATION
# ==============================================================================

SAMPLE_RATE = 44100
BLOCK_SIZE = 256


def _select_low_latency_output(fallback_sr: int = SAMPLE_RATE) -> Tuple[Optional[int], int]:
    """
    Prefer Windows WASAPI default output at its native sample rate (~15-25 ms latency)
    instead of Windows MME (~200 ms). Safely falls back to system default on other OSes.
    """
    try:
        for api in sd.query_hostapis():
            if "WASAPI" in api.get("name", "") and api.get("default_output_device", -1) >= 0:
                dev_idx = int(api["default_output_device"])
                dev_info = sd.query_devices(dev_idx)
                native_sr = int(round(dev_info.get("default_samplerate", fallback_sr)))
                return (dev_idx, native_sr)
    except Exception:
        pass
    return (None, fallback_sr)

MIN_CUTOFF_HZ = 150.0
MAX_CUTOFF_HZ = 8000.0

ZONE_CENTERS = (0.17, 0.50, 0.83)
ZONE_SIGMA = 0.18
STEM_LABELS = ("A", "B", "C")
ZONE_NAMES = ("LEFT", "MIDDLE", "RIGHT")

# Exponential moving average smoothing for incoming coordinates
SMOOTH_PREV = 0.85
SMOOTH_NEW = 0.15

# Mode identifiers
MODE_FIXED = "FIXED"
MODE_DYNAMIC = "DYNAMIC"
MODE_TETHERED = MODE_DYNAMIC  # Backwards-compatible alias

# Global active engine reference for module-level update_people() convenience
_ACTIVE_ENGINE: Optional["ZoneStemEngine"] = None


def _clamp(val: float, lo: float = 0.0, hi: float = 1.0) -> float:
    return lo if val < lo else (hi if val > hi else val)


def _scale_to_cutoff_hz(scale: float) -> float:
    """Logarithmic mapping: 0.0 -> 150 Hz, 1.0 -> 8000 Hz (controlled strictly by arm_span)."""
    s = _clamp(scale)
    return MIN_CUTOFF_HZ * ((MAX_CUTOFF_HZ / MIN_CUTOFF_HZ) ** s)


def _zone_for_x(x: float) -> int:
    """Map normalized x (0..1) to discrete zone index 0 (Left), 1 (Mid), 2 (Right)."""
    if x < 1.0 / 3.0:
        return 0
    if x < 2.0 / 3.0:
        return 1
    return 2


# ==============================================================================
# AUDIO STEM LOADING & AMBIENT SYNTH FALLBACK
# ==============================================================================


def _quantize_freq(freq_hz: float, duration_s: float) -> float:
    """Quantize frequency to an exact integer number of cycles over duration_s for clickless looping."""
    cycles = max(1, int(round(freq_hz * duration_s)))
    return cycles / duration_s


def _synthesize_fallback_stems(sr: int = SAMPLE_RATE, duration_s: float = 12.0) -> List[Tuple[str, np.ndarray]]:
    """
    Generate 3 harmonious, click-free looping stereo ambient stems in memory:
      - Stem A: Low Drone in C2 (warm bass harmonics + slow breathing motion)
      - Stem B: Mid Pad in G3 (lush Cmaj9 chordal pad + gentle stereo chorus)
      - Stem C: High Shimmer in E4 (airy upper harmonics + subtle crystalline shimmer)
    Every oscillator and LFO completes an integer number of cycles over duration_s,
    guaranteeing zero phase discontinuity at the loop boundary.
    """
    n = int(round(sr * duration_s))
    t = np.arange(n, dtype=np.float64) / sr
    two_pi = 2.0 * math.pi

    def osc(freq: float, phase: float = 0.0) -> np.ndarray:
        q = _quantize_freq(freq, duration_s)
        return np.sin(two_pi * q * t + phase)

    def lfo(freq: float, lo: float, hi: float, phase: float = 0.0) -> np.ndarray:
        q = _quantize_freq(freq, duration_s)
        return lo + (hi - lo) * (0.5 + 0.5 * np.sin(two_pi * q * t + phase))

    # --- Stem A: Low Drone (C2 = 65.41 Hz) ---
    # Includes rich upper harmonics (up to ~1.5 kHz) so the 150-8000 Hz LPF sweep is vivid.
    a_l = (
        0.48 * osc(65.41, 0.0)
        + 0.24 * osc(130.81, 0.3)
        + 0.14 * osc(196.00, 0.7)
        + 0.09 * osc(261.63, 1.1)
        + 0.06 * osc(392.00, 0.2)
        + 0.04 * osc(523.25, 0.9)
        + 0.025 * osc(783.99, 1.5)
    )
    a_r = (
        0.48 * osc(65.41, 0.15)
        + 0.24 * osc(130.81, 0.55)
        + 0.14 * osc(196.00, 1.05)
        + 0.09 * osc(261.63, 1.45)
        + 0.06 * osc(392.00, 0.65)
        + 0.04 * osc(523.25, 1.25)
        + 0.025 * osc(783.99, 1.95)
    )
    a_env_l = lfo(1.0 / 6.0, 0.78, 1.0, 0.0)
    a_env_r = lfo(1.0 / 6.0, 0.78, 1.0, 0.9)
    stem_a = np.stack([a_l * a_env_l, a_r * a_env_r], axis=1)
    stem_a = (stem_a / (np.max(np.abs(stem_a)) + 1e-9) * 0.62).astype(np.float32)

    # --- Stem B: Mid Pad (G3 = 196.00 Hz, lush G3 + B3 + D4 + C4 warmth) ---
    b_l = (
        0.34 * osc(196.00, 0.0)
        + 0.24 * osc(246.94, 0.4)
        + 0.22 * osc(293.66, 0.9)
        + 0.14 * osc(392.00, 1.3)
        + 0.10 * osc(493.88, 0.5)
        + 0.07 * osc(587.33, 1.7)
        + 0.045 * osc(783.99, 0.8)
        + 0.03 * osc(1174.66, 1.2)
    )
    b_r = (
        0.34 * osc(196.00, 0.5)
        + 0.24 * osc(246.94, 1.1)
        + 0.22 * osc(293.66, 1.6)
        + 0.14 * osc(392.00, 2.0)
        + 0.10 * osc(493.88, 1.3)
        + 0.07 * osc(587.33, 2.3)
        + 0.045 * osc(783.99, 1.5)
        + 0.03 * osc(1174.66, 2.1)
    )
    b_env_l = lfo(1.0 / 4.0, 0.72, 1.0, 0.2) * lfo(1.0 / 12.0, 0.85, 1.0, 0.0)
    b_env_r = lfo(1.0 / 4.0, 0.72, 1.0, 1.5) * lfo(1.0 / 12.0, 0.85, 1.0, 1.1)
    stem_b = np.stack([b_l * b_env_l, b_r * b_env_r], axis=1)
    stem_b = (stem_b / (np.max(np.abs(stem_b)) + 1e-9) * 0.56).astype(np.float32)

    # --- Stem C: High Shimmer (E4 = 329.63 Hz + crystalline overtones) ---
    c_l = (
        0.30 * osc(329.63, 0.0)
        + 0.24 * osc(493.88, 0.7)
        + 0.20 * osc(659.25, 1.2)
        + 0.14 * osc(783.99, 0.3)
        + 0.10 * osc(987.77, 1.9)
        + 0.07 * osc(1318.51, 0.8)
        + 0.05 * osc(1975.53, 1.4)
        + 0.035 * osc(2637.02, 2.1)
    )
    c_r = (
        0.30 * osc(329.63, 0.8)
        + 0.24 * osc(493.88, 1.4)
        + 0.20 * osc(659.25, 2.1)
        + 0.14 * osc(783.99, 1.1)
        + 0.10 * osc(987.77, 2.7)
        + 0.07 * osc(1318.51, 1.6)
        + 0.05 * osc(1975.53, 2.3)
        + 0.035 * osc(2637.02, 0.4)
    )
    c_shimmer_l = lfo(1.0 / 3.0, 0.68, 1.0, 0.0) * lfo(1.0 / 2.0, 0.85, 1.0, 0.4)
    c_shimmer_r = lfo(1.0 / 3.0, 0.68, 1.0, 1.8) * lfo(1.0 / 2.0, 0.85, 1.0, 2.0)
    stem_c = np.stack([c_l * c_shimmer_l, c_r * c_shimmer_r], axis=1)
    stem_c = (stem_c / (np.max(np.abs(stem_c)) + 1e-9) * 0.50).astype(np.float32)

    return [
        ("Low Drone (C2)", stem_a),
        ("Mid Pad (G3)", stem_b),
        ("High Shimmer (E4)", stem_c),
    ]


def _make_seamless_loop(data: np.ndarray, sr: int, fade_ms: float = 20.0) -> np.ndarray:
    """Apply a short equal-power loop-boundary crossfade so arbitrary WAVs loop without clicks."""
    fade_samples = int(sr * fade_ms / 1000.0)
    if len(data) <= fade_samples * 3 or fade_samples < 8:
        return data
    tail = data[-fade_samples:]
    head = data[:fade_samples]
    t = np.linspace(0.0, 0.5 * math.pi, fade_samples, dtype=np.float32)[:, None]
    blended = head * np.sin(t) + tail * np.cos(t)
    out = data[:-fade_samples].copy()
    out[:fade_samples] = blended
    return out


def load_stems(root_dir: str, target_sr: int = SAMPLE_RATE) -> Tuple[List[str], List[np.ndarray], int, str]:
    """
    Auto-load up to 3 .wav files, prioritizing `audio/Stems_WaterSigns/` first, then
    workspace `root_dir`. Resamples to target_sr and creates clickless synced stereo loops.
    Any missing slots (up to 3) are filled with synthesized ambient stems.
    Returns (names, stereo_buffers, num_wavs_loaded, source_label).
    """
    wav_files: List[str] = []
    source_label = "Synth Fallback (C2 / G3 / E4)"

    watersigns_dir = os.path.join(root_dir, "audio", "Stems_WaterSigns")
    search_dirs = [(watersigns_dir, "Stems_WaterSigns"), (root_dir, "Workspace Root")]

    for folder, label in search_dirs:
        if os.path.isdir(folder):
            found = [
                os.path.join(folder, fname)
                for fname in sorted(os.listdir(folder))
                if fname.lower().endswith(".wav") and os.path.isfile(os.path.join(folder, fname))
            ]
            if found:
                wav_files = found
                source_label = label
                break

    names: List[str] = []
    buffers: List[np.ndarray] = []
    loaded_count = 0

    for path in wav_files[:3]:
        try:
            data, sr = sf.read(path, dtype="float32", always_2d=True)
            if data.shape[0] < 64:
                continue
            # Convert to stereo
            if data.shape[1] == 1:
                data = np.repeat(data, 2, axis=1)
            elif data.shape[1] > 2:
                data = data[:, :2]

            # Match sample rate if needed
            if sr != target_sr:
                gcd = math.gcd(int(target_sr), int(sr))
                up = int(target_sr) // gcd
                down = int(sr) // gcd
                data = signal.resample_poly(data, up, down, axis=0).astype(np.float32)

            # Normalize gently if too hot or too quiet, and make loop seamless
            peak = float(np.max(np.abs(data)))
            if peak > 1e-6:
                data = (data / peak * 0.65).astype(np.float32)
            data = _make_seamless_loop(data, target_sr)

            stem_name = os.path.splitext(os.path.basename(path))[0]
            stem_name = stem_name.replace("HR_WaterSigns.", "WaterSigns ")
            names.append(stem_name)
            buffers.append(np.ascontiguousarray(data, dtype=np.float32))
            loaded_count += 1
        except Exception as exc:
            print(f"[Audio] Could not load {path}: {exc}")

    # Fill remaining slots with harmonious synthesized fallback stems
    if len(buffers) < 3:
        fallbacks = _synthesize_fallback_stems(sr=target_sr, duration_s=12.0)
        for idx in range(len(buffers), 3):
            fb_name, fb_buf = fallbacks[idx]
            names.append(fb_name)
            buffers.append(np.ascontiguousarray(fb_buf, dtype=np.float32))

    return names, buffers, loaded_count, source_label


# ==============================================================================
# REAL-TIME STEM DSP CHANNEL
# ==============================================================================


class _StemChannel:
    """Manages seamless looping, real-time 2nd-order Butterworth LPF, shimmer, and panning."""

    def __init__(self, name: str, audio: np.ndarray, sr: int = SAMPLE_RATE) -> None:
        self.name = name
        self.audio = audio
        self.length = audio.shape[0]
        self.sr = sr
        self.pos = 0

        # Current smoothed audio-thread DSP state
        self.gain = 0.0
        self.cutoff_hz = 1200.0
        self.pan = 0.5
        self.shimmer = 0.0

        # Target DSP parameters (written by control thread under lock)
        self.target_gain = 0.0
        self.target_cutoff_hz = 1200.0
        self.target_pan = 0.5
        self.target_shimmer = 0.0
        self.crossfade_rate = 0.14  # Faster for normal motion, ~0.5s when swapping stems

        # Persistent 2nd-order low-pass filter state (stereo)
        self._sos = self._compute_sos(self.cutoff_hz)
        self._zi = np.zeros((self._sos.shape[0], 2, 2), dtype=np.float64)

        # Gentle shimmer LFO phase (used when dragged quickly)
        self._shimmer_phase = 0.0

    def _compute_sos(self, cutoff_hz: float) -> np.ndarray:
        nyq = 0.5 * self.sr
        wn = _clamp(cutoff_hz / nyq, 0.002, 0.96)
        return signal.butter(2, wn, btype="low", output="sos")

    def render_block(self, frames: int) -> np.ndarray:
        """Render `frames` stereo samples with click-free looping, LPF, shimmer, and pan."""
        # 1. Seamless wrap-around read
        end = self.pos + frames
        if end <= self.length:
            block = self.audio[self.pos:end].copy()
            self.pos = 0 if end == self.length else end
        else:
            first = self.length - self.pos
            second = frames - first
            block = np.empty((frames, 2), dtype=np.float32)
            block[:first] = self.audio[self.pos:]
            block[first:] = self.audio[:second]
            self.pos = second

        # 2. Smooth parameters toward targets
        rate = self.crossfade_rate
        prev_gain = self.gain
        self.gain += (self.target_gain - self.gain) * rate
        self.pan += (self.target_pan - self.pan) * rate
        self.shimmer += (self.target_shimmer - self.shimmer) * 0.12

        # Smooth cutoff logarithmically (snap immediately when waking from silence)
        if prev_gain < 1e-5 and self.target_gain > 1e-5:
            if abs(self.target_cutoff_hz - self.cutoff_hz) > 0.5:
                self.cutoff_hz = self.target_cutoff_hz
                self._sos = self._compute_sos(self.cutoff_hz)
        else:
            log_cur = math.log(max(self.cutoff_hz, 20.0))
            log_tgt = math.log(max(self.target_cutoff_hz, 20.0))
            new_cutoff = math.exp(log_cur + (log_tgt - log_cur) * 0.25)
            if abs(new_cutoff - self.cutoff_hz) > 0.5:
                self.cutoff_hz = new_cutoff
                self._sos = self._compute_sos(self.cutoff_hz)

        # Skip heavy DSP if completely silent
        if prev_gain < 1e-5 and self.gain < 1e-5:
            self._zi.fill(0.0)
            return np.zeros((frames, 2), dtype=np.float32)

        # 3. Real-time Low-Pass Filter (scipy.signal.sosfilt with persistent state)
        filtered, self._zi = signal.sosfilt(self._sos, block, axis=0, zi=self._zi)
        filtered = filtered.astype(np.float32, copy=False)

        # 4. Subtle velocity shimmer / gain swell (calm when slow, lively shimmer when fast)
        if self.shimmer > 0.01:
            t_vec = np.arange(frames, dtype=np.float32) / self.sr
            shimmer_hz = 5.5 + 4.5 * self.shimmer
            phase_vec = self._shimmer_phase + 2.0 * math.pi * shimmer_hz * t_vec
            self._shimmer_phase = float((phase_vec[-1] + 2.0 * math.pi * shimmer_hz / self.sr) % (2.0 * math.pi))
            mod = 1.0 + (0.14 * self.shimmer) * np.sin(phase_vec)
            swell = 1.0 + 0.18 * self.shimmer
            filtered *= (mod * swell)[:, None]

        # 5. Per-sample gain ramp (eliminates block-boundary zipper noise / clicks)
        gain_ramp = np.linspace(prev_gain, self.gain, frames, dtype=np.float32)[:, None]
        filtered *= gain_ramp

        # 6. Subtle equal-power stereo pan (keep ambient stereo image intact: +/-60% pan)
        pan_centered = 0.5 + (self.pan - 0.5) * 0.65
        angle = pan_centered * (0.5 * math.pi)
        gain_l = math.cos(angle) * 1.41421356
        gain_r = math.sin(angle) * 1.41421356
        filtered[:, 0] *= gain_l
        filtered[:, 1] *= gain_r

        return filtered


# ==============================================================================
# DECOUPLED MULTI-PERSON ZONE ENGINE
# ==============================================================================


class ZoneStemEngine:
    """
    Decoupled real-time multi-person stem mixer engine.
    Plug in either the Pygame mouse simulator or MediaPipe pose tracking via:
        engine.update_people({pid: {"x": float, "y": float, "scale": float, "speed": float}})
    """

    def __init__(
        self,
        root_dir: Optional[str] = None,
        sr: Optional[int] = None,
        block_size: int = BLOCK_SIZE,
    ) -> None:
        self.root_dir = root_dir or os.path.dirname(os.path.abspath(__file__))
        self._output_device, detected_sr = _select_low_latency_output(SAMPLE_RATE)
        self.sr = int(sr) if sr is not None else detected_sr
        self.block_size = block_size
        self.output_latency_ms = 0.0

        names, buffers, loaded_wavs, source_label = load_stems(self.root_dir, target_sr=self.sr)
        self.stem_names = names
        self.loaded_wavs = loaded_wavs
        self.source_label = source_label
        self.channels = [_StemChannel(names[i], buffers[i], sr=self.sr) for i in range(3)]

        self._lock = threading.Lock()
        self._mode = MODE_DYNAMIC
        self._muted = False
        self._master_gain = 0.85

        # Raw latest norm_x per person (for zero-lag zone border detection)
        self._raw_x: Dict[Any, float] = {}
        # Smoothed per-person state: pid -> dict
        self._smooth_people: Dict[Any, Dict[str, float]] = {}
        # Persistent stem ownership for Dynamic Zones: pid -> stem_idx (0, 1, 2)
        self._assignments: Dict[Any, int] = {}
        self._tethered_pairs: List[Tuple[Any, Any]] = []
        self._person_telemetry: Dict[Any, Dict[str, Any]] = {}

        # Dynamic visual zone dividers (x between A|B and B|C), smoothed for fluid UI width changes
        self._zone_bounds = [1.0 / 3.0, 2.0 / 3.0]
        self._zones_are_dynamic = False

        # Group spatial spread state
        self._spatial_spread = 0.5
        self._target_width = 1.0
        self._current_width = 1.0
        self._target_warmth = 1.0
        self._current_warmth = 1.0

        # Smooth crossfade window (~0.5s) after a stem swap
        self._swap_crossfade_until = 0.0

        # Audio stream state
        self._stream: Optional[sd.OutputStream] = None
        self.audio_error: Optional[str] = None
        self.callback_count = 0
        self.master_peak = 0.0

        global _ACTIVE_ENGINE
        _ACTIVE_ENGINE = self

    # ------------------------------------------------------------------
    # Public Control API
    # ------------------------------------------------------------------

    @property
    def mode(self) -> str:
        with self._lock:
            return self._mode

    def set_mode(self, mode: str) -> None:
        if mode not in (MODE_FIXED, MODE_TETHERED):
            raise ValueError(f"Unsupported mode: {mode}")
        with self._lock:
            if self._mode != mode:
                self._mode = mode
                self._swap_crossfade_until = time.monotonic() + 0.45

    def toggle_mode(self) -> str:
        with self._lock:
            self._mode = MODE_FIXED if self._mode == MODE_TETHERED else MODE_TETHERED
            self._swap_crossfade_until = time.monotonic() + 0.45
            return self._mode

    @property
    def muted(self) -> bool:
        with self._lock:
            return self._muted

    def set_muted(self, muted: bool) -> None:
        with self._lock:
            self._muted = bool(muted)

    def reset(self) -> None:
        """Clear all people and fade all stems cleanly to silence."""
        self.update_people({})

    def update_people(self, people_dict: Dict[Any, Dict[str, float]]) -> None:
        """
        Main normalized input contract (0.0 - 1.0 floats) matching pose_tracker.py:
            people_dict = {
                person_id: {
                    "norm_x": float,
                    "wrist_height": float,
                    "arm_span": float,
                    "speed": float,
                },
                ...
            }
        Safe to call from a GUI loop or MediaPipe tracking thread.
        """
        now = time.monotonic()
        with self._lock:
            # 1. Remove disappeared people
            active_ids = list(people_dict.keys())
            for pid in list(self._smooth_people.keys()):
                if pid not in people_dict:
                    del self._smooth_people[pid]
                    self._raw_x.pop(pid, None)
            for pid in list(self._assignments.keys()):
                if pid not in people_dict:
                    del self._assignments[pid]

            # 2. Apply exponential smoothing (0.85 * prev + 0.15 * raw)
            for pid, raw in people_dict.items():
                rx = _clamp(float(raw.get("norm_x", raw.get("x", 0.5))))
                ry = _clamp(float(raw.get("wrist_height", raw.get("y", 0.5))))
                rs = _clamp(float(raw.get("arm_span", raw.get("scale", 0.5))))
                rv = _clamp(float(raw.get("speed", 0.0)))
                self._raw_x[pid] = rx

                if pid not in self._smooth_people:
                    self._smooth_people[pid] = {
                        "norm_x": rx,
                        "wrist_height": ry,
                        "arm_span": rs,
                        "speed": rv,
                    }
                else:
                    prev = self._smooth_people[pid]
                    prev["norm_x"] = prev["norm_x"] * SMOOTH_PREV + rx * SMOOTH_NEW
                    prev["wrist_height"] = prev["wrist_height"] * SMOOTH_PREV + ry * SMOOTH_NEW
                    prev["arm_span"] = prev["arm_span"] * SMOOTH_PREV + rs * SMOOTH_NEW
                    prev["speed"] = prev["speed"] * SMOOTH_PREV + rv * SMOOTH_NEW

            # 3. Compute group Spatial Spread (for 2+ people)
            if len(active_ids) >= 2:
                xs = [self._smooth_people[pid]["norm_x"] for pid in active_ids]
                raw_spread = _clamp(max(xs) - min(xs))
                self._spatial_spread = self._spatial_spread * SMOOTH_PREV + raw_spread * SMOOTH_NEW
                # Wider spread -> wider stereo field (0.60x to 1.55x); close huddle -> warmer shared level
                self._target_width = 0.60 + 0.95 * self._spatial_spread
                self._target_warmth = 1.0 + 0.12 * (1.0 - self._spatial_spread)
            else:
                self._spatial_spread = self._spatial_spread * SMOOTH_PREV + 0.5 * SMOOTH_NEW
                self._target_width = 1.0
                self._target_warmth = 1.0

            # 4. Run selected zone logic to compute per-stem targets
            self._tethered_pairs = []
            self._person_telemetry = {}
            self._zones_are_dynamic = False
            target_bounds = (1.0 / 3.0, 2.0 / 3.0)

            if not active_ids:
                for ch in self.channels:
                    ch.target_gain = 0.0
                    ch.target_shimmer = 0.0
                    ch.crossfade_rate = 0.10
                self._smooth_zone_bounds(target_bounds)
                return

            if self._mode == MODE_FIXED:
                self._apply_fixed_zones(active_ids)
                self._smooth_zone_bounds(target_bounds)
            else:
                target_bounds = self._apply_tethered_zones(active_ids, now)
                self._smooth_zone_bounds(target_bounds)

    def _smooth_zone_bounds(self, target: Tuple[float, float]) -> None:
        self._zone_bounds[0] = self._zone_bounds[0] * 0.80 + target[0] * 0.20
        self._zone_bounds[1] = self._zone_bounds[1] * 0.80 + target[1] * 0.20

    def _gaussian_weights(self, x: float) -> Tuple[float, float, float]:
        """
        Zone activation weights with zero bleed inside each zone and a narrow,
        smooth raised-cosine crossfade right at the 1/3 and 2/3 zone borders.
        """
        fade = 0.045  # Half-width of border crossfade (~9% of room width)
        b1 = 1.0 / 3.0
        b2 = 2.0 / 3.0

        if x <= b1 - fade:
            return (1.0, 0.0, 0.0)
        if x < b1 + fade:
            t = (x - (b1 - fade)) / (2.0 * fade)
            wb = 0.5 - 0.5 * math.cos(math.pi * t)
            return (1.0 - wb, wb, 0.0)
        if x <= b2 - fade:
            return (0.0, 1.0, 0.0)
        if x < b2 + fade:
            t = (x - (b2 - fade)) / (2.0 * fade)
            wc = 0.5 - 0.5 * math.cos(math.pi * t)
            return (0.0, 1.0 - wc, wc)
        return (0.0, 0.0, 1.0)

    def _apply_fixed_zones(self, active_ids: List[Any]) -> None:
        """Mode 1: Soft overlapping fixed Gaussian zones at 0.17, 0.50, 0.83."""
        stem_weight_sum = [0.0, 0.0, 0.0]
        stem_gain_accum = [0.0, 0.0, 0.0]
        stem_log_cutoff_num = [0.0, 0.0, 0.0]
        stem_pan_num = [0.0, 0.0, 0.0]
        stem_shimmer_num = [0.0, 0.0, 0.0]

        for pid in active_ids:
            p = self._smooth_people[pid]
            zone_x = self._raw_x.get(pid, p["norm_x"])
            weights = self._gaussian_weights(zone_x)
            cutoff_hz = _scale_to_cutoff_hz(p["arm_span"])
            # wrist_height controls volume/intensity (true 0.0 silence at bottom -> 1.0 at top)
            wy = _clamp((p["wrist_height"] - 0.02) / 0.98)
            person_vol = wy ** 1.2
            primary_stem = int(max(range(3), key=lambda i: weights[i]))
            self._assignments[pid] = primary_stem

            self._person_telemetry[pid] = {
                "norm_x": p["norm_x"],
                "wrist_height": p["wrist_height"],
                "arm_span": p["arm_span"],
                "speed": p["speed"],
                "stem_idx": primary_stem,
                "stem_label": STEM_LABELS[primary_stem],
                "cutoff_hz": cutoff_hz,
                "lock_state": MODE_FIXED,
                "weights": weights,
            }

            for s_idx in range(3):
                w = weights[s_idx]
                if w > 1e-4:
                    contrib = person_vol * w
                    # Softly combine multiple people sharing a zone without clipping
                    stem_gain_accum[s_idx] = 1.0 - (1.0 - stem_gain_accum[s_idx]) * (1.0 - contrib)
                    stem_weight_sum[s_idx] += w
                    stem_log_cutoff_num[s_idx] += w * math.log(cutoff_hz)
                    stem_pan_num[s_idx] += w * p["norm_x"]
                    stem_shimmer_num[s_idx] += w * p["speed"]

        for s_idx, ch in enumerate(self.channels):
            w_sum = stem_weight_sum[s_idx]
            ch.crossfade_rate = 0.85
            if w_sum > 1e-4:
                ch.target_gain = _clamp(stem_gain_accum[s_idx])
                ch.target_cutoff_hz = math.exp(stem_log_cutoff_num[s_idx] / w_sum)
                ch.target_pan = stem_pan_num[s_idx] / w_sum
                ch.target_shimmer = stem_shimmer_num[s_idx] / w_sum
            else:
                ch.target_gain = 0.0
                ch.target_shimmer = 0.0

    def _apply_tethered_zones(self, active_ids: List[Any], now: float) -> Tuple[float, float]:
        """
        Mode 2: Dynamic Zones ("Tethered Zones"):
          - 1 person: fixed Gaussian zones (solo discovery).
          - 2 people in non-adjacent zones (Left + Right): fixed zones so either can step into Middle.
          - 2+ people in adjacent zones (Left+Mid, Mid+Right, or all 3): lock/tether stems to people
            so moving closer never steals/drops stems; crossing left<->right exchanges stems (~0.5s crossfade);
            stepping into an unoccupied zone claims it and frees the old zone.
        Returns target visual zone boundaries (div_AB, div_BC).
        """
        fixed_bounds = (1.0 / 3.0, 2.0 / 3.0)
        n_people = len(active_ids)

        # Solo person -> Fixed overlapping zones for intuitive solo discovery
        if n_people == 1:
            self._apply_fixed_zones(active_ids)
            return fixed_bounds

        # Ensure every active person has an initial zone assignment (closest free zone)
        for pid in active_ids:
            if pid not in self._assignments:
                x = self._smooth_people[pid]["norm_x"]
                taken = set(self._assignments.values())
                free_zones = [z for z in (0, 1, 2) if z not in taken]
                if free_zones:
                    best_z = min(free_zones, key=lambda z: abs(x - ZONE_CENTERS[z]))
                    self._assignments[pid] = best_z
                else:
                    self._assignments[pid] = _zone_for_x(x)

        occupied = set(self._assignments[pid] for pid in active_ids)

        # Check if 2 people are currently in non-adjacent zones: Left (0) + Right (2)
        if n_people == 2 and occupied == {0, 2}:
            # Check if either person has stepped into the free Middle zone (with slight hysteresis)
            p_left = next(pid for pid in active_ids if self._assignments[pid] == 0)
            p_right = next(pid for pid in active_ids if self._assignments[pid] == 2)
            xl = self._smooth_people[p_left]["norm_x"]
            xr = self._smooth_people[p_right]["norm_x"]

            if 0.35 <= xl <= 0.65 and not (0.35 <= xr <= 0.65):
                # Left person stepped into Middle -> now Middle + Right (adjacent -> DYNAMIC!)
                self._assignments[p_left] = 1
                occupied = {1, 2}
                self._swap_crossfade_until = now + 0.50
            elif 0.35 <= xr <= 0.65 and not (0.35 <= xl <= 0.65):
                # Right person stepped into Middle -> now Left + Middle (adjacent -> DYNAMIC!)
                self._assignments[p_right] = 1
                occupied = {0, 1}
                self._swap_crossfade_until = now + 0.50
            elif xl > xr + 0.03:
                # They crossed past each other directly -> exchange Left <-> Right
                self._assignments[p_left], self._assignments[p_right] = 2, 0
                self._swap_crossfade_until = now + 0.50
            else:
                # Still in non-adjacent Left + Right: keep zones FIXED
                self._apply_fixed_zones(active_ids)
                self._assignments[p_left] = 0
                self._assignments[p_right] = 2
                return fixed_bounds

        # --- DYNAMIC / TETHERED STATE (2 adjacent zones: {0,1} or {1,2}, or all 3: {0,1,2}) ---
        # 1. Check for crossing left <-> right (with 0.025 hysteresis so touching doesn't chatter)
        ordered_by_stem = sorted(active_ids, key=lambda pid: self._assignments[pid])
        swapped = False
        for i in range(len(ordered_by_stem) - 1):
            pid_a = ordered_by_stem[i]
            pid_b = ordered_by_stem[i + 1]
            xa = self._smooth_people[pid_a]["norm_x"]
            xb = self._smooth_people[pid_b]["norm_x"]
            if xa > xb + 0.025:
                self._assignments[pid_a], self._assignments[pid_b] = (
                    self._assignments[pid_b],
                    self._assignments[pid_a],
                )
                swapped = True
        if swapped:
            self._swap_crossfade_until = now + 0.50

        # 2. If 2 people are tethered and 1 outer zone is unoccupied, allow stepping into it
        occupied = set(self._assignments[pid] for pid in active_ids)
        if n_people == 2 and occupied == {0, 1}:
            pid_mid = next(pid for pid in active_ids if self._assignments[pid] == 1)
            if self._smooth_people[pid_mid]["norm_x"] > 0.69:
                self._assignments[pid_mid] = 2
                self._swap_crossfade_until = now + 0.50
                self._apply_fixed_zones(active_ids)
                return fixed_bounds
        elif n_people == 2 and occupied == {1, 2}:
            pid_mid = next(pid for pid in active_ids if self._assignments[pid] == 1)
            if self._smooth_people[pid_mid]["norm_x"] < 0.31:
                self._assignments[pid_mid] = 0
                self._swap_crossfade_until = now + 0.50
                self._apply_fixed_zones(active_ids)
                return fixed_bounds

        # 3. Record adjacent tethered pairs for the visual aura
        self._zones_are_dynamic = True
        ordered_by_stem = sorted(active_ids, key=lambda pid: self._assignments[pid])
        for i in range(len(ordered_by_stem) - 1):
            pid_a = ordered_by_stem[i]
            pid_b = ordered_by_stem[i + 1]
            if abs(self._assignments[pid_a] - self._assignments[pid_b]) == 1:
                self._tethered_pairs.append((pid_a, pid_b))

        # 4. Compute dynamic zone boundaries (Voronoi midpoints between tethered neighbors)
        assigned_stems: Dict[int, Any] = {self._assignments[pid]: pid for pid in active_ids}
        if occupied == {0, 1}:
            xa = self._smooth_people[assigned_stems[0]]["norm_x"]
            xb = self._smooth_people[assigned_stems[1]]["norm_x"]
            div2 = max(2.0 / 3.0, min(0.86, xb + 0.08))
            div1 = _clamp(0.5 * (xa + xb), 0.10, div2 - 0.10)
            target_bounds = (div1, div2)
        elif occupied == {1, 2}:
            xb = self._smooth_people[assigned_stems[1]]["norm_x"]
            xc = self._smooth_people[assigned_stems[2]]["norm_x"]
            div1 = min(1.0 / 3.0, max(0.14, xb - 0.08))
            div2 = _clamp(0.5 * (xb + xc), div1 + 0.10, 0.90)
            target_bounds = (div1, div2)
        else:  # All 3 zones occupied {0, 1, 2}
            xa = self._smooth_people[assigned_stems[0]]["norm_x"]
            xb = self._smooth_people[assigned_stems[1]]["norm_x"]
            xc = self._smooth_people[assigned_stems[2]]["norm_x"]
            div1 = _clamp(0.5 * (xa + xb), 0.10, 0.80)
            div2 = _clamp(0.5 * (xb + xc), div1 + 0.10, 0.90)
            target_bounds = (div1, div2)

        # 5. Route each person's smoothed parameters exclusively to their locked stem
        is_crossfading = now < self._swap_crossfade_until
        xfade_rate = 0.055 if is_crossfading else 0.14

        for s_idx, ch in enumerate(self.channels):
            ch.crossfade_rate = xfade_rate
            if s_idx in assigned_stems:
                pid = assigned_stems[s_idx]
                p = self._smooth_people[pid]
                cutoff_hz = _scale_to_cutoff_hz(p["arm_span"])
                wy = _clamp((p["wrist_height"] - 0.02) / 0.98)
                person_vol = wy ** 1.2

                ch.target_gain = _clamp(person_vol)
                ch.target_cutoff_hz = cutoff_hz
                ch.target_pan = p["norm_x"]
                ch.target_shimmer = p["speed"]

                weights = [0.0, 0.0, 0.0]
                weights[s_idx] = 1.0
                self._person_telemetry[pid] = {
                    "norm_x": p["norm_x"],
                    "wrist_height": p["wrist_height"],
                    "arm_span": p["arm_span"],
                    "speed": p["speed"],
                    "stem_idx": s_idx,
                    "stem_label": STEM_LABELS[s_idx],
                    "cutoff_hz": cutoff_hz,
                    "lock_state": "TETHERED",
                    "weights": tuple(weights),
                }
            else:
                ch.target_gain = 0.0
                ch.target_shimmer = 0.0

        return target_bounds

    # ------------------------------------------------------------------
    # Telemetry Snapshot for GUI / Debugging
    # ------------------------------------------------------------------

    def get_state(self) -> Dict[str, Any]:
        with self._lock:
            stems_info = [
                {
                    "label": STEM_LABELS[i],
                    "zone": ZONE_NAMES[i],
                    "name": self.channels[i].name,
                    "gain": self.channels[i].gain,
                    "cutoff_hz": self.channels[i].cutoff_hz,
                    "pan": self.channels[i].pan,
                    "shimmer": self.channels[i].shimmer,
                }
                for i in range(3)
            ]
            return {
                "mode": self._mode,
                "muted": self._muted,
                "loaded_wavs": self.loaded_wavs,
                "source_label": self.source_label,
                "zone_bounds": (self._zone_bounds[0], self._zone_bounds[1]),
                "zones_are_dynamic": self._zones_are_dynamic,
                "people": {pid: dict(info) for pid, info in self._person_telemetry.items()},
                "tethered_pairs": list(self._tethered_pairs),
                "stems": stems_info,
                "spatial_spread": self._spatial_spread,
                "stereo_width": self._current_width,
                "warmth": self._current_warmth,
                "master_peak": self.master_peak,
                "audio_error": self.audio_error,
            }

    # ------------------------------------------------------------------
    # Real-Time Audio Callback & Stream Lifecycle
    # ------------------------------------------------------------------

    def _audio_callback(self, outdata: np.ndarray, frames: int, time_info: Any, status: sd.CallbackFlags) -> None:
        self.callback_count += 1
        with self._lock:
            muted = self._muted
            mix = np.zeros((frames, 2), dtype=np.float32)
            for ch in self.channels:
                mix += ch.render_block(frames)

            # Smoothly apply group Spatial Spread (Mid/Side stereo width + warmth)
            self._current_width += (self._target_width - self._current_width) * 0.08
            self._current_warmth += (self._target_warmth - self._current_warmth) * 0.08
            width = self._current_width
            warmth = self._current_warmth

        mid = 0.5 * (mix[:, 0] + mix[:, 1])
        side = 0.5 * (mix[:, 0] - mix[:, 1]) * width
        mix[:, 0] = (mid + side) * warmth
        mix[:, 1] = (mid - side) * warmth

        if muted:
            outdata.fill(0.0)
            self.master_peak = 0.0
            return

        # Soft master limiter (smooth tanh saturation prevents digital clipping with 3 stems)
        mix *= self._master_gain
        np.tanh(mix, out=mix)
        outdata[:] = mix
        self.master_peak = float(np.max(np.abs(mix)))

    def start(self) -> bool:
        """Start the real-time low-latency sounddevice OutputStream."""
        if self._stream is not None:
            return True
        attempts = [
            dict(device=self._output_device, samplerate=self.sr, blocksize=self.block_size, latency="low"),
            dict(device=None, samplerate=self.sr, blocksize=512, latency="low"),
        ]
        last_exc: Optional[Exception] = None
        for kwargs in attempts:
            try:
                self._stream = sd.OutputStream(
                    channels=2,
                    dtype="float32",
                    callback=self._audio_callback,
                    **kwargs,
                )
                self._stream.start()
                self.output_latency_ms = float(self._stream.latency) * 1000.0
                self.audio_error = None
                return True
            except Exception as exc:
                last_exc = exc
                self._stream = None
        self.audio_error = str(last_exc)
        print(f"[Audio] Could not start output stream: {last_exc}")
        return False

    def stop(self) -> None:
        """Cleanly stop and close the audio stream."""
        if self._stream is not None:
            try:
                self._stream.stop()
                self._stream.close()
            except Exception:
                pass
            self._stream = None


def update_people(people_dict: Dict[Any, Dict[str, float]]) -> None:
    """Module-level helper to push normalized person dicts into the active ZoneStemEngine."""
    if _ACTIVE_ENGINE is not None:
        _ACTIVE_ENGINE.update_people(people_dict)


# ==============================================================================
# INTERACTIVE 2D ROOM GUI (PYGAME)
# ==============================================================================


class RoomGUI:
    """Dark-themed interactive 2D room simulator for testing multi-person zone stems."""

    WIDTH = 1200
    HEIGHT = 760
    TOP_BAR_H = 66
    BOTTOM_BAR_H = 148
    STAGE_PAD_X = 24
    STAGE_PAD_Y = 16

    # Color Palette
    BG = (14, 17, 23)
    PANEL_BG = (22, 27, 36)
    CARD_BG = (28, 34, 46)
    BORDER = (48, 57, 74)
    TEXT_MAIN = (234, 240, 248)
    TEXT_DIM = (142, 154, 174)
    TEXT_MUTED = (96, 108, 128)

    STEM_COLORS = (
        (235, 140, 76),   # Stem A (Left)   - Warm Amber
        (68, 192, 178),   # Stem B (Middle) - Luminous Teal
        (164, 118, 232),  # Stem C (Right)  - Soft Violet
    )
    BADGE_FIXED = (70, 145, 225)
    BADGE_TETHERED = (232, 175, 68)

    def __init__(self, engine: ZoneStemEngine) -> None:
        import pygame

        self.pg = pygame
        self.engine = engine

        pygame.init()
        pygame.display.set_caption("Zone Stem Mixer — Multi-Person Ambient Prototype")
        self.screen = pygame.display.set_mode((self.WIDTH, self.HEIGHT))
        self.clock = pygame.time.Clock()

        self.font_title = pygame.font.SysFont("segoeui,arial,sans-serif", 20, bold=True)
        self.font_sub = pygame.font.SysFont("segoeui,arial,sans-serif", 13)
        self.font_btn = pygame.font.SysFont("segoeui,arial,sans-serif", 14, bold=True)
        self.font_zone = pygame.font.SysFont("segoeui,arial,sans-serif", 15, bold=True)
        self.font_mono = pygame.font.SysFont("consolas,couriernew,monospace", 13)
        self.font_mono_sm = pygame.font.SysFont("consolas,couriernew,monospace", 12)
        self.font_dot = pygame.font.SysFont("segoeui,arial,sans-serif", 13, bold=True)

        # Stage rectangle
        self.stage_rect = pygame.Rect(
            self.STAGE_PAD_X,
            self.TOP_BAR_H + self.STAGE_PAD_Y,
            self.WIDTH - 2 * self.STAGE_PAD_X,
            self.HEIGHT - self.TOP_BAR_H - self.BOTTOM_BAR_H - 2 * self.STAGE_PAD_Y,
        )

        # Interactive UI buttons
        self.btn_mode_fixed = pygame.Rect(self.WIDTH // 2 - 220, 14, 214, 38)
        self.btn_mode_tethered = pygame.Rect(self.WIDTH // 2 + 6, 14, 214, 38)
        self.btn_mute = pygame.Rect(self.WIDTH - 110, 14, 86, 38)
        self.btn_reset = pygame.Rect(self.WIDTH - 156, self.HEIGHT - 54, 132, 36)

        # Simulated people state: pid ("P1", "P2", "P3") -> raw dict
        self.people: Dict[str, Dict[str, float]] = {}
        self.dragging_pid: Optional[str] = None
        self.hovered_pid: Optional[str] = None
        self.selected_pid: Optional[str] = None
        self._prev_positions: Dict[str, Tuple[float, float]] = {}
        self._anim_t = 0.0

    # ------------------------------------------------------------------
    # Coordinate Conversions
    # ------------------------------------------------------------------

    def _norm_to_px(self, x: float, y: float) -> Tuple[int, int]:
        px = int(round(self.stage_rect.left + _clamp(x) * self.stage_rect.width))
        py = int(round(self.stage_rect.bottom - _clamp(y) * self.stage_rect.height))
        return (px, py)

    def _px_to_norm(self, px: int, py: int) -> Tuple[float, float]:
        x = (px - self.stage_rect.left) / max(1, self.stage_rect.width)
        y = (self.stage_rect.bottom - py) / max(1, self.stage_rect.height)
        return (_clamp(x), _clamp(y))

    def _dot_radius(self, scale: float) -> int:
        return int(round(18 + _clamp(scale) * 24))

    def _person_at_pos(self, pos: Tuple[int, int]) -> Optional[str]:
        mx, my = pos
        best_pid: Optional[str] = None
        best_dist = 1e9
        for pid, p in self.people.items():
            px, py = self._norm_to_px(p["norm_x"], p["wrist_height"])
            r = self._dot_radius(p["arm_span"]) + 10
            d = math.hypot(mx - px, my - py)
            if d <= r and d < best_dist:
                best_dist = d
                best_pid = pid
        return best_pid

    def _next_available_pid(self) -> Optional[str]:
        for pid in ("P1", "P2", "P3"):
            if pid not in self.people:
                return pid
        return None

    # ------------------------------------------------------------------
    # Event Handling & Physics Step
    # ------------------------------------------------------------------

    def _handle_events(self) -> bool:
        pg = self.pg
        for ev in pg.event.get():
            if ev.type == pg.QUIT:
                return False

            elif ev.type == pg.KEYDOWN:
                if ev.key in (pg.K_ESCAPE, pg.K_q):
                    return False
                elif ev.key in (pg.K_TAB, pg.K_m):
                    self.engine.toggle_mode()
                elif ev.key == pg.K_r:
                    self._reset_room()
                elif ev.key == pg.K_v:
                    self.engine.set_muted(not self.engine.muted)

            elif ev.type == pg.MOUSEBUTTONDOWN:
                if ev.button == 1:  # Left click
                    if self.btn_mode_fixed.collidepoint(ev.pos):
                        self.engine.set_mode(MODE_FIXED)
                    elif self.btn_mode_tethered.collidepoint(ev.pos):
                        self.engine.set_mode(MODE_TETHERED)
                    elif self.btn_mute.collidepoint(ev.pos):
                        self.engine.set_muted(not self.engine.muted)
                    elif self.btn_reset.collidepoint(ev.pos):
                        self._reset_room()
                    elif self.stage_rect.collidepoint(ev.pos):
                        hit = self._person_at_pos(ev.pos)
                        if hit is not None:
                            self.dragging_pid = hit
                            self.selected_pid = hit
                        else:
                            new_pid = self._next_available_pid()
                            if new_pid is not None:
                                nx, ny = self._px_to_norm(*ev.pos)
                                self.people[new_pid] = {
                                    "norm_x": nx,
                                    "wrist_height": ny,
                                    "arm_span": 0.55,
                                    "speed": 0.0,
                                }
                                self._prev_positions[new_pid] = (nx, ny)
                                self.dragging_pid = new_pid
                                self.selected_pid = new_pid

                elif ev.button == 3:  # Right click -> remove person
                    hit = self._person_at_pos(ev.pos)
                    if hit is not None:
                        del self.people[hit]
                        self._prev_positions.pop(hit, None)
                        if self.dragging_pid == hit:
                            self.dragging_pid = None
                        if self.selected_pid == hit:
                            self.selected_pid = None

            elif ev.type == pg.MOUSEBUTTONUP:
                if ev.button == 1:
                    self.dragging_pid = None

            elif ev.type == pg.MOUSEMOTION:
                self.hovered_pid = self._person_at_pos(ev.pos)
                if self.dragging_pid is not None and self.dragging_pid in self.people:
                    nx, ny = self._px_to_norm(*ev.pos)
                    self.people[self.dragging_pid]["norm_x"] = nx
                    self.people[self.dragging_pid]["wrist_height"] = ny

            elif ev.type == pg.MOUSEWHEEL:
                target = self.hovered_pid or self.dragging_pid or self.selected_pid
                if target is not None and target in self.people:
                    self.people[target]["arm_span"] = _clamp(self.people[target]["arm_span"] + ev.y * 0.06)

        return True

    def _reset_room(self) -> None:
        self.people.clear()
        self._prev_positions.clear()
        self.dragging_pid = None
        self.hovered_pid = None
        self.selected_pid = None
        self.engine.reset()

    def _update_simulation(self, dt: float) -> None:
        self._anim_t += dt

        # Support holding +/- keys to scale arm_span of hovered/selected person
        keys = self.pg.key.get_pressed()
        target = self.hovered_pid or self.dragging_pid or self.selected_pid
        if target is not None and target in self.people:
            if keys[self.pg.K_EQUALS] or keys[self.pg.K_PLUS] or keys[self.pg.K_KP_PLUS]:
                self.people[target]["arm_span"] = _clamp(self.people[target]["arm_span"] + 0.75 * dt)
            if keys[self.pg.K_MINUS] or keys[self.pg.K_KP_MINUS]:
                self.people[target]["arm_span"] = _clamp(self.people[target]["arm_span"] - 0.75 * dt)

        # Compute instantaneous normalized movement velocity per person
        safe_dt = max(dt, 1e-3)
        for pid, p in self.people.items():
            px, py = self._prev_positions.get(pid, (p["norm_x"], p["wrist_height"]))
            dist = math.hypot(p["norm_x"] - px, p["wrist_height"] - py)
            # ~1.4 room-widths/sec maps to 1.0 velocity
            inst_speed = _clamp((dist / safe_dt) / 1.4)
            # Light pre-decay so stopping settles smoothly
            p["speed"] = p["speed"] * 0.72 + inst_speed * 0.28
            self._prev_positions[pid] = (p["norm_x"], p["wrist_height"])

        # Push normalized dict into decoupled audio engine
        self.engine.update_people(self.people)

    # ------------------------------------------------------------------
    # Rendering
    # ------------------------------------------------------------------

    def _draw_top_bar(self, state: Dict[str, Any]) -> None:
        pg = self.pg
        pg.draw.rect(self.screen, self.PANEL_BG, (0, 0, self.WIDTH, self.TOP_BAR_H))
        pg.draw.line(self.screen, self.BORDER, (0, self.TOP_BAR_H), (self.WIDTH, self.TOP_BAR_H), 1)

        # Title & audio source status
        title = self.font_title.render("ZONE STEM MIXER", True, self.TEXT_MAIN)
        self.screen.blit(title, (24, 12))

        wav_n = state["loaded_wavs"]
        src_lbl = state["source_label"]
        src_txt = (
            f"{src_lbl} ({wav_n} WAV + {3 - wav_n} Synth)"
            if 0 < wav_n < 3
            else (f"{src_lbl} ({wav_n} WAV stems)" if wav_n == 3 else src_lbl)
        )
        if state["audio_error"]:
            src_txt = f"Audio Error: {state['audio_error'][:40]}"
        sub = self.font_sub.render(src_txt, True, self.TEXT_DIM)
        self.screen.blit(sub, (24, 38))

        # Mode toggle buttons
        mode = state["mode"]
        for rect, label, is_active, accent in (
            (self.btn_mode_fixed, "Fixed Zones", mode == MODE_FIXED, self.BADGE_FIXED),
            (self.btn_mode_tethered, "Dynamic Zones", mode == MODE_DYNAMIC, self.BADGE_TETHERED),
        ):
            fill = accent if is_active else self.CARD_BG
            txt_col = (14, 17, 23) if is_active else self.TEXT_DIM
            pg.draw.rect(self.screen, fill, rect, border_radius=8)
            if not is_active:
                pg.draw.rect(self.screen, self.BORDER, rect, width=1, border_radius=8)
            surf = self.font_btn.render(label, True, txt_col)
            self.screen.blit(surf, surf.get_rect(center=rect.center))

        # Mute button
        muted = state["muted"]
        mute_fill = (195, 72, 72) if muted else self.CARD_BG
        pg.draw.rect(self.screen, mute_fill, self.btn_mute, border_radius=8)
        pg.draw.rect(self.screen, self.BORDER, self.btn_mute, width=1, border_radius=8)
        m_txt = self.font_btn.render("MUTED" if muted else "AUDIO ON", True, self.TEXT_MAIN)
        self.screen.blit(m_txt, m_txt.get_rect(center=self.btn_mute.center))

    def _draw_stage(self, state: Dict[str, Any]) -> None:
        pg = self.pg
        r = self.stage_rect

        # Base stage surface
        pg.draw.rect(self.screen, (17, 21, 29), r, border_radius=12)

        # Draw 3 soft translucent zone bands using live (possibly dynamic) boundaries
        div1, div2 = state["zone_bounds"]
        edges_norm = (0.0, div1, div2, 1.0)
        is_dynamic = state["zones_are_dynamic"]

        zone_surf = pg.Surface((r.width, r.height), pg.SRCALPHA)
        for i in range(3):
            st = state["stems"][i]
            col = self.STEM_COLORS[i]
            x0 = int(round(edges_norm[i] * r.width))
            x1 = int(round(edges_norm[i + 1] * r.width))
            w = max(1, x1 - x0)
            alpha = int(16 + 44 * _clamp(st["gain"]))
            pg.draw.rect(zone_surf, (*col, alpha), (x0, 0, w, r.height))

            # Subtle vertical glow meter from bottom proportional to stem gain
            bar_h = int(r.height * _clamp(st["gain"]) * 0.85)
            if bar_h > 2:
                pg.draw.rect(zone_surf, (*col, 24), (x0 + 4, r.height - bar_h, max(1, w - 8), bar_h))

        self.screen.blit(zone_surf, r.topleft)

        # Subtle reference grid
        for frac in (0.25, 0.5, 0.75):
            gy = int(r.bottom - frac * r.height)
            pg.draw.line(self.screen, (32, 39, 52), (r.left + 8, gy), (r.right - 8, gy), 1)

        # Zone divider lines (dashed when Fixed; glowing solid dynamic sliders when Dynamic)
        for div_norm in (div1, div2):
            dx = int(round(r.left + div_norm * r.width))
            if is_dynamic:
                div_surf = pg.Surface((16, r.height), pg.SRCALPHA)
                pg.draw.line(div_surf, (232, 175, 68, 55), (8, 8), (8, r.height - 8), 8)
                pg.draw.line(div_surf, (250, 210, 115, 200), (8, 8), (8, r.height - 8), 2)
                self.screen.blit(div_surf, (dx - 8, r.top))
                # Subtle < > indicator handle near the middle of the divider
                mid_y = r.centery
                pg.draw.circle(self.screen, (30, 36, 48), (dx, mid_y), 9)
                pg.draw.circle(self.screen, self.BADGE_TETHERED, (dx, mid_y), 9, width=2)
                pg.draw.polygon(self.screen, self.BADGE_TETHERED, [(dx - 5, mid_y), (dx - 2, mid_y - 3), (dx - 2, mid_y + 3)])
                pg.draw.polygon(self.screen, self.BADGE_TETHERED, [(dx + 5, mid_y), (dx + 2, mid_y - 3), (dx + 2, mid_y + 3)])
            else:
                for y_seg in range(r.top + 12, r.bottom - 12, 14):
                    pg.draw.line(self.screen, (58, 69, 88), (dx, y_seg), (dx, min(y_seg + 7, r.bottom - 12)), 1)

        # Zone headers centered inside each dynamic zone band (with live width %)
        for i in range(3):
            st = state["stems"][i]
            col = self.STEM_COLORS[i]
            z_left = edges_norm[i]
            z_right = edges_norm[i + 1]
            width_pct = int(round((z_right - z_left) * 100))
            cx = int(round(r.left + 0.5 * (z_left + z_right) * r.width))
            # Clamp header center slightly so very narrow zones stay readable
            cx = max(r.left + 95, min(r.right - 95, cx))

            header = self.font_zone.render(f"STEM {st['label']}  ·  {width_pct}%", True, col)
            self.screen.blit(header, header.get_rect(midtop=(cx, r.top + 12)))

            sub_lbl = f"{st['name']}  |  {int(round(st['gain'] * 100)):3d}%  ·  {int(round(st['cutoff_hz'])):4d} Hz"
            sub = self.font_mono_sm.render(sub_lbl, True, self.TEXT_DIM)
            self.screen.blit(sub, sub.get_rect(midtop=(cx, r.top + 33)))

        # Group Spatial Spread bar when 2+ people are present
        people_tel = state["people"]
        if len(people_tel) >= 2:
            xs = [info["norm_x"] for info in people_tel.values()]
            x_min_px, _ = self._norm_to_px(min(xs), 0.5)
            x_max_px, _ = self._norm_to_px(max(xs), 0.5)
            bar_y = r.top + 60
            pg.draw.line(self.screen, (95, 165, 225), (x_min_px, bar_y), (x_max_px, bar_y), 2)
            pg.draw.circle(self.screen, (95, 165, 225), (x_min_px, bar_y), 4)
            pg.draw.circle(self.screen, (95, 165, 225), (x_max_px, bar_y), 4)
            spread_txt = (
                f"SPATIAL SPREAD: {state['spatial_spread']:.2f}  "
                f"(Width {state['stereo_width']:.2f}x  ·  Warmth {state['warmth']:.2f}x)"
            )
            sp_surf = self.font_mono_sm.render(spread_txt, True, (150, 200, 245))
            self.screen.blit(sp_surf, sp_surf.get_rect(midtop=((x_min_px + x_max_px) // 2, bar_y + 5)))

        # Subtle connecting aura for tethered adjacent pairs
        if state["tethered_pairs"]:
            aura_surf = pg.Surface((r.width, r.height), pg.SRCALPHA)
            pulse = 0.7 + 0.3 * math.sin(self._anim_t * 3.5)
            for pid_a, pid_b in state["tethered_pairs"]:
                if pid_a in people_tel and pid_b in people_tel:
                    pa = people_tel[pid_a]
                    pb = people_tel[pid_b]
                    ax, ay = self._norm_to_px(pa["norm_x"], pa["wrist_height"])
                    bx, by = self._norm_to_px(pb["norm_x"], pb["wrist_height"])
                    p1 = (ax - r.left, ay - r.top)
                    p2 = (bx - r.left, by - r.top)
                    pg.draw.line(aura_surf, (232, 175, 68, int(36 * pulse)), p1, p2, 16)
                    pg.draw.line(aura_surf, (255, 215, 120, int(95 * pulse)), p1, p2, 5)
                    pg.draw.line(aura_surf, (255, 245, 205, int(170 * pulse)), p1, p2, 2)
            self.screen.blit(aura_surf, r.topleft)

        # Draw person dots
        dot_overlay = pg.Surface((r.width, r.height), pg.SRCALPHA)
        for pid, p_raw in self.people.items():
            tel = people_tel.get(pid)
            px, py = self._norm_to_px(p_raw["norm_x"], p_raw["wrist_height"])
            lx, ly = px - r.left, py - r.top
            stem_idx = tel["stem_idx"] if tel else _zone_for_x(p_raw["norm_x"])
            col = self.STEM_COLORS[stem_idx]
            arm_span = tel["arm_span"] if tel else p_raw["arm_span"]
            speed = tel["speed"] if tel else p_raw["speed"]
            rad = self._dot_radius(arm_span)

            # Outer LPF / halo ring
            halo_rad = rad + 10 + int(speed * 14)
            pg.draw.circle(dot_overlay, (*col, 38), (lx, ly), halo_rad)
            pg.draw.circle(dot_overlay, (*col, 110), (lx, ly), halo_rad, width=2)

            # Tethered golden ring accent
            if tel and tel["lock_state"] == "TETHERED":
                pg.draw.circle(dot_overlay, (*self.BADGE_TETHERED, 190), (lx, ly), rad + 4, width=2)

            # Main person body dot
            pg.draw.circle(dot_overlay, (*col, 230), (lx, ly), rad)
            if pid in (self.hovered_pid, self.dragging_pid):
                pg.draw.circle(dot_overlay, (255, 255, 255, 235), (lx, ly), rad + 2, width=2)

        self.screen.blit(dot_overlay, r.topleft)

        # Crisp labels on top of each person dot ("P1", "P2", "P3")
        for pid, p_raw in self.people.items():
            px, py = self._norm_to_px(p_raw["norm_x"], p_raw["wrist_height"])
            lbl = self.font_dot.render(pid, True, (14, 17, 23))
            self.screen.blit(lbl, lbl.get_rect(center=(px, py)))

        # Empty-room invitation
        if not self.people:
            hint = self.font_zone.render(
                "Click anywhere in the room to spawn a person (up to 3)", True, self.TEXT_DIM
            )
            self.screen.blit(hint, hint.get_rect(center=r.center))

        # Bottom controls hint inside stage
        help_str = (
            "Left-click empty: Spawn (max 3)   |   Drag: norm_x & wrist_height   |   "
            "Scroll or +/-: arm_span (LPF)   |   Right-click: Remove   |   Tab: Switch Mode"
        )
        h_surf = self.font_sub.render(help_str, True, self.TEXT_MUTED)
        self.screen.blit(h_surf, h_surf.get_rect(midbottom=(r.centerx, r.bottom - 8)))

        # Stage border
        pg.draw.rect(self.screen, self.BORDER, r, width=1, border_radius=12)

    def _draw_bottom_bar(self, state: Dict[str, Any]) -> None:
        pg = self.pg
        top = self.HEIGHT - self.BOTTOM_BAR_H
        pg.draw.rect(self.screen, self.PANEL_BG, (0, top, self.WIDTH, self.BOTTOM_BAR_H))
        pg.draw.line(self.screen, self.BORDER, (0, top), (self.WIDTH, top), 1)

        people_tel = state["people"]

        # 3 person telemetry cards (P1, P2, P3)
        card_w = 310
        card_h = 122
        gap = 14
        start_x = 24
        card_y = top + 13

        for idx, pid in enumerate(("P1", "P2", "P3")):
            cx = start_x + idx * (card_w + gap)
            rect = pg.Rect(cx, card_y, card_w, card_h)
            pg.draw.rect(self.screen, self.CARD_BG, rect, border_radius=9)
            pg.draw.rect(self.screen, self.BORDER, rect, width=1, border_radius=9)

            tel = people_tel.get(pid)
            if tel is None:
                lbl = self.font_btn.render(f"{pid}  —  Empty Slot", True, self.TEXT_MUTED)
                self.screen.blit(lbl, (cx + 14, card_y + 12))
                hint = self.font_mono_sm.render("Click room to spawn", True, self.TEXT_MUTED)
                self.screen.blit(hint, (cx + 14, card_y + 44))
                continue

            col = self.STEM_COLORS[tel["stem_idx"]]
            lock_state = tel["lock_state"]
            badge_col = self.BADGE_TETHERED if lock_state == "TETHERED" else self.BADGE_FIXED

            # Header: PID + Stem
            hdr = self.font_btn.render(f"{pid}  ·  STEM {tel['stem_label']}", True, col)
            self.screen.blit(hdr, (cx + 14, card_y + 10))

            # Lock state pill
            pill = pg.Rect(cx + card_w - 102, card_y + 9, 88, 22)
            pg.draw.rect(self.screen, badge_col, pill, border_radius=5)
            p_txt = self.font_mono_sm.render(lock_state, True, (14, 17, 23))
            self.screen.blit(p_txt, p_txt.get_rect(center=pill.center))

            # Coordinates & parameters (exact pose_tracker.py feature names)
            line1 = (
                f"x:{tel['norm_x']:.2f}  wrist:{tel['wrist_height']:.2f}  "
                f"arms:{tel['arm_span']:.2f}  spd:{tel['speed']:.2f}"
            )
            self.screen.blit(self.font_mono_sm.render(line1, True, self.TEXT_MAIN), (cx + 14, card_y + 38))

            cutoff_hz = tel["cutoff_hz"]
            line2 = f"LPF Cutoff: {cutoff_hz:6.0f} Hz"
            self.screen.blit(self.font_mono_sm.render(line2, True, self.TEXT_DIM), (cx + 14, card_y + 60))

            # Mini logarithmic cutoff bar
            bar_rect = pg.Rect(cx + 14, card_y + 84, card_w - 28, 12)
            pg.draw.rect(self.screen, (16, 20, 28), bar_rect, border_radius=4)
            frac = math.log(max(cutoff_hz, MIN_CUTOFF_HZ) / MIN_CUTOFF_HZ) / math.log(MAX_CUTOFF_HZ / MIN_CUTOFF_HZ)
            fill_w = max(2, int(round(bar_rect.width * _clamp(frac))))
            pg.draw.rect(self.screen, col, (bar_rect.left, bar_rect.top, fill_w, bar_rect.height), border_radius=4)

            # Weight summary
            w = tel["weights"]
            w_str = f"Weights  A:{w[0]:.2f}  B:{w[1]:.2f}  C:{w[2]:.2f}"
            self.screen.blit(self.font_mono_sm.render(w_str, True, self.TEXT_MUTED), (cx + 14, card_y + 101))

        # Right-side Group Telemetry + Reset Room button
        gx = start_x + 3 * (card_w + gap)
        gw = self.WIDTH - gx - 24
        g_rect = pg.Rect(gx, card_y, gw, card_h)
        pg.draw.rect(self.screen, self.CARD_BG, g_rect, border_radius=9)
        pg.draw.rect(self.screen, self.BORDER, g_rect, width=1, border_radius=9)

        self.screen.blit(self.font_btn.render("ROOM / GROUP", True, self.TEXT_MAIN), (gx + 14, card_y + 10))
        n_active = len(people_tel)
        self.screen.blit(
            self.font_mono_sm.render(f"People: {n_active} / 3", True, self.TEXT_DIM),
            (gx + 14, card_y + 34),
        )
        spread_str = f"Spread: {state['spatial_spread']:.2f}" if n_active >= 2 else "Spread: --"
        self.screen.blit(self.font_mono_sm.render(spread_str, True, self.TEXT_DIM), (gx + 14, card_y + 52))

        # Reset Room button inside bottom bar
        self.btn_reset = pg.Rect(gx + 14, card_y + card_h - 44, gw - 28, 34)
        pg.draw.rect(self.screen, (52, 62, 82), self.btn_reset, border_radius=7)
        pg.draw.rect(self.screen, self.BORDER, self.btn_reset, width=1, border_radius=7)
        r_txt = self.font_btn.render("Reset Room", True, self.TEXT_MAIN)
        self.screen.blit(r_txt, r_txt.get_rect(center=self.btn_reset.center))

    def run(self) -> None:
        running = True
        while running:
            dt = self.clock.tick(60) / 1000.0
            running = self._handle_events()
            if not running:
                break

            self._update_simulation(dt)
            state = self.engine.get_state()

            self.screen.fill(self.BG)
            self._draw_top_bar(state)
            self._draw_stage(state)
            self._draw_bottom_bar(state)
            self.pg.display.flip()

        self.pg.quit()


# ==============================================================================
# ENTRY POINT
# ==============================================================================


def main() -> None:
    engine = ZoneStemEngine()
    engine.start()
    try:
        gui = RoomGUI(engine)
        gui.run()
    finally:
        engine.stop()


if __name__ == "__main__":
    main()
