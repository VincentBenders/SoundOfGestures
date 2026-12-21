"""
Interactive Multi-Person Ambient Stem Mixer Simulator (stemmixer_simulator.py)
==============================================================================

Self-contained 2D room simulator & real-time audio engine for testing multi-person
zone-based stem control before plugging in MediaPipe pose tracking.

Architecture (cleanly decoupled for MediaPipe drop-in):
  1. ZoneStemEngine & update_people(people_dict)
     - Pure Python + NumPy + SciPy + sounddevice + soundfile (no pygame dependency).
     - Uses the exact normalized feature names from pose_tracker.py:
         people_dict = {
             pid: {
                 "norm_x": 0..1,        # Left <-> Right position (zone)
                 "wrist_height": 0..1,  # Hand height (stem volume 0-100%)
                 "arm_span": 0..1,      # Arm openness (Resonant LPF 150-8000 Hz)
             },
             ...
         }
  2. RoomGUI (Pygame)
     - Visualizes the 2D room, 3 dynamic zones (A/B/C), person dots (P1/P2/P3),
       tether aura, Fixed vs Dynamic Zones toggle, and a clear right-hand
       Parameter Overview & Resonance (Q) sidebar.

Controls:
  - Left-click empty space : Spawn person (up to 3: P1, P2, P3)
  - Left-drag person       : Walk (norm_x) & raise/lower hands (wrist_height)
  - Mouse wheel / +/- key  : Arm span of hovered/selected person (LPF Cutoff)
  - Right-click person     : Remove person
  - [ / ] or Side Slider   : Adjust LPF Resonance (Q)
  - Tab / M                : Toggle Fixed Zones vs Dynamic Zones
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

MIN_CUTOFF_HZ = 150.0
MAX_CUTOFF_HZ = 8000.0
MIN_Q = 0.71
MAX_Q = 10.0

ZONE_CENTERS = (0.17, 0.50, 0.83)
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


def _scale_to_cutoff_hz(arm_span: float) -> float:
    """Logarithmic mapping: 0.0 -> 150 Hz, 1.0 -> 8000 Hz."""
    s = _clamp(arm_span)
    return MIN_CUTOFF_HZ * ((MAX_CUTOFF_HZ / MIN_CUTOFF_HZ) ** s)


def _norm_to_q(res_norm: float) -> float:
    """Logarithmic mapping: 0.0 -> 0.71 (Butterworth neutral), 1.0 -> 10.0 (singing peak)."""
    r = _clamp(res_norm)
    return MIN_Q * ((MAX_Q / MIN_Q) ** r)


def _biquad_lp_sos(cutoff_hz: float, q: float, sr: int) -> np.ndarray:
    """Normalized 2nd-order RBJ resonant low-pass biquad as a (1, 6) SOS array."""
    fc = _clamp(cutoff_hz, 40.0, 0.45 * sr)
    qv = _clamp(q, 0.5, 14.0)
    w0 = 2.0 * math.pi * fc / sr
    cos_w0 = math.cos(w0)
    alpha = math.sin(w0) / (2.0 * qv)
    b0 = 0.5 * (1.0 - cos_w0)
    b1 = 1.0 - cos_w0
    b2 = 0.5 * (1.0 - cos_w0)
    a0 = 1.0 + alpha
    a1 = -2.0 * cos_w0
    a2 = 1.0 - alpha
    return np.array([[b0 / a0, b1 / a0, b2 / a0, 1.0, a1 / a0, a2 / a0]], dtype=np.float64)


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
    cycles = max(1, int(round(freq_hz * duration_s)))
    return cycles / duration_s


def _synthesize_fallback_stems(sr: int = SAMPLE_RATE, duration_s: float = 12.0) -> List[Tuple[str, np.ndarray]]:
    """Generate 3 harmonious, click-free looping stereo ambient stems in memory."""
    n = int(round(sr * duration_s))
    t = np.arange(n, dtype=np.float64) / sr
    two_pi = 2.0 * math.pi

    def osc(freq: float, phase: float = 0.0) -> np.ndarray:
        return np.sin(two_pi * _quantize_freq(freq, duration_s) * t + phase)

    def lfo(freq: float, lo: float, hi: float, phase: float = 0.0) -> np.ndarray:
        return lo + (hi - lo) * (0.5 + 0.5 * np.sin(two_pi * _quantize_freq(freq, duration_s) * t + phase))

    a_l = 0.48 * osc(65.41, 0.0) + 0.24 * osc(130.81, 0.3) + 0.14 * osc(196.00, 0.7) + 0.09 * osc(261.63, 1.1) + 0.06 * osc(392.00, 0.2)
    a_r = 0.48 * osc(65.41, 0.15) + 0.24 * osc(130.81, 0.55) + 0.14 * osc(196.00, 1.05) + 0.09 * osc(261.63, 1.45) + 0.06 * osc(392.00, 0.65)
    stem_a = np.stack([a_l * lfo(1.0 / 6.0, 0.78, 1.0, 0.0), a_r * lfo(1.0 / 6.0, 0.78, 1.0, 0.9)], axis=1)
    stem_a = (stem_a / (np.max(np.abs(stem_a)) + 1e-9) * 0.62).astype(np.float32)

    b_l = 0.34 * osc(196.00, 0.0) + 0.24 * osc(246.94, 0.4) + 0.22 * osc(293.66, 0.9) + 0.14 * osc(392.00, 1.3) + 0.10 * osc(493.88, 0.5)
    b_r = 0.34 * osc(196.00, 0.5) + 0.24 * osc(246.94, 1.1) + 0.22 * osc(293.66, 1.6) + 0.14 * osc(392.00, 2.0) + 0.10 * osc(493.88, 1.3)
    stem_b = np.stack([b_l * lfo(1.0 / 4.0, 0.75, 1.0, 0.2), b_r * lfo(1.0 / 4.0, 0.75, 1.0, 1.5)], axis=1)
    stem_b = (stem_b / (np.max(np.abs(stem_b)) + 1e-9) * 0.56).astype(np.float32)

    c_l = 0.30 * osc(329.63, 0.0) + 0.24 * osc(493.88, 0.7) + 0.20 * osc(659.25, 1.2) + 0.14 * osc(783.99, 0.3) + 0.10 * osc(987.77, 1.9)
    c_r = 0.30 * osc(329.63, 0.8) + 0.24 * osc(493.88, 1.4) + 0.20 * osc(659.25, 2.1) + 0.14 * osc(783.99, 1.1) + 0.10 * osc(987.77, 2.7)
    stem_c = np.stack([c_l * lfo(1.0 / 3.0, 0.72, 1.0, 0.0), c_r * lfo(1.0 / 3.0, 0.72, 1.0, 1.8)], axis=1)
    stem_c = (stem_c / (np.max(np.abs(stem_c)) + 1e-9) * 0.50).astype(np.float32)

    return [
        ("Low Drone (C2)", stem_a),
        ("Mid Pad (G3)", stem_b),
        ("High Shimmer (E4)", stem_c),
    ]


def _make_seamless_loop(data: np.ndarray, sr: int, fade_ms: float = 20.0) -> np.ndarray:
    fade_samples = int(sr * fade_ms / 1000.0)
    if len(data) <= fade_samples * 3 or fade_samples < 8:
        return data
    t = np.linspace(0.0, 0.5 * math.pi, fade_samples, dtype=np.float32)[:, None]
    out = data[:-fade_samples].copy()
    out[:fade_samples] = data[:fade_samples] * np.sin(t) + data[-fade_samples:] * np.cos(t)
    return out


def load_stems(root_dir: str, target_sr: int = SAMPLE_RATE) -> Tuple[List[str], List[np.ndarray], int, str]:
    """
    Auto-load up to 3 .wav files, prioritizing `audio/Stems_WaterSigns/` first, then
    workspace `root_dir`. Resamples to target_sr and creates clickless synced stereo loops.
    """
    wav_files: List[str] = []
    source_label = "Synth Fallback (C2 / G3 / E4)"

    watersigns_dir = os.path.join(root_dir, "audio", "Stems_WaterSigns")
    for folder, label in ((watersigns_dir, "Funky Stems"), (root_dir, "Workspace Root")):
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
            if data.shape[1] == 1:
                data = np.repeat(data, 2, axis=1)
            elif data.shape[1] > 2:
                data = data[:, :2]
            if sr != target_sr:
                gcd = math.gcd(int(target_sr), int(sr))
                data = signal.resample_poly(data, int(target_sr) // gcd, int(sr) // gcd, axis=0).astype(np.float32)
            peak = float(np.max(np.abs(data)))
            if peak > 1e-6:
                data = (data / peak * 0.65).astype(np.float32)
            data = _make_seamless_loop(data, target_sr)

            stem_name = f"Funky Stem {loaded_count + 1}" if "WaterSigns" in os.path.basename(path) else os.path.splitext(os.path.basename(path))[0]
            names.append(stem_name)
            buffers.append(np.ascontiguousarray(data, dtype=np.float32))
            loaded_count += 1
        except Exception as exc:
            print(f"[Audio] Could not load {path}: {exc}")

    if len(buffers) < 3:
        fallbacks = _synthesize_fallback_stems(sr=target_sr, duration_s=12.0)
        for idx in range(len(buffers), 3):
            fb_name, fb_buf = fallbacks[idx]
            names.append(fb_name)
            buffers.append(np.ascontiguousarray(fb_buf, dtype=np.float32))

    return names, buffers, loaded_count, source_label


# ==============================================================================
# REAL-TIME STEM DSP CHANNEL (RESONANT LOW-PASS + CLICKLESS VOLUME)
# ==============================================================================


class _StemChannel:
    """Manages seamless synced looping, real-time resonant biquad LPF, and gain ramp."""

    def __init__(self, name: str, audio: np.ndarray, sr: int = SAMPLE_RATE) -> None:
        self.name = name
        self.audio = audio
        self.length = audio.shape[0]
        self.sr = sr
        self.pos = 0

        # Current smoothed audio-thread DSP state
        self.gain = 0.0
        self.cutoff_hz = 1200.0
        self.q = 2.0

        # Target DSP parameters (written by control thread under lock)
        self.target_gain = 0.0
        self.target_cutoff_hz = 1200.0
        self.target_q = 2.0
        self.crossfade_rate = 0.14

        # Persistent 2nd-order resonant low-pass filter state (stereo)
        self._sos = _biquad_lp_sos(self.cutoff_hz, self.q, self.sr)
        self._zi = np.zeros((1, 2, 2), dtype=np.float64)

    def render_block(self, frames: int) -> np.ndarray:
        """Render `frames` stereo samples with click-free looping and resonant LPF."""
        # 1. Seamless wrap-around read (always advances so all 3 stems stay sample-synced)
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

        # 2. Smooth gain, cutoff (log), and resonance Q
        prev_gain = self.gain
        self.gain += (self.target_gain - self.gain) * self.crossfade_rate

        if prev_gain < 1e-5 and self.target_gain > 1e-5:
            # Snap filter immediately when waking from silence so it hits cleanly on the beat
            self.cutoff_hz = self.target_cutoff_hz
            self.q = self.target_q
            self._sos = _biquad_lp_sos(self.cutoff_hz, self.q, self.sr)
        else:
            log_cur = math.log(max(self.cutoff_hz, 20.0))
            log_tgt = math.log(max(self.target_cutoff_hz, 20.0))
            new_cutoff = math.exp(log_cur + (log_tgt - log_cur) * 0.25)
            new_q = self.q + (self.target_q - self.q) * 0.22
            if abs(new_cutoff - self.cutoff_hz) > 0.4 or abs(new_q - self.q) > 0.005:
                self.cutoff_hz = new_cutoff
                self.q = new_q
                self._sos = _biquad_lp_sos(self.cutoff_hz, self.q, self.sr)

        if prev_gain < 1e-5 and self.gain < 1e-5:
            self._zi.fill(0.0)
            return np.zeros((frames, 2), dtype=np.float32)

        # 3. Real-time Resonant Low-Pass Filter
        filtered, self._zi = signal.sosfilt(self._sos, block, axis=0, zi=self._zi)
        filtered = filtered.astype(np.float32, copy=False)

        # Gentle Q headroom protection so high resonance sings without clipping
        if self.q > 1.2:
            filtered *= 1.0 / (1.0 + 0.09 * (self.q - 1.2))

        # 4. Per-sample gain ramp (eliminates block-boundary clicks)
        gain_ramp = np.linspace(prev_gain, self.gain, frames, dtype=np.float32)[:, None]
        filtered *= gain_ramp

        return filtered


# ==============================================================================
# DECOUPLED MULTI-PERSON ZONE ENGINE
# ==============================================================================


class ZoneStemEngine:
    """
    Decoupled real-time multi-person stem mixer engine.
    Plug in either the Pygame mouse simulator or MediaPipe pose tracking via:
        engine.update_people({pid: {"norm_x": float, "wrist_height": float, "arm_span": float}})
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

        # Resonant LPF Q control (normalized 0..1 -> Q 0.71..10.0; default ~2.0 warm resonance)
        self._resonance_norm = 0.39
        self._resonance_q = _norm_to_q(self._resonance_norm)
        for ch in self.channels:
            ch.q = self._resonance_q
            ch.target_q = self._resonance_q

        # Empty-room & Per-Person Idle breathing state + New-Player Welcome Swell
        self._attract_enabled = True
        self._room_state = "EMPTY"  # "EMPTY", "IDLE", "ACTIVE"
        self._person_last_motion: Dict[Any, float] = {}
        self._person_idle_blend: Dict[Any, float] = {}  # pid -> 0.0 (ACTIVE) .. 1.0 (IDLE)
        self._prev_raw_coords: Dict[Any, Tuple[float, float, float]] = {}
        self._known_pids: set = set()
        # Per-stem organic 'Filter Bloom' activation pulse (0.0 -> 1.0 -> 0.0 over ~0.85s)
        self._stem_bloom_start: List[float] = [-10.0, -10.0, -10.0]
        # Visual ripple events for GUI: list of (pid, trigger_time)
        self._activation_ripples: List[Tuple[Any, float]] = []

        # Raw latest norm_x per person (for zero-lag fixed-zone border switching)
        self._raw_x: Dict[Any, float] = {}
        # Smoothed per-person state: pid -> dict
        self._smooth_people: Dict[Any, Dict[str, float]] = {}
        # Persistent stem ownership for Dynamic Zones: pid -> stem_idx (0, 1, 2)
        self._assignments: Dict[Any, int] = {}
        self._tethered_pairs: List[Tuple[Any, Any]] = []
        self._person_telemetry: Dict[Any, Dict[str, Any]] = {}

        # Dynamic visual zone dividers (x between A|B and B|C)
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
        if mode not in (MODE_FIXED, MODE_DYNAMIC):
            raise ValueError(f"Unsupported mode: {mode}")
        with self._lock:
            if self._mode != mode:
                self._mode = mode
                self._swap_crossfade_until = time.monotonic() + 0.45

    def toggle_mode(self) -> str:
        with self._lock:
            self._mode = MODE_FIXED if self._mode == MODE_DYNAMIC else MODE_DYNAMIC
            self._swap_crossfade_until = time.monotonic() + 0.45
            return self._mode

    @property
    def muted(self) -> bool:
        with self._lock:
            return self._muted

    def set_muted(self, muted: bool) -> None:
        with self._lock:
            self._muted = bool(muted)

    def set_resonance(self, res_norm: float) -> None:
        """Set normalized LPF resonance (0.0 -> Q=0.71 neutral, 1.0 -> Q=10.0 singing peak)."""
        with self._lock:
            self._resonance_norm = _clamp(float(res_norm))
            self._resonance_q = _norm_to_q(self._resonance_norm)
            for ch in self.channels:
                ch.target_q = self._resonance_q

    def set_attract_enabled(self, enabled: bool) -> bool:
        with self._lock:
            self._attract_enabled = bool(enabled)
            return self._attract_enabled

    def _trigger_activation_bloom(self, pid: Any, x: float, now: float) -> None:
        """Trigger an organic musical filter-and-volume bloom on the player's own stem."""
        zone = _zone_for_x(x)
        self._stem_bloom_start[zone] = now
        self._activation_ripples.append((pid, now))

    def reset(self) -> None:
        with self._lock:
            self._known_pids.clear()
            self._activation_ripples.clear()
        self.update_people({})

    def update_people(self, people_dict: Dict[Any, Dict[str, float]]) -> None:
        """
        Normalized input contract (0.0 - 1.0 floats) matching pose_tracker.py:
            people_dict = {
                person_id: {
                    "norm_x": float,
                    "wrist_height": float,
                    "arm_span": float,
                },
                ...
            }
        """
        now = time.monotonic()
        with self._lock:
            active_ids = list(people_dict.keys())
            for pid in list(self._smooth_people.keys()):
                if pid not in people_dict:
                    del self._smooth_people[pid]
                    self._raw_x.pop(pid, None)
                    self._person_last_motion.pop(pid, None)
                    self._person_idle_blend.pop(pid, None)
                    self._prev_raw_coords.pop(pid, None)
            for pid in list(self._assignments.keys()):
                if pid not in people_dict:
                    del self._assignments[pid]

            for pid, raw in people_dict.items():
                rx = _clamp(float(raw.get("norm_x", raw.get("x", 0.5))))
                ry = _clamp(float(raw.get("wrist_height", raw.get("y", 0.5))))
                rs = _clamp(float(raw.get("arm_span", raw.get("scale", 0.5))))
                self._raw_x[pid] = rx

                if pid not in self._smooth_people:
                    self._smooth_people[pid] = {
                        "norm_x": rx,
                        "wrist_height": ry,
                        "arm_span": rs,
                    }
                else:
                    prev = self._smooth_people[pid]
                    prev["norm_x"] = prev["norm_x"] * SMOOTH_PREV + rx * SMOOTH_NEW
                    prev["wrist_height"] = prev["wrist_height"] * SMOOTH_PREV + ry * SMOOTH_NEW
                    prev["arm_span"] = prev["arm_span"] * SMOOTH_PREV + rs * SMOOTH_NEW

            # Group Spatial Spread (for 2+ people)
            if len(active_ids) >= 2:
                xs = [self._smooth_people[pid]["norm_x"] for pid in active_ids]
                raw_spread = _clamp(max(xs) - min(xs))
                self._spatial_spread = self._spatial_spread * SMOOTH_PREV + raw_spread * SMOOTH_NEW
                self._target_width = 0.60 + 0.95 * self._spatial_spread
                self._target_warmth = 1.0 + 0.12 * (1.0 - self._spatial_spread)
            else:
                self._spatial_spread = self._spatial_spread * SMOOTH_PREV + 0.5 * SMOOTH_NEW
                self._target_width = 1.0
                self._target_warmth = 1.0

            self._tethered_pairs = []
            self._person_telemetry = {}
            self._zones_are_dynamic = False
            target_bounds = (1.0 / 3.0, 2.0 / 3.0)

            for ch in self.channels:
                ch.target_q = self._resonance_q

            # Detect newly tracked players -> trigger clean Welcome Volume Swell on their stem!
            current_pids = set(active_ids)
            new_pids = current_pids - self._known_pids
            for pid in new_pids:
                self._trigger_activation_bloom(pid, self._raw_x.get(pid, 0.5), now)
                self._person_last_motion[pid] = now
                self._person_idle_blend[pid] = 0.0
            self._known_pids = current_pids
            # Prune expired visual ripples (>0.7s old)
            self._activation_ripples = [(p, t) for (p, t) in self._activation_ripples if now - t < 0.7]

            # Shared Empty / Idle breathing glow parameters
            breath = 0.5 + 0.5 * math.sin(now * 0.80)
            idle_gain = (0.20 + 0.08 * breath) if self._attract_enabled else 0.0
            idle_cutoff = 260.0 + 110.0 * breath

            if not active_ids:
                self._prev_raw_coords.clear()
                self._person_last_motion.clear()
                self._person_idle_blend.clear()
                for ch in self.channels:
                    ch.target_gain = idle_gain
                    ch.target_cutoff_hz = idle_cutoff
                    ch.target_q = 1.15
                    ch.crossfade_rate = 0.05
                self._room_state = "EMPTY" if self._attract_enabled else "SILENT"
                self._smooth_zone_bounds(target_bounds)
                return

            # Track per-person motion independently (each person has their own ACTIVE vs IDLE state!)
            any_active = False
            for pid in active_ids:
                cur_c = (
                    self._raw_x.get(pid, 0.5),
                    float(people_dict[pid].get("wrist_height", 0.5)),
                    float(people_dict[pid].get("arm_span", 0.5)),
                )
                prev_c = self._prev_raw_coords.get(pid)
                moved = (pid in new_pids) or (prev_c is None) or any(abs(a - b) > 0.003 for a, b in zip(cur_c, prev_c))
                self._prev_raw_coords[pid] = cur_c
                if moved:
                    self._person_last_motion[pid] = now
                still_s = now - self._person_last_motion.get(pid, now)
                prev_ib = self._person_idle_blend.get(pid, 0.0)
                if still_s < 1.8:
                    any_active = True
                    self._person_idle_blend[pid] = max(0.0, prev_ib - 0.16)
                else:
                    self._person_idle_blend[pid] = min(1.0, prev_ib + 0.02)

            self._room_state = "ACTIVE" if any_active else "IDLE"

            if self._mode == MODE_FIXED:
                self._apply_fixed_zones(active_ids)
                self._smooth_zone_bounds(target_bounds)
            else:
                target_bounds = self._apply_tethered_zones(active_ids, now)
                self._smooth_zone_bounds(target_bounds)

            # Apply per-person IDLE blend strictly to each person's own stem(s)!
            for pid, tel in self._person_telemetry.items():
                tel["is_idle"] = self._person_idle_blend.get(pid, 0.0) > 0.25

            for s_idx, ch in enumerate(self.channels):
                # Compute weighted idle blend for this stem from the person(s) controlling it
                w_total = 0.0
                ib_weighted = 0.0
                for pid, tel in self._person_telemetry.items():
                    w = tel["weights"][s_idx]
                    if w > 1e-4:
                        w_total += w
                        ib_weighted += w * self._person_idle_blend.get(pid, 0.0)

                if w_total > 1e-4:
                    ib = ib_weighted / w_total
                    if ib > 0.005:
                        ch.target_gain = ch.target_gain * (1.0 - ib) + idle_gain * ib
                        log_cur = math.log(max(ch.target_cutoff_hz, 80.0))
                        log_idle = math.log(idle_cutoff)
                        ch.target_cutoff_hz = math.exp(log_cur + (log_idle - log_cur) * ib)
                        ch.target_q = self._resonance_q * (1.0 - ib) + 1.15 * ib
                elif not any_active:
                    # If every person in the room is idle, unoccupied stems also blend softly into the idle bed
                    min_ib = min(self._person_idle_blend.values()) if self._person_idle_blend else 1.0
                    ch.target_gain = idle_gain * min_ib
                    ch.target_cutoff_hz = idle_cutoff
                    ch.target_q = 1.15

            # Apply clean Welcome Volume Swell on newly activated stem (~0.9s)
            # so you clearly hear "this is the new stem" (with subtle duck on the other stems)
            any_bloom = 0.0
            bloom_envs = [0.0, 0.0, 0.0]
            for s_idx in range(3):
                age = now - self._stem_bloom_start[s_idx]
                if 0.0 <= age < 0.90:
                    # Smooth 0.16s swell in, 0.74s gentle settle
                    env = (age / 0.16) if age < 0.16 else max(0.0, 1.0 - (age - 0.16) / 0.74) ** 1.5
                    bloom_envs[s_idx] = env
                    if env > any_bloom:
                        any_bloom = env

            if any_bloom > 0.005:
                for s_idx, ch in enumerate(self.channels):
                    env = bloom_envs[s_idx]
                    if env > 0.005:
                        # Bring the newly activated stem cleanly to the foreground
                        ch.target_gain = max(ch.target_gain, 0.25 + 0.72 * env)
                        ch.target_cutoff_hz = max(ch.target_cutoff_hz, 400.0 * ((8000.0 / 400.0) ** env))
                        ch.target_q = ch.target_q * (1.0 - env) + 0.71 * env
                        ch.crossfade_rate = max(ch.crossfade_rate, 0.30)
                    else:
                        # Subtle spotlight duck (~20%) on other stems during the welcome swell
                        ch.target_gain *= (1.0 - 0.22 * any_bloom)

    def _smooth_zone_bounds(self, target: Tuple[float, float]) -> None:
        self._zone_bounds[0] = self._zone_bounds[0] * 0.80 + target[0] * 0.20
        self._zone_bounds[1] = self._zone_bounds[1] * 0.80 + target[1] * 0.20

    def _zone_weights(self, x: float) -> Tuple[float, float, float]:
        """Zero bleed inside each zone with a narrow raised-cosine border crossfade."""
        fade = 0.045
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
        """Mode 1: Fixed Zones (zero bleed inside zones, snappy border crossfade)."""
        stem_weight_sum = [0.0, 0.0, 0.0]
        stem_gain_accum = [0.0, 0.0, 0.0]
        stem_log_cutoff_num = [0.0, 0.0, 0.0]

        for pid in active_ids:
            p = self._smooth_people[pid]
            zone_x = self._raw_x.get(pid, p["norm_x"])
            weights = self._zone_weights(zone_x)
            cutoff_hz = _scale_to_cutoff_hz(p["arm_span"])
            wy = _clamp((p["wrist_height"] - 0.02) / 0.98)
            person_vol = wy ** 1.2
            primary_stem = int(max(range(3), key=lambda i: weights[i]))
            self._assignments[pid] = primary_stem

            self._person_telemetry[pid] = {
                "norm_x": p["norm_x"],
                "wrist_height": p["wrist_height"],
                "arm_span": p["arm_span"],
                "volume": person_vol,
                "stem_idx": primary_stem,
                "stem_label": STEM_LABELS[primary_stem],
                "cutoff_hz": cutoff_hz,
                "q": self._resonance_q,
                "lock_state": MODE_FIXED,
                "weights": weights,
            }

            for s_idx in range(3):
                w = weights[s_idx]
                if w > 1e-4:
                    contrib = person_vol * w
                    stem_gain_accum[s_idx] = 1.0 - (1.0 - stem_gain_accum[s_idx]) * (1.0 - contrib)
                    stem_weight_sum[s_idx] += w
                    stem_log_cutoff_num[s_idx] += w * math.log(cutoff_hz)

        for s_idx, ch in enumerate(self.channels):
            w_sum = stem_weight_sum[s_idx]
            ch.crossfade_rate = 0.85
            if w_sum > 1e-4:
                ch.target_gain = _clamp(stem_gain_accum[s_idx])
                ch.target_cutoff_hz = math.exp(stem_log_cutoff_num[s_idx] / w_sum)
            else:
                ch.target_gain = 0.0

    def _apply_tethered_zones(self, active_ids: List[Any], now: float) -> Tuple[float, float]:
        """Mode 2: Dynamic Zones ("Tethered Zones")."""
        fixed_bounds = (1.0 / 3.0, 2.0 / 3.0)
        n_people = len(active_ids)

        if n_people == 1:
            self._apply_fixed_zones(active_ids)
            return fixed_bounds

        for pid in active_ids:
            if pid not in self._assignments:
                x = self._smooth_people[pid]["norm_x"]
                taken = set(self._assignments.values())
                free_zones = [z for z in (0, 1, 2) if z not in taken]
                if free_zones:
                    self._assignments[pid] = min(free_zones, key=lambda z: abs(x - ZONE_CENTERS[z]))
                else:
                    self._assignments[pid] = _zone_for_x(x)

        occupied = set(self._assignments[pid] for pid in active_ids)

        # 2 people in non-adjacent Left (0) + Right (2) -> stay FIXED until one steps into Middle
        if n_people == 2 and occupied == {0, 2}:
            p_left = next(pid for pid in active_ids if self._assignments[pid] == 0)
            p_right = next(pid for pid in active_ids if self._assignments[pid] == 2)
            xl = self._smooth_people[p_left]["norm_x"]
            xr = self._smooth_people[p_right]["norm_x"]

            if 0.35 <= xl <= 0.65 and not (0.35 <= xr <= 0.65):
                self._assignments[p_left] = 1
                occupied = {1, 2}
                self._swap_crossfade_until = now + 0.50
            elif 0.35 <= xr <= 0.65 and not (0.35 <= xl <= 0.65):
                self._assignments[p_right] = 1
                occupied = {0, 1}
                self._swap_crossfade_until = now + 0.50
            elif xl > xr + 0.03:
                self._assignments[p_left], self._assignments[p_right] = 2, 0
                self._swap_crossfade_until = now + 0.50
            else:
                self._apply_fixed_zones(active_ids)
                self._assignments[p_left] = 0
                self._assignments[p_right] = 2
                return fixed_bounds

        # Crossing left <-> right smoothly exchanges stems (~0.5s crossfade)
        ordered_by_stem = sorted(active_ids, key=lambda pid: self._assignments[pid])
        swapped = False
        for i in range(len(ordered_by_stem) - 1):
            pid_a = ordered_by_stem[i]
            pid_b = ordered_by_stem[i + 1]
            if self._smooth_people[pid_a]["norm_x"] > self._smooth_people[pid_b]["norm_x"] + 0.025:
                self._assignments[pid_a], self._assignments[pid_b] = (
                    self._assignments[pid_b],
                    self._assignments[pid_a],
                )
                swapped = True
        if swapped:
            self._swap_crossfade_until = now + 0.50

        # Allow stepping into an unoccupied outer zone when 2 people are tethered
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

        # Record tethered adjacent pairs for visual aura
        self._zones_are_dynamic = True
        ordered_by_stem = sorted(active_ids, key=lambda pid: self._assignments[pid])
        for i in range(len(ordered_by_stem) - 1):
            pid_a = ordered_by_stem[i]
            pid_b = ordered_by_stem[i + 1]
            if abs(self._assignments[pid_a] - self._assignments[pid_b]) == 1:
                self._tethered_pairs.append((pid_a, pid_b))

        # Dynamic Voronoi-style visual zone boundaries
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
        else:
            xa = self._smooth_people[assigned_stems[0]]["norm_x"]
            xb = self._smooth_people[assigned_stems[1]]["norm_x"]
            xc = self._smooth_people[assigned_stems[2]]["norm_x"]
            div1 = _clamp(0.5 * (xa + xb), 0.10, 0.80)
            div2 = _clamp(0.5 * (xb + xc), div1 + 0.10, 0.90)
            target_bounds = (div1, div2)

        is_crossfading = now < self._swap_crossfade_until
        xfade_rate = 0.055 if is_crossfading else 0.18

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

                weights = [0.0, 0.0, 0.0]
                weights[s_idx] = 1.0
                self._person_telemetry[pid] = {
                    "norm_x": p["norm_x"],
                    "wrist_height": p["wrist_height"],
                    "arm_span": p["arm_span"],
                    "volume": person_vol,
                    "stem_idx": s_idx,
                    "stem_label": STEM_LABELS[s_idx],
                    "cutoff_hz": cutoff_hz,
                    "q": self._resonance_q,
                    "lock_state": "TETHERED",
                    "weights": tuple(weights),
                }
            else:
                ch.target_gain = 0.0

        return target_bounds

    # ------------------------------------------------------------------
    # Telemetry Snapshot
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
                    "q": self.channels[i].q,
                }
                for i in range(3)
            ]
            return {
                "mode": self._mode,
                "muted": self._muted,
                "loaded_wavs": self.loaded_wavs,
                "source_label": self.source_label,
                "latency_ms": self.output_latency_ms,
                "resonance_norm": self._resonance_norm,
                "resonance_q": self._resonance_q,
                "attract_enabled": self._attract_enabled,
                "room_state": self._room_state,
                "activation_ripples": list(self._activation_ripples),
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

        mix *= self._master_gain
        np.tanh(mix, out=mix)
        outdata[:] = mix
        self.master_peak = float(np.max(np.abs(mix)))

    def start(self) -> bool:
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
# INTERACTIVE 2D ROOM GUI + RIGHT PARAMETER SIDEBAR (PYGAME)
# ==============================================================================


class RoomGUI:
    """Dark-themed interactive 2D room simulator with a clear right-hand Parameter Overview panel."""

    WIDTH = 1360
    HEIGHT = 760
    TOP_BAR_H = 66
    SIDEBAR_W = 356
    STAGE_PAD = 18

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
    RES_COL = (110, 195, 245)

    def __init__(self, engine: ZoneStemEngine) -> None:
        import pygame

        self.pg = pygame
        self.engine = engine

        pygame.init()
        pygame.display.set_caption("Stem Mixer Simulator — Multi-Person Zones")
        self.screen = pygame.display.set_mode((self.WIDTH, self.HEIGHT))
        self.clock = pygame.time.Clock()

        self.font_title = pygame.font.SysFont("segoeui,arial,sans-serif", 20, bold=True)
        self.font_sub = pygame.font.SysFont("segoeui,arial,sans-serif", 13)
        self.font_btn = pygame.font.SysFont("segoeui,arial,sans-serif", 14, bold=True)
        self.font_zone = pygame.font.SysFont("segoeui,arial,sans-serif", 15, bold=True)
        self.font_sec = pygame.font.SysFont("segoeui,arial,sans-serif", 13, bold=True)
        self.font_mono = pygame.font.SysFont("consolas,couriernew,monospace", 13)
        self.font_mono_sm = pygame.font.SysFont("consolas,couriernew,monospace", 12)
        self.font_dot = pygame.font.SysFont("segoeui,arial,sans-serif", 13, bold=True)

        # Stage canvas on the left
        self.stage_rect = pygame.Rect(
            self.STAGE_PAD,
            self.TOP_BAR_H + self.STAGE_PAD,
            self.WIDTH - self.SIDEBAR_W - 2 * self.STAGE_PAD,
            self.HEIGHT - self.TOP_BAR_H - 2 * self.STAGE_PAD,
        )

        # Right-hand Parameter Overview sidebar
        self.sidebar_rect = pygame.Rect(
            self.WIDTH - self.SIDEBAR_W,
            self.TOP_BAR_H,
            self.SIDEBAR_W,
            self.HEIGHT - self.TOP_BAR_H,
        )

        # Top bar buttons
        mid_stage_x = self.stage_rect.centerx
        self.btn_mode_fixed = pygame.Rect(mid_stage_x - 165, 14, 160, 38)
        self.btn_mode_dynamic = pygame.Rect(mid_stage_x + 5, 14, 160, 38)
        self.btn_mute = pygame.Rect(self.WIDTH - 114, 14, 92, 38)

        # Sidebar interactive Resonance (Q) slider, Attract toggle & Reset button
        sb_x = self.sidebar_rect.left + 16
        sb_w = self.SIDEBAR_W - 32
        self.res_slider_rect = pygame.Rect(sb_x + 12, self.TOP_BAR_H + 178, sb_w - 24, 18)
        self.btn_attract = pygame.Rect(sb_x, self.HEIGHT - 94, sb_w, 34)
        self.btn_reset = pygame.Rect(sb_x, self.HEIGHT - 52, sb_w, 36)

        # Simulated people state: pid ("P1", "P2", "P3") -> raw dict
        self.people: Dict[str, Dict[str, float]] = {}
        self.dragging_pid: Optional[str] = None
        self.dragging_res = False
        self.hovered_pid: Optional[str] = None
        self.selected_pid: Optional[str] = None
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

    def _dot_radius(self, arm_span: float) -> int:
        return int(round(18 + _clamp(arm_span) * 24))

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

    def _apply_res_slider(self, mx: int) -> None:
        norm = _clamp((mx - self.res_slider_rect.left) / max(1, self.res_slider_rect.width))
        self.engine.set_resonance(norm)

    # ------------------------------------------------------------------
    # Event Handling & Update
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
                elif ev.key == pg.K_a:
                    st = self.engine.get_state()
                    self.engine.set_attract_enabled(not st["attract_enabled"])
                elif ev.key == pg.K_LEFTBRACKET:
                    st = self.engine.get_state()
                    self.engine.set_resonance(st["resonance_norm"] - 0.08)
                elif ev.key == pg.K_RIGHTBRACKET:
                    st = self.engine.get_state()
                    self.engine.set_resonance(st["resonance_norm"] + 0.08)

            elif ev.type == pg.MOUSEBUTTONDOWN:
                if ev.button == 1:
                    if self.btn_mode_fixed.collidepoint(ev.pos):
                        self.engine.set_mode(MODE_FIXED)
                    elif self.btn_mode_dynamic.collidepoint(ev.pos):
                        self.engine.set_mode(MODE_DYNAMIC)
                    elif self.btn_mute.collidepoint(ev.pos):
                        self.engine.set_muted(not self.engine.muted)
                    elif self.btn_reset.collidepoint(ev.pos):
                        self._reset_room()
                    elif self.btn_attract.collidepoint(ev.pos):
                        st = self.engine.get_state()
                        self.engine.set_attract_enabled(not st["attract_enabled"])
                    elif self.res_slider_rect.inflate(10, 16).collidepoint(ev.pos):
                        self.dragging_res = True
                        self._apply_res_slider(ev.pos[0])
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
                                }
                                self.dragging_pid = new_pid
                                self.selected_pid = new_pid

                elif ev.button == 3:
                    hit = self._person_at_pos(ev.pos)
                    if hit is not None:
                        del self.people[hit]
                        if self.dragging_pid == hit:
                            self.dragging_pid = None
                        if self.selected_pid == hit:
                            self.selected_pid = None

            elif ev.type == pg.MOUSEBUTTONUP:
                if ev.button == 1:
                    self.dragging_pid = None
                    self.dragging_res = False

            elif ev.type == pg.MOUSEMOTION:
                self.hovered_pid = self._person_at_pos(ev.pos)
                if self.dragging_res:
                    self._apply_res_slider(ev.pos[0])
                elif self.dragging_pid is not None and self.dragging_pid in self.people:
                    nx, ny = self._px_to_norm(*ev.pos)
                    self.people[self.dragging_pid]["norm_x"] = nx
                    self.people[self.dragging_pid]["wrist_height"] = ny

            elif ev.type == pg.MOUSEWHEEL:
                mpos = pg.mouse.get_pos()
                if self.res_slider_rect.inflate(24, 30).collidepoint(mpos):
                    st = self.engine.get_state()
                    self.engine.set_resonance(st["resonance_norm"] + ev.y * 0.05)
                else:
                    target = self.hovered_pid or self.dragging_pid or self.selected_pid
                    if target is not None and target in self.people:
                        self.people[target]["arm_span"] = _clamp(self.people[target]["arm_span"] + ev.y * 0.06)

        return True

    def _reset_room(self) -> None:
        self.people.clear()
        self.dragging_pid = None
        self.hovered_pid = None
        self.selected_pid = None
        self.engine.reset()

    def _update_simulation(self, dt: float) -> None:
        self._anim_t += dt

        keys = self.pg.key.get_pressed()
        target = self.hovered_pid or self.dragging_pid or self.selected_pid
        if target is not None and target in self.people:
            if keys[self.pg.K_EQUALS] or keys[self.pg.K_PLUS] or keys[self.pg.K_KP_PLUS]:
                self.people[target]["arm_span"] = _clamp(self.people[target]["arm_span"] + 0.75 * dt)
            if keys[self.pg.K_MINUS] or keys[self.pg.K_KP_MINUS]:
                self.people[target]["arm_span"] = _clamp(self.people[target]["arm_span"] - 0.75 * dt)

        self.engine.update_people(self.people)

    # ------------------------------------------------------------------
    # Rendering
    # ------------------------------------------------------------------

    def _draw_top_bar(self, state: Dict[str, Any]) -> None:
        pg = self.pg
        pg.draw.rect(self.screen, self.PANEL_BG, (0, 0, self.WIDTH, self.TOP_BAR_H))
        pg.draw.line(self.screen, self.BORDER, (0, self.TOP_BAR_H), (self.WIDTH, self.TOP_BAR_H), 1)

        title = self.font_title.render("STEM MIXER SIMULATOR", True, self.TEXT_MAIN)
        self.screen.blit(title, (22, 12))

        wav_n = state["loaded_wavs"]
        src_lbl = state["source_label"]
        src_txt = (
            f"{src_lbl} ({wav_n} WAV stems)  ·  WASAPI {state['latency_ms']:.0f} ms"
            if wav_n == 3
            else f"{src_lbl}  ·  {state['latency_ms']:.0f} ms"
        )
        if state["audio_error"]:
            src_txt = f"Audio Error: {state['audio_error'][:40]}"
        self.screen.blit(self.font_sub.render(src_txt, True, self.TEXT_DIM), (22, 38))

        mode = state["mode"]
        for rect, label, is_active, accent in (
            (self.btn_mode_fixed, "Fixed Zones", mode == MODE_FIXED, self.BADGE_FIXED),
            (self.btn_mode_dynamic, "Dynamic Zones", mode == MODE_DYNAMIC, self.BADGE_TETHERED),
        ):
            fill = accent if is_active else self.CARD_BG
            txt_col = (14, 17, 23) if is_active else self.TEXT_DIM
            pg.draw.rect(self.screen, fill, rect, border_radius=8)
            if not is_active:
                pg.draw.rect(self.screen, self.BORDER, rect, width=1, border_radius=8)
            surf = self.font_btn.render(label, True, txt_col)
            self.screen.blit(surf, surf.get_rect(center=rect.center))

        muted = state["muted"]
        mute_fill = (195, 72, 72) if muted else self.CARD_BG
        pg.draw.rect(self.screen, mute_fill, self.btn_mute, border_radius=8)
        pg.draw.rect(self.screen, self.BORDER, self.btn_mute, width=1, border_radius=8)
        m_txt = self.font_btn.render("MUTED" if muted else "AUDIO ON", True, self.TEXT_MAIN)
        self.screen.blit(m_txt, m_txt.get_rect(center=self.btn_mute.center))

    def _draw_stage(self, state: Dict[str, Any]) -> None:
        pg = self.pg
        r = self.stage_rect

        pg.draw.rect(self.screen, (17, 21, 29), r, border_radius=12)

        # 3 translucent zone bands using live (possibly dynamic) boundaries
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

            bar_h = int(r.height * _clamp(st["gain"]) * 0.85)
            if bar_h > 2:
                pg.draw.rect(zone_surf, (*col, 24), (x0 + 4, r.height - bar_h, max(1, w - 8), bar_h))

        self.screen.blit(zone_surf, r.topleft)

        # Horizontal volume reference grid
        for frac in (0.25, 0.5, 0.75):
            gy = int(r.bottom - frac * r.height)
            pg.draw.line(self.screen, (32, 39, 52), (r.left + 8, gy), (r.right - 8, gy), 1)

        # Zone divider lines
        for div_norm in (div1, div2):
            dx = int(round(r.left + div_norm * r.width))
            if is_dynamic:
                div_surf = pg.Surface((16, r.height), pg.SRCALPHA)
                pg.draw.line(div_surf, (232, 175, 68, 55), (8, 8), (8, r.height - 8), 8)
                pg.draw.line(div_surf, (250, 210, 115, 200), (8, 8), (8, r.height - 8), 2)
                self.screen.blit(div_surf, (dx - 8, r.top))
                mid_y = r.centery
                pg.draw.circle(self.screen, (30, 36, 48), (dx, mid_y), 9)
                pg.draw.circle(self.screen, self.BADGE_TETHERED, (dx, mid_y), 9, width=2)
                pg.draw.polygon(self.screen, self.BADGE_TETHERED, [(dx - 5, mid_y), (dx - 2, mid_y - 3), (dx - 2, mid_y + 3)])
                pg.draw.polygon(self.screen, self.BADGE_TETHERED, [(dx + 5, mid_y), (dx + 2, mid_y - 3), (dx + 2, mid_y + 3)])
            else:
                for y_seg in range(r.top + 12, r.bottom - 12, 14):
                    pg.draw.line(self.screen, (58, 69, 88), (dx, y_seg), (dx, min(y_seg + 7, r.bottom - 12)), 1)

        # Zone headers centered inside each dynamic band
        for i in range(3):
            st = state["stems"][i]
            col = self.STEM_COLORS[i]
            z_left = edges_norm[i]
            z_right = edges_norm[i + 1]
            width_pct = int(round((z_right - z_left) * 100))
            cx = int(round(r.left + 0.5 * (z_left + z_right) * r.width))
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

        # Connecting aura for tethered adjacent pairs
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

        # Person dots
        dot_overlay = pg.Surface((r.width, r.height), pg.SRCALPHA)
        for pid, p_raw in self.people.items():
            tel = people_tel.get(pid)
            px, py = self._norm_to_px(p_raw["norm_x"], p_raw["wrist_height"])
            lx, ly = px - r.left, py - r.top
            stem_idx = tel["stem_idx"] if tel else _zone_for_x(p_raw["norm_x"])
            col = self.STEM_COLORS[stem_idx]
            arm_span = tel["arm_span"] if tel else p_raw["arm_span"]
            rad = self._dot_radius(arm_span)

            halo_rad = rad + 10
            pg.draw.circle(dot_overlay, (*col, 38), (lx, ly), halo_rad)
            pg.draw.circle(dot_overlay, (*col, 110), (lx, ly), halo_rad, width=2)

            if tel and tel["lock_state"] == "TETHERED":
                pg.draw.circle(dot_overlay, (*self.BADGE_TETHERED, 190), (lx, ly), rad + 4, width=2)

            pg.draw.circle(dot_overlay, (*col, 230), (lx, ly), rad)
            if pid in (self.hovered_pid, self.dragging_pid):
                pg.draw.circle(dot_overlay, (255, 255, 255, 235), (lx, ly), rad + 2, width=2)

        # Expanding activation ripple rings when a new player is tracked
        now_t = time.monotonic()
        for r_pid, r_t0 in state["activation_ripples"]:
            if r_pid in self.people:
                age = (now_t - r_t0) / 0.65
                if 0.0 <= age < 1.0:
                    p_raw = self.people[r_pid]
                    px, py = self._norm_to_px(p_raw["norm_x"], p_raw["wrist_height"])
                    lx, ly = px - r.left, py - r.top
                    stem_idx = people_tel[r_pid]["stem_idx"] if r_pid in people_tel else _zone_for_x(p_raw["norm_x"])
                    rcol = self.STEM_COLORS[stem_idx]
                    rip_r = int(24 + age * 82)
                    alpha = int((1.0 - age) * 210)
                    pg.draw.circle(dot_overlay, (*rcol, alpha), (lx, ly), rip_r, width=3)

        self.screen.blit(dot_overlay, r.topleft)

        # Simple person labels: "P1", "P2", "P3"
        for pid, p_raw in self.people.items():
            px, py = self._norm_to_px(p_raw["norm_x"], p_raw["wrist_height"])
            lbl = self.font_dot.render(pid, True, (14, 17, 23))
            self.screen.blit(lbl, lbl.get_rect(center=(px, py)))

        if not self.people:
            hint = self.font_zone.render(
                "Click anywhere in the room to spawn a person (up to 3)", True, self.TEXT_DIM
            )
            self.screen.blit(hint, hint.get_rect(center=r.center))

        help_str = (
            "Click empty: Spawn (max 3)   |   Drag: norm_x & wrist_height   |   "
            "Scroll / +/-: arm_span (LPF)   |   Right-click: Remove   |   Tab: Mode"
        )
        h_surf = self.font_sub.render(help_str, True, self.TEXT_MUTED)
        self.screen.blit(h_surf, h_surf.get_rect(midbottom=(r.centerx, r.bottom - 8)))

        pg.draw.rect(self.screen, self.BORDER, r, width=1, border_radius=12)

    def _draw_sidebar(self, state: Dict[str, Any]) -> None:
        pg = self.pg
        sb = self.sidebar_rect
        pg.draw.rect(self.screen, self.PANEL_BG, sb)
        pg.draw.line(self.screen, self.BORDER, (sb.left, sb.top), (sb.left, sb.bottom), 1)

        sx = sb.left + 16
        sw = sb.width - 32
        y = sb.top + 14

        # 1. PARAMETER MAPPING OVERVIEW CARD
        map_h = 122
        map_rect = pg.Rect(sx, y, sw, map_h)
        pg.draw.rect(self.screen, self.CARD_BG, map_rect, border_radius=10)
        pg.draw.rect(self.screen, self.BORDER, map_rect, width=1, border_radius=10)
        self.screen.blit(self.font_sec.render("ACTIVE PARAMETER MAPPING", True, self.TEXT_MAIN), (sx + 12, y + 10))

        rows = (
            ("norm_x", "Zone / Stem (A, B, C)"),
            ("wrist_height", "Stem Volume (0–100%)"),
            ("arm_span", "LPF Cutoff (150–8000 Hz)"),
            ("2+ Spread", "Stereo Width & Warmth"),
        )
        ry = y + 34
        for src, dst in rows:
            self.screen.blit(self.font_mono_sm.render(src, True, self.RES_COL), (sx + 12, ry))
            self.screen.blit(self.font_mono_sm.render("→ " + dst, True, self.TEXT_DIM), (sx + 114, ry))
            ry += 20

        # 2. FILTER RESONANCE (Q) CONTROL CARD
        y += map_h + 12
        res_h = 74
        res_rect = pg.Rect(sx, y, sw, res_h)
        pg.draw.rect(self.screen, self.CARD_BG, res_rect, border_radius=10)
        pg.draw.rect(self.screen, self.BORDER, res_rect, width=1, border_radius=10)

        q_val = state["resonance_q"]
        r_norm = state["resonance_norm"]
        self.screen.blit(self.font_sec.render("LPF RESONANCE (Q)", True, self.TEXT_MAIN), (sx + 12, y + 10))
        q_lbl = self.font_mono.render(f"Q = {q_val:.2f}", True, self.RES_COL)
        self.screen.blit(q_lbl, (sx + sw - q_lbl.get_width() - 12, y + 9))

        self.res_slider_rect = pg.Rect(sx + 12, y + 40, sw - 24, 16)
        track = pg.Rect(self.res_slider_rect.left, self.res_slider_rect.centery - 4, self.res_slider_rect.width, 8)
        pg.draw.rect(self.screen, (16, 20, 28), track, border_radius=4)
        fw = max(2, int(round(track.width * _clamp(r_norm))))
        pg.draw.rect(self.screen, self.RES_COL, (track.left, track.top, fw, track.height), border_radius=4)
        tx = int(round(track.left + track.width * _clamp(r_norm)))
        pg.draw.circle(self.screen, (255, 255, 255) if self.dragging_res else self.RES_COL, (tx, track.centery), 8)
        pg.draw.circle(self.screen, (14, 17, 23), (tx, track.centery), 3)

        # 3. PER-PERSON LIVE TELEMETRY CARDS (P1, P2, P3)
        y += res_h + 10
        people_tel = state["people"]
        card_h = 98
        for pid in ("P1", "P2", "P3"):
            c_rect = pg.Rect(sx, y, sw, card_h)
            pg.draw.rect(self.screen, self.CARD_BG, c_rect, border_radius=10)
            pg.draw.rect(self.screen, self.BORDER, c_rect, width=1, border_radius=10)

            tel = people_tel.get(pid)
            if tel is None:
                self.screen.blit(self.font_btn.render(f"{pid}  —  Empty", True, self.TEXT_MUTED), (sx + 12, y + 10))
                self.screen.blit(self.font_mono_sm.render("Click room to spawn", True, self.TEXT_MUTED), (sx + 12, y + 36))
            else:
                col = self.STEM_COLORS[tel["stem_idx"]]
                lock_state = tel["lock_state"]
                is_p_idle = tel.get("is_idle", False)
                badge_col = self.BADGE_TETHERED if lock_state == "TETHERED" else self.BADGE_FIXED

                title_str = f"{pid} · STEM {tel['stem_label']}" + (" (IDLE)" if is_p_idle else "")
                self.screen.blit(self.font_btn.render(title_str, True, self.TEXT_DIM if is_p_idle else col), (sx + 12, y + 8))
                pill = pg.Rect(sx + sw - 92, y + 7, 80, 20)
                pg.draw.rect(self.screen, badge_col, pill, border_radius=5)
                pt = self.font_mono_sm.render(lock_state, True, (14, 17, 23))
                self.screen.blit(pt, pt.get_rect(center=pill.center))

                line1 = f"norm_x:{tel['norm_x']:.2f}  wrist:{tel['wrist_height']:.2f}  arms:{tel['arm_span']:.2f}"
                self.screen.blit(self.font_mono_sm.render(line1, True, self.TEXT_MAIN), (sx + 12, y + 32))

                vol_pct = int(round(tel["volume"] * 100))
                line2 = f"Vol: {vol_pct:3d}%   |   LPF: {tel['cutoff_hz']:5.0f} Hz"
                self.screen.blit(self.font_mono_sm.render(line2, True, self.TEXT_DIM), (sx + 12, y + 51))

                # Logarithmic cutoff bar
                bar_rect = pg.Rect(sx + 12, y + 74, sw - 24, 10)
                pg.draw.rect(self.screen, (16, 20, 28), bar_rect, border_radius=4)
                frac = math.log(max(tel["cutoff_hz"], MIN_CUTOFF_HZ) / MIN_CUTOFF_HZ) / math.log(MAX_CUTOFF_HZ / MIN_CUTOFF_HZ)
                bw = max(2, int(round(bar_rect.width * _clamp(frac))))
                pg.draw.rect(self.screen, col, (bar_rect.left, bar_rect.top, bw, bar_rect.height), border_radius=4)

            y += card_h + 8

        # 4. ROOM STATE + ATTRACT TOGGLE + RESET BUTTON AT BOTTOM OF SIDEBAR
        r_state = state["room_state"]
        st_col = (110, 210, 170) if r_state == "ATTRACT" else ((232, 175, 68) if r_state == "IDLE" else self.RES_COL)
        n_active = len(people_tel)
        self.screen.blit(self.font_mono_sm.render(f"State: {r_state}  ·  People: {n_active}/3", True, st_col), (sx + 4, self.HEIGHT - 116))

        att_on = state["attract_enabled"]
        pg.draw.rect(self.screen, (24, 58, 48) if att_on else self.CARD_BG, self.btn_attract, border_radius=8)
        pg.draw.rect(self.screen, (68, 192, 178) if att_on else self.BORDER, self.btn_attract, width=1, border_radius=8)
        at = self.font_btn.render("Empty-Room Attract: ON [A]" if att_on else "Empty-Room Attract: OFF [A]", True, self.TEXT_MAIN if att_on else self.TEXT_DIM)
        self.screen.blit(at, at.get_rect(center=self.btn_attract.center))

        pg.draw.rect(self.screen, (52, 62, 82), self.btn_reset, border_radius=8)
        pg.draw.rect(self.screen, self.BORDER, self.btn_reset, width=1, border_radius=8)
        rt = self.font_btn.render("Reset Room [R]", True, self.TEXT_MAIN)
        self.screen.blit(rt, rt.get_rect(center=self.btn_reset.center))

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
            self._draw_sidebar(state)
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
