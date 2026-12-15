"""
2D Audiovisual Modulator & Dual-Mode Studio (v02)
Project Context: Audiovisual Dance Experience (Technical Team Demonstration)

Architecture:
- LowPassAudioEngine: Decoupled real-time audio streamer with dual operational modes:
    * MODE 1 (Ambient Drone + Rhythmic Flutter - 100% Identical to original soundscape_controller):
        - Y-Axis: 4-Pole Low-Pass Filter cutoff (80 Hz deep rumble -> 8000 Hz bright open) + make-up gain
        - X-Axis: Rhythmic Flutter Pulse (0.0 = Smooth Continuous Drone -> 15 Hz with gradual depth modulation)
    * MODE 2 (Sample & Hold Sci-Fi Computer Beeps):
        - Y-Axis: Timbre Low-Pass Cutoff (150 Hz soft/muffled -> 8000 Hz sharp/crystalline)
        - X-Axis: Beep Trigger Speed (2.0 Hz slow pings -> 22.0 Hz fast data stream)
- update_filter(norm_y, norm_x=0.0): Thread-safe decoupled function taking normalized coordinates [0.0 - 1.0]
  with exponential moving average jitter smoothing.
- Technical Demonstration Dashboard: Pygame-based GUI featuring:
  * Top mode switcher ([ Mode 1: Drone + Flutter ] / [ Mode 2: S&H Random Beeps ]) + 'M' key hotkey
  * Central 2D Matrix trackpad showcasing Raw Input vs Smoothed Tracker (1:1 aspect ratio)
  * Dynamic axis labels and quadrant explanations tailored to the active mode
  * Real-time 36-band log FFT spectrum analyzer with -24 dB/oct cutoff marker
  * Mode-specific visualizers (LFO pulse wave in Mode 1; live S&H pitch matrix & LED in Mode 2)
  * Dual-channel Stereo VU Output Meters and MediaPipe handover contract
"""

import os
import sys
import time
import math
import random
import threading
import argparse
from typing import Optional, Tuple, List, Dict, Any

import numpy as np
import soundfile as sf
import sounddevice as sd
from scipy import signal


# ==============================================================================
# AUDIO ENGINE (Decoupled from UI / Camera Input)
# ==============================================================================

class LowPassAudioEngine:
    """
    Decoupled 2D audio engine streaming an ambient audio loop with two switchable modes:
    - Mode 1: Exactly identical to original soundscape_controller (4-pole LP + depth-modulated Flutter).
    - Mode 2: Real-time Sample & Hold Random Computer-Processing Beeps:
              Y: Timbre Low-Pass Cutoff (150 Hz to 8000 Hz)
              X: Beep Trigger Rate (2.0 Hz slow pings to 22.0 Hz fast data stream)
    """

    MODE_AMBIENT_FLUTTER = 1
    MODE_SAMPLE_AND_HOLD = 2
    MODE_VOLUME = 3
    MODE_PANNING = 4
    MODE_PITCH = 5
    MODE_PITCH_SPEED = 6
    MODE_REVERB = 7

    PV_FFT_SIZE = 2048   # Phase Vocoder FFT window (~42 ms @ 48 kHz)
    PV_HOP_SYNTH = 512   # 4x Hann overlap-add synthesis hop (exact constant gain = 1.5)

    # Prime stereo comb delay lengths (all > 1024 block_size for 100% vectorized zero-loop DSP)
    REVERB_DELAYS_L = (1117, 1361, 1559, 1783, 2027, 2293)
    REVERB_DELAYS_R = (1153, 1399, 1597, 1823, 2069, 2339)

    # --- Mode 1 Original Parameters (Unchanged) ---
    MIN_LP_FREQ = 80.0    # Hz (deep sub-bass sweep)
    MAX_LP_FREQ = 8000.0  # Hz (wide open / bright)

    MIN_FLUTTER_RATE = 1.5   # Hz (slow heartbeat pulse)
    MAX_FLUTTER_RATE = 15.0  # Hz (rhythmic pulse flutter)

    SMOOTHING_PREV = 0.85
    SMOOTHING_NEW = 0.15

    GAIN_COMPENSATION = True
    GAIN_BOOST_MAX = 3.2
    FILTER_ORDER = 4      # 4-Pole (-24 dB/octave)

    NUM_BANDS = 36
    BAND_MIN_FREQ = 40.0
    BAND_MAX_FREQ = 12000.0

    # --- Mode 2 Parameters (Sample & Hold S&H) ---
    M2_MIN_LP_FREQ = 150.0   # Hz (soft, muffled, warm wooden clicks)
    M2_MAX_LP_FREQ = 8000.0  # Hz (sharp, crisp, bright data bleeps)
    M2_MIN_BEEP_RATE = 2.0   # Hz (slow deliberate pings)
    M2_MAX_BEEP_RATE = 22.0  # Hz (fast scientific data stream)

    S_AND_H_PITCHES = (
        220.00,  # A3
        261.63,  # C4
        293.66,  # D4
        329.63,  # E4
        392.00,  # G4
        440.00,  # A4
        523.25,  # C5
        587.33,  # D5
        659.25,  # E5
        783.99,  # G5
        880.00,  # A5
        1046.50, # C6
        1174.66, # D6
        1318.51, # E6
        1567.98, # G6
        1760.00, # A6
    )

    def __init__(self, audio_path: Optional[str] = None, block_size: int = 1024):
        self.block_size = block_size
        self.audio_path = self._resolve_audio_file(audio_path)
        
        # Load audio into memory
        self.audio_data, self.sample_rate = sf.read(self.audio_path, dtype="float32")
        if self.audio_data.ndim == 1:
            self.audio_data = self.audio_data[:, np.newaxis]
        self.channels = self.audio_data.shape[1]
        self.total_frames = len(self.audio_data)

        # Active Mode State
        self.active_mode = self.MODE_AMBIENT_FLUTTER

        # Threading and streaming state
        self._lock = threading.Lock()
        self._playhead = 0
        self.is_running = False
        self.stream: Optional[sd.OutputStream] = None

        # Normalized parameter dictionary (extensible for future MediaPipe tracking features)
        self.params: Dict[str, float] = {
            "volume": 1.0,      # 0.0 = silent/stopped, 1.0 = full volume
            "pan": 0.5,         # 0.0 = hard Left, 0.5 = Center, 1.0 = hard Right
            "pitch": 0.5,       # 0.0 = -12 st (0.5x), 0.5 = 0 st (1.0x), 1.0 = +12 st (2.0x)
            "speed": 0.5,       # 0.0 = 0.5x slow, 0.5 = 1.0x normal, 1.0 = 2.0x fast (Mode 6)
            "reverb": 0.0,      # 0.0 = 100% dry, 1.0 = lush cathedral reverb (Mode 7)
        }
        self.muted = False
        self._current_volume_gain = 1.0
        self._current_pan = 0.5
        self._current_pitch_st = 0.0
        self._current_speed_ratio = 1.0
        self._current_reverb = 0.0
        self._float_playhead = 0.0

        # Mode 7 Stereo Schroeder/Freeverb-style 6-comb damped reverb buffers
        self._rev_bufs_l = [np.zeros(d, dtype=np.float32) for d in self.REVERB_DELAYS_L]
        self._rev_bufs_r = [np.zeros(d, dtype=np.float32) for d in self.REVERB_DELAYS_R]
        self._rev_idx_l = [0] * len(self.REVERB_DELAYS_L)
        self._rev_idx_r = [0] * len(self.REVERB_DELAYS_R)
        self._rev_damp_sos = signal.butter(1, 4200.0, btype="low", fs=self.sample_rate, output="sos")
        self._rev_damp_zi = np.zeros((self._rev_damp_sos.shape[0], 2, 2), dtype=np.float32)

        # Mode 6 Streaming Phase Vocoder + Resampler state (Peak Phase-Locking + Transient Reset)
        self._pv_win = signal.windows.hann(self.PV_FFT_SIZE, sym=False).astype(np.float32)
        self._pv_omega = 2.0 * np.pi * np.arange(self.PV_FFT_SIZE // 2 + 1, dtype=np.float64) / float(self.PV_FFT_SIZE)
        self._pv_prev_phase = np.zeros((self.PV_FFT_SIZE // 2 + 1, self.channels), dtype=np.float64)
        self._pv_prev_mag = np.zeros((self.PV_FFT_SIZE // 2 + 1, self.channels), dtype=np.float64)
        self._pv_sum_phase = np.zeros((self.PV_FFT_SIZE // 2 + 1, self.channels), dtype=np.float64)
        self._pv_avg_flux = 0.0
        self._pv_ola = np.zeros((self.PV_FFT_SIZE, self.channels), dtype=np.float32)
        self._rev_damp_sos = signal.butter(1, 4200.0, btype="low", fs=self.sample_rate, output="sos")
        self._rev_damp_zi = np.zeros((self._rev_damp_sos.shape[0], 2, 2), dtype=np.float32)
        for b in self._rev_bufs_l:
            b.fill(0.0)
        for b in self._rev_bufs_r:
            b.fill(0.0)
        self._pv_ready = np.zeros((0, self.channels), dtype=np.float32)
        self._pv_read_pos = 0.0
        self._pv_frac_accum = 0.0
        self._pv_last_ha = self.PV_HOP_SYNTH
        self._pv_initialized = False

        # Parameter state
        self.raw_y = 0.5
        self.smooth_y = 0.5
        self.raw_x = 0.0      # Start with flutter OFF (smooth continuous drone)
        self.smooth_x = 0.0

        # Mode 1 State (Exact original formulas)
        self.cutoff_hz = self._calc_cutoff(self.smooth_y)
        self.current_gain = self._calc_gain(self.smooth_y)
        self.flutter_rate_hz = 0.0
        self.flutter_active = False

        # Initialize Primary 4-pole Low-Pass Filter (-24 dB/oct)
        self._lp_sos = signal.butter(self.FILTER_ORDER, self.cutoff_hz, btype="low", fs=self.sample_rate, output="sos")
        zi_single = signal.sosfilt_zi(self._lp_sos)
        self._lp_zi = np.repeat(zi_single[:, np.newaxis, :], self.channels, axis=1)

        # Flutter LFO phase
        self._flutter_phase = 0.0

        # Mode 2 State (Sample & Hold)
        self.m2_cutoff_hz = self._calc_m2_cutoff(self.smooth_y)
        self.beep_rate_hz = self._calc_m2_beep_rate(self.smooth_x)
        self._sh_sos = signal.butter(self.FILTER_ORDER, self.m2_cutoff_hz, btype="low", fs=self.sample_rate, output="sos")
        self._sh_zi = np.zeros((self._sh_sos.shape[0], 2, self.channels), dtype=np.float32)

        self._sh_clock_phase = 0.0
        self._beep_osc_phase = 0.0
        self._beep_env = 0.0
        self._beep_attack_phase = 0
        self._current_beep_pitch = float(self.S_AND_H_PITCHES[5]) # 440 Hz start
        self._beep_flash_val = 0.0
        self._beep_history: List[Tuple[float, float]] = []

        # Visual analysis buffers
        self._latest_chunk = np.zeros((self.block_size, self.channels), dtype=np.float32)
        self._pv_prev_phase = np.zeros((self.PV_FFT_SIZE // 2 + 1, self.channels), dtype=np.float64)
        self._pv_prev_mag = np.zeros((self.PV_FFT_SIZE // 2 + 1, self.channels), dtype=np.float64)
        self._pv_sum_phase = np.zeros((self.PV_FFT_SIZE // 2 + 1, self.channels), dtype=np.float64)
        self._pv_avg_flux = 0.0
        self._pv_ola = np.zeros((self.PV_FFT_SIZE, self.channels), dtype=np.float32)
        self._rev_damp_sos = signal.butter(1, 4200.0, btype="low", fs=self.sample_rate, output="sos")
        self._rev_damp_zi = np.zeros((self._rev_damp_sos.shape[0], 2, 2), dtype=np.float32)
        for b in self._rev_bufs_l:
            b.fill(0.0)
        for b in self._rev_bufs_r:
            b.fill(0.0)
        self._pv_ready = np.zeros((0, self.channels), dtype=np.float32)
        self._pv_read_pos = 0.0
        self._pv_frac_accum = 0.0
        self._pv_last_ha = self.PV_HOP_SYNTH
        self._pv_initialized = False
        self._window = np.hanning(self.block_size)
        self.band_edges = np.geomspace(self.BAND_MIN_FREQ, self.BAND_MAX_FREQ, self.NUM_BANDS + 1)
        fft_freqs = np.fft.rfftfreq(self.block_size, 1.0 / self.sample_rate)
        self._band_indices = [
            np.where((fft_freqs >= self.band_edges[i]) & (fft_freqs < self.band_edges[i + 1]))[0]
            for i in range(self.NUM_BANDS)
        ]

    @classmethod
    def _resolve_audio_file(cls, preferred_path: Optional[str] = None) -> str:
        if preferred_path and os.path.isfile(preferred_path):
            return os.path.abspath(preferred_path)

        candidates = []
        if preferred_path:
            candidates.extend([
                preferred_path,
                os.path.join("audio", preferred_path),
                os.path.join(os.path.dirname(__file__), "audio", preferred_path),
            ])

        base_names = [
            "DreamyDrone.wav", "dreamydrone.wav",
            "DreamyDrone.flac", "dreamydrone.flac",
            "DarkCinematic.wav", "Forest.flac", "Drums.wav", "Harmony.mp3", "Techno.wav"
        ]
        for name in base_names:
            candidates.extend([
                os.path.join("audio", name),
                os.path.join(os.path.dirname(__file__), "audio", name),
                name,
                os.path.join(os.path.dirname(__file__), name),
            ])

        for path in candidates:
            if path and os.path.isfile(path):
                return os.path.abspath(path)

        for search_d in ["audio", os.path.join(os.path.dirname(__file__), "audio"), ".", os.path.dirname(__file__)]:
            if search_d and os.path.isdir(search_d):
                for fname in sorted(os.listdir(search_d)):
                    if fname.lower().endswith((".wav", ".flac", ".mp3", ".ogg")):
                        return os.path.abspath(os.path.join(search_d, fname))

        raise FileNotFoundError("Could not locate any audio files in 'audio/' or root folder.")

    def _reinit_dsp(self):
        """Recompute filter coefficients and FFT analysis buffers for current sample rate / channel count."""
        self._lp_sos = signal.butter(self.FILTER_ORDER, self.cutoff_hz, btype="low", fs=self.sample_rate, output="sos")
        zi_single = signal.sosfilt_zi(self._lp_sos)
        self._lp_zi = np.repeat(zi_single[:, np.newaxis, :], self.channels, axis=1)

        self._sh_sos = signal.butter(self.FILTER_ORDER, self.m2_cutoff_hz, btype="low", fs=self.sample_rate, output="sos")
        self._sh_zi = np.zeros((self._sh_sos.shape[0], 2, self.channels), dtype=np.float32)

        self._latest_chunk = np.zeros((self.block_size, self.channels), dtype=np.float32)
        self._pv_prev_phase = np.zeros((self.PV_FFT_SIZE // 2 + 1, self.channels), dtype=np.float64)
        self._pv_prev_mag = np.zeros((self.PV_FFT_SIZE // 2 + 1, self.channels), dtype=np.float64)
        self._pv_sum_phase = np.zeros((self.PV_FFT_SIZE // 2 + 1, self.channels), dtype=np.float64)
        self._pv_avg_flux = 0.0
        self._pv_ola = np.zeros((self.PV_FFT_SIZE, self.channels), dtype=np.float32)
        self._rev_damp_sos = signal.butter(1, 4200.0, btype="low", fs=self.sample_rate, output="sos")
        self._rev_damp_zi = np.zeros((self._rev_damp_sos.shape[0], 2, 2), dtype=np.float32)
        for b in self._rev_bufs_l:
            b.fill(0.0)
        for b in self._rev_bufs_r:
            b.fill(0.0)
        self._pv_ready = np.zeros((0, self.channels), dtype=np.float32)
        self._pv_read_pos = 0.0
        self._pv_frac_accum = 0.0
        self._pv_last_ha = self.PV_HOP_SYNTH
        self._pv_initialized = False
        fft_freqs = np.fft.rfftfreq(self.block_size, 1.0 / self.sample_rate)
        self._band_indices = [
            np.where((fft_freqs >= self.band_edges[i]) & (fft_freqs < self.band_edges[i + 1]))[0]
            for i in range(self.NUM_BANDS)
        ]

    def set_mode(self, mode: int):
        """Switch operational mode cleanly without audio disruption."""
        if mode not in (
            self.MODE_AMBIENT_FLUTTER,
            self.MODE_SAMPLE_AND_HOLD,
            self.MODE_VOLUME,
            self.MODE_PANNING,
            self.MODE_PITCH,
            self.MODE_PITCH_SPEED,
            self.MODE_REVERB,
        ):
            return
        with self._lock:
            was_float = self.active_mode in (self.MODE_PITCH, self.MODE_PITCH_SPEED)
            now_float = mode in (self.MODE_PITCH, self.MODE_PITCH_SPEED)
            if now_float and not was_float:
                self._float_playhead = float(self._playhead)
                self._pv_ola.fill(0.0)
                self._pv_ready = np.zeros((0, self.channels), dtype=np.float32)
                self._pv_read_pos = 0.0
                self._pv_frac_accum = 0.0
                self._pv_last_ha = self.PV_HOP_SYNTH
                self._pv_initialized = False
            elif mode == self.MODE_PITCH_SPEED and self.active_mode != self.MODE_PITCH_SPEED:
                self._pv_ola.fill(0.0)
                self._pv_ready = np.zeros((0, self.channels), dtype=np.float32)
                self._pv_read_pos = 0.0
                self._pv_frac_accum = 0.0
                self._pv_last_ha = self.PV_HOP_SYNTH
                self._pv_initialized = False
            elif not now_float and was_float:
                self._playhead = int(self._float_playhead) % max(1, self.total_frames)
            if mode == self.MODE_REVERB and self.active_mode != self.MODE_REVERB:
                for b in self._rev_bufs_l:
                    b.fill(0.0)
                for b in self._rev_bufs_r:
                    b.fill(0.0)
                self._rev_damp_zi.fill(0.0)
            self.active_mode = mode

    def toggle_mode(self) -> int:
        """Cycle through modes 1 -> 2 -> 3 -> 4 -> 5 -> 6 -> 7 -> 1."""
        new_mode = (self.active_mode % 7) + 1
        self.set_mode(new_mode)
        return new_mode

    def load_audio(self, audio_path: str):
        """Hot-swap the active audio loop to a new file in a thread-safe manner."""
        resolved = self._resolve_audio_file(audio_path)
        new_data, new_sr = sf.read(resolved, dtype="float32")
        if new_data.ndim == 1:
            new_data = new_data[:, np.newaxis]
        new_channels = new_data.shape[1]

        was_running = self.is_running
        if was_running and (new_sr != self.sample_rate or new_channels != self.channels):
            self.stop()
            with self._lock:
                self.audio_path = resolved
                self.audio_data = new_data
                self.sample_rate = new_sr
                self.channels = new_channels
                self.total_frames = len(new_data)
                self._playhead = 0
                self._float_playhead = 0.0
                self._reinit_dsp()
            self.start()
        else:
            with self._lock:
                self.audio_path = resolved
                self.audio_data = new_data
                self.sample_rate = new_sr
                self.channels = new_channels
                self.total_frames = len(new_data)
                self._playhead = 0
                self._float_playhead = 0.0
                self._reinit_dsp()

    # --- Mode 1 Original Formulas (Exact Copy from soundscape_controller) ---
    def _calc_cutoff(self, norm_val: float) -> float:
        clamped = max(0.0, min(1.0, float(norm_val)))
        return float(self.MIN_LP_FREQ * ((self.MAX_LP_FREQ / self.MIN_LP_FREQ) ** clamped))

    def _calc_gain(self, norm_val: float) -> float:
        if not self.GAIN_COMPENSATION:
            return 1.0
        clamped = max(0.0, min(1.0, float(norm_val)))
        return float(1.0 + self.GAIN_BOOST_MAX * ((1.0 - clamped) ** 1.6))

    def _calc_flutter_rate(self, norm_x: float) -> float:
        if norm_x < 0.04:
            return 0.0
        # Exponential acceleration from 1.5 Hz to 15 Hz
        return float(self.MIN_FLUTTER_RATE + (norm_x ** 1.8) * (self.MAX_FLUTTER_RATE - self.MIN_FLUTTER_RATE))

    # --- Mode 2 Formulas (Sample & Hold) ---
    def _calc_m2_cutoff(self, norm_val: float) -> float:
        """Y-Axis: Timbre Cutoff for ambient bed (350 Hz muffled -> 8500 Hz bright)."""
        clamped = max(0.0, min(1.0, float(norm_val)))
        return float(350.0 + (clamped ** 1.4) * (8500.0 - 350.0))

    def _calc_m2_beep_rate(self, norm_x: float) -> float:
        clamped = max(0.0, min(1.0, float(norm_x)))
        return float(self.M2_MIN_BEEP_RATE + (clamped ** 1.2) * (self.M2_MAX_BEEP_RATE - self.M2_MIN_BEEP_RATE))

    def update_filter(self, norm_y: float, norm_x: float = 0.0) -> Tuple[float, float, float, float]:
        """
        Thread-safe controller update taking normalized [0.0 - 1.0] coordinates.
        Preserves original Mode 1 calculation verbatim, plus calculates Mode 2 parameters.
        """
        clamped_y = max(0.0, min(1.0, float(norm_y)))
        clamped_x = max(0.0, min(1.0, float(norm_x)))

        # Jitter smoothing
        sm_y = (self.smooth_y * self.SMOOTHING_PREV) + (clamped_y * self.SMOOTHING_NEW)
        sm_x = (self.smooth_x * self.SMOOTHING_PREV) + (clamped_x * self.SMOOTHING_NEW)

        # Mode 1 Calculations (Original)
        cutoff = self._calc_cutoff(sm_y)
        gain = self._calc_gain(sm_y)
        flutter_rate = self._calc_flutter_rate(sm_x)
        new_lp_sos = signal.butter(self.FILTER_ORDER, cutoff, btype="low", fs=self.sample_rate, output="sos")

        # Mode 2 Calculations (S&H)
        m2_cutoff = self._calc_m2_cutoff(sm_y)
        m2_rate = self._calc_m2_beep_rate(sm_x)
        new_sh_sos = signal.butter(self.FILTER_ORDER, m2_cutoff, btype="low", fs=self.sample_rate, output="sos")

        with self._lock:
            self.raw_y = clamped_y
            self.smooth_y = sm_y
            self.raw_x = clamped_x
            self.smooth_x = sm_x

            # Mode 1
            self.cutoff_hz = cutoff
            self.current_gain = gain
            self.flutter_rate_hz = flutter_rate
            self.flutter_active = (sm_x >= 0.04)
            self._lp_sos = new_lp_sos

            # Mode 2
            self.m2_cutoff_hz = m2_cutoff
            self.beep_rate_hz = m2_rate
            self._sh_sos = new_sh_sos

        return self.raw_y, self.smooth_y, self.raw_x, self.smooth_x

    def set_params(self, updates: Dict[str, float]) -> Dict[str, float]:
        """
        Thread-safe named parameter update taking normalized [0.0 - 1.0] values.
        Designed for decoupling audio parameters from MediaPipe tracking features.

        Supported keys:
            - "volume":     Master volume (0.0 = silent/stopped, 1.0 = full volume)
            - "brightness": Optional alias for Y-axis (norm_y)
            - "rhythm":     Optional alias for X-axis (norm_x)
        """
        if "brightness" in updates or "rhythm" in updates:
            ny = updates.get("brightness", self.raw_y)
            nx = updates.get("rhythm", self.raw_x)
            self.update_filter(ny, nx)

        with self._lock:
            for key, val in updates.items():
                if key in self.params:
                    clamped = max(0.0, min(1.0, float(val)))
                    self.params[key] = clamped
            return dict(self.params)

    def set_muted(self, muted: bool) -> bool:
        """Smoothly stop/mute or resume audio (e.g. triggered by a discrete movement gesture)."""
        with self._lock:
            self.muted = bool(muted)
            return self.muted

    def toggle_mute(self) -> bool:
        """Toggle mute/stop state smoothly without audio clicks."""
        with self._lock:
            self.muted = not self.muted
            return self.muted

    def get_status(self) -> dict:
        with self._lock:
            return {
                "active_mode": self.active_mode,
                "raw_y": self.raw_y,
                "smooth_y": self.smooth_y,
                "raw_x": self.raw_x,
                "smooth_x": self.smooth_x,
                "cutoff_hz": self.cutoff_hz if self.active_mode == self.MODE_AMBIENT_FLUTTER else self.m2_cutoff_hz,
                "gain": self.current_gain,
                "flutter_rate_hz": self.flutter_rate_hz,
                "flutter_active": self.flutter_active,
                "is_running": self.is_running,
                "sample_rate": self.sample_rate,
                "block_size": self.block_size,
            }

    def get_visual_data(self) -> Dict[str, Any]:
        with self._lock:
            chunk = self._latest_chunk.copy()
            active_mode = self.active_mode
            cutoff = self.cutoff_hz if active_mode == self.MODE_AMBIENT_FLUTTER else self.m2_cutoff_hz
            sm_x = self.smooth_x
            sm_y = self.smooth_y
            r_x = self.raw_x
            r_y = self.raw_y
            gain = self.current_gain
            fl_rate = self.flutter_rate_hz
            fl_active = self.flutter_active
            fl_phase = self._flutter_phase

            beep_rate = self.beep_rate_hz
            beep_pitch = self._current_beep_pitch
            beep_flash = self._beep_flash_val
            beep_history = list(self._beep_history)
            vol_val = self.params["volume"]
            pan_val = self.params["pan"]
            pitch_val = self.params["pitch"]
            speed_val = self.params["speed"]
            reverb_val = self.params["reverb"]
            is_muted = self.muted
            cur_vol_gain = self._current_volume_gain
            cur_pan = self._current_pan
            cur_pitch_st = self._current_pitch_st
            cur_speed_ratio = self._current_speed_ratio
            cur_reverb = self._current_reverb

        if len(chunk) > 0:
            peak_l = float(np.max(np.abs(chunk[:, 0])))
            peak_r = float(np.max(np.abs(chunk[:, 1]))) if chunk.shape[1] > 1 else peak_l
            rms_l = float(np.sqrt(np.mean(chunk[:, 0] ** 2)))
            rms_r = float(np.sqrt(np.mean(chunk[:, 1] ** 2))) if chunk.shape[1] > 1 else rms_l
            
            mono = np.mean(chunk, axis=1)
            fft_mags = np.abs(np.fft.rfft(mono * self._window)) * (2.0 / self.block_size)
            bands = np.array([
                float(np.mean(fft_mags[idx])) if len(idx) > 0 else 0.0
                for idx in self._band_indices
            ], dtype=np.float32)
        else:
            peak_l, peak_r, rms_l, rms_r = 0.0, 0.0, 0.0, 0.0
            bands = np.zeros(self.NUM_BANDS, dtype=np.float32)

        min_f = self.MIN_LP_FREQ if active_mode == self.MODE_AMBIENT_FLUTTER else self.M2_MIN_LP_FREQ
        max_f = self.MAX_LP_FREQ if active_mode == self.MODE_AMBIENT_FLUTTER else self.M2_MAX_LP_FREQ

        return {
            "active_mode": active_mode,
            "peak_l": peak_l,
            "peak_r": peak_r,
            "rms_l": rms_l,
            "rms_r": rms_r,
            "bands": bands,
            "cutoff_hz": cutoff,
            "min_freq": min_f,
            "max_freq": max_f,
            "smooth_x": sm_x,
            "smooth_y": sm_y,
            "raw_x": r_x,
            "raw_y": r_y,
            "gain": gain,
            "flutter_rate_hz": fl_rate,
            "flutter_active": fl_active,
            "flutter_phase": fl_phase,
            "beep_rate_hz": beep_rate,
            "current_beep_pitch": beep_pitch,
            "beep_flash": beep_flash,
            "beep_history": beep_history,
            "volume": vol_val,
            "pan": pan_val,
            "current_pan": cur_pan,
            "pitch": pitch_val,
            "pitch_semitones": cur_pitch_st,
            "pitch_ratio": 2.0 ** (cur_pitch_st / 12.0),
            "speed": speed_val,
            "speed_ratio": cur_speed_ratio,
            "reverb": reverb_val,
            "current_reverb": cur_reverb,
            "muted": is_muted,
            "volume_gain": cur_vol_gain,
        }

    def _audio_callback(self, outdata: np.ndarray, frames: int, time_info, status):
        """Audio callback performing seamless loop + 4-pole low-pass + rhythmic flutter."""
        if status and status.output_underflow:
            pass

        with self._lock:
            active_mode = self.active_mode

            if active_mode == self.MODE_AMBIENT_FLUTTER:
                # ==============================================================
                # MODE 1: 100% IDENTICAL ORIGINAL CODE FROM soundscape_controller.py
                # ==============================================================
                lp_sos = self._lp_sos
                pos = self._playhead
                gain = self.current_gain
                sm_x = self.smooth_x

                # 1. Seamless Looping
                end_pos = pos + frames
                if end_pos <= self.total_frames:
                    chunk = self.audio_data[pos:end_pos]
                    self._playhead = end_pos % self.total_frames
                else:
                    part1 = self.audio_data[pos:]
                    rem = frames - len(part1)
                    part2 = self.audio_data[:rem]
                    chunk = np.concatenate((part1, part2), axis=0)
                    self._playhead = rem

                # 2. 4-Pole Low-Pass Filter (-24 dB/oct) + Make-up Gain
                filtered, self._lp_zi = signal.sosfilt(lp_sos, chunk, axis=0, zi=self._lp_zi)
                stage_out = filtered * gain

                # 3. Rhythmic Flutter Gate (Exact gradual depth-blend algorithm)
                if sm_x >= 0.04:
                    rate_hz = self.MIN_FLUTTER_RATE + (sm_x ** 1.8) * (self.MAX_FLUTTER_RATE - self.MIN_FLUTTER_RATE)
                    t = np.arange(frames) / self.sample_rate
                    lfo = 0.5 + 0.5 * np.cos(2.0 * np.pi * rate_hz * t + self._flutter_phase)
                    gate = np.clip((lfo - 0.35) * 5.0, 0.0, 1.0)
                    depth = min(1.0, sm_x * 1.35)
                    mod = (1.0 - depth) + depth * gate
                    stage_out = stage_out * mod[:, np.newaxis]
                    self._flutter_phase = (self._flutter_phase + 2.0 * np.pi * rate_hz * frames / self.sample_rate) % (2.0 * np.pi)
                else:
                    self._flutter_phase = 0.0

            elif active_mode == self.MODE_SAMPLE_AND_HOLD:
                # ==============================================================
                # MODE 2: SAMPLE & HOLD COMPUTER BEEPS + AMBIENT BED
                # Clean, DC-free synthesis with 3ms soft attack and continuous filter state
                # ==============================================================
                pos = self._playhead
                sh_sos = self._sh_sos
                sm_x = self.smooth_x
                sm_y = self.smooth_y
                m2_rate = self.beep_rate_hz

                # 1. Seamless Looping for ambient bed
                end_pos = pos + frames
                if end_pos <= self.total_frames:
                    raw_chunk = self.audio_data[pos:end_pos]
                    self._playhead = end_pos % self.total_frames
                else:
                    part1 = self.audio_data[pos:]
                    rem = frames - len(part1)
                    part2 = self.audio_data[:rem]
                    raw_chunk = np.concatenate((part1, part2), axis=0)
                    self._playhead = rem

                # Ambient bed is filtered softly with continuous state
                ambient_bed, self._sh_zi = signal.sosfilt(sh_sos, raw_chunk, axis=0, zi=self._sh_zi)
                ambient_bed = ambient_bed * 0.35

                # 2. Synthesize S&H Beep Stream with 3-Zone Timbre Architecture:
                # Y = 0.5 (Center): Pure Sine Wave
                # Y > 0.5 (Upper):  Sharp, biting, crystalline sci-fi computer bleeps (High Harmonics)
                # Y < 0.5 (Lower):  Deep, velvety warm acoustic mallet (Sub-Octave & Soft Attack Bloom)
                beep_buf = np.zeros((frames, 1), dtype=np.float32)
                clock_step = float(m2_rate) / float(self.sample_rate)

                if sm_y >= 0.5:
                    y_bright = (sm_y - 0.5) / 0.5
                    y_harm = y_bright ** 1.3
                    y_warm = 0.0
                    attack_frames = int(self.sample_rate * 0.003)                  # 3ms snappy attack
                    decay_time = 0.045
                    gain_eq = 1.0 / (1.0 + y_harm * 0.35)
                else:
                    y_bright = 0.0
                    y_harm = 0.0
                    y_warm = (0.5 - sm_y) / 0.5
                    # Below 0.5: attack rounds off up to 16ms (felt mallet) and decay blooms to 70ms
                    attack_frames = int(self.sample_rate * (0.003 + y_warm * 0.013))
                    decay_time = 0.045 + (y_warm * 0.025)
                    gain_eq = 1.0 / (1.0 + y_warm * 0.20)

                env_decay = math.exp(-1.0 / (float(self.sample_rate) * decay_time))

                clock_p = self._sh_clock_phase
                osc_p = self._beep_osc_phase
                env_v = self._beep_env
                env_att = self._beep_attack_phase
                pitch_v = self._current_beep_pitch
                flash_v = max(0.0, self._beep_flash_val - 0.06)

                for i in range(frames):
                    clock_p += clock_step
                    if clock_p >= 1.0:
                        clock_p -= 1.0
                        pitch_v = float(random.choice(self.S_AND_H_PITCHES))
                        osc_p = 0.0       # Phase reset to 0 for click-free start
                        env_v = 1.0
                        env_att = 0       # Trigger soft attack ramp
                        flash_v = 1.0
                        now_t = time.time()
                        if len(self._beep_history) > 20:
                            self._beep_history.pop(0)
                        self._beep_history.append((pitch_v, now_t))

                    # Soft Attack Envelope Ramp
                    if env_att < attack_frames:
                        att_gain = env_att / float(attack_frames)
                        env_att += 1
                    else:
                        att_gain = 1.0

                    osc_p += 2.0 * np.pi * pitch_v / float(self.sample_rate)
                    if osc_p > 2.0 * np.pi:
                        osc_p -= 2.0 * np.pi

                    # 3-Zone Timbre Synthesis:
                    if sm_y >= 0.5:
                        # Center (0.5) = pure sine; Top (1.0) = rich harmonics
                        wave = (math.sin(osc_p) +
                                y_harm * (0.45 * math.sin(2.0 * osc_p) +
                                          0.30 * math.sin(3.0 * osc_p) +
                                          0.20 * math.sin(4.0 * osc_p) +
                                          0.15 * math.sin(5.0 * osc_p)))
                    else:
                        # Center (0.5) = pure sine; Bottom (0.0) = warm sub-octave fundamental
                        wave = (math.sin(osc_p) +
                                y_warm * 0.38 * math.sin(0.5 * osc_p))

                    beep_buf[i, 0] = wave * gain_eq * env_v * att_gain
                    env_v *= env_decay

                self._sh_clock_phase = clock_p
                self._beep_osc_phase = osc_p
                self._beep_env = env_v
                self._beep_attack_phase = env_att
                self._current_beep_pitch = pitch_v
                self._beep_flash_val = flash_v

                beep_stereo = np.repeat(beep_buf, self.channels, axis=1) * 0.45

                stage_out = ambient_bed + beep_stereo

            elif active_mode == self.MODE_VOLUME:
                # ==============================================================
                # MODE 3: CLEAN TRACK + 1D VOLUME CONTROL (Y-AXIS)
                # ==============================================================
                pos = self._playhead
                end_pos = pos + frames
                if end_pos <= self.total_frames:
                    raw_chunk = self.audio_data[pos:end_pos]
                    self._playhead = end_pos % self.total_frames
                else:
                    part1 = self.audio_data[pos:]
                    rem = frames - len(part1)
                    part2 = self.audio_data[:rem]
                    raw_chunk = np.concatenate((part1, part2), axis=0)
                    self._playhead = rem

                vol_param = self.params["volume"]
                target_vol_gain = 0.0 if self.muted else (vol_param ** 2.0)
                start_vol_gain = self._current_volume_gain

                fade_alpha = 1.0 - math.exp(-frames / (float(self.sample_rate) * 0.045))
                end_vol_gain = start_vol_gain + (target_vol_gain - start_vol_gain) * fade_alpha
                if abs(target_vol_gain - end_vol_gain) < 1e-4:
                    end_vol_gain = target_vol_gain
                self._current_volume_gain = end_vol_gain
                vol_ramp = np.linspace(start_vol_gain, end_vol_gain, frames, dtype=np.float32)[:, np.newaxis]
                stage_out = raw_chunk * vol_ramp

            elif active_mode == self.MODE_PANNING:
                # ==============================================================
                # MODE 4: CLEAN TRACK + 1D STEREO PANNING (X-AXIS)
                # ==============================================================
                pos = self._playhead
                end_pos = pos + frames
                if end_pos <= self.total_frames:
                    raw_chunk = self.audio_data[pos:end_pos]
                    self._playhead = end_pos % self.total_frames
                else:
                    part1 = self.audio_data[pos:]
                    rem = frames - len(part1)
                    part2 = self.audio_data[:rem]
                    raw_chunk = np.concatenate((part1, part2), axis=0)
                    self._playhead = rem

                stage_out = raw_chunk.copy()
                if self.channels >= 2:
                    target_pan = self.params["pan"]
                    start_pan = self._current_pan
                    pan_alpha = 1.0 - math.exp(-frames / (float(self.sample_rate) * 0.045))
                    end_pan = start_pan + (target_pan - start_pan) * pan_alpha
                    if abs(target_pan - end_pan) < 1e-4:
                        end_pan = target_pan
                    self._current_pan = end_pan
                    pan_ramp = np.linspace(start_pan, end_pan, frames, dtype=np.float32)
                    gain_l = np.sqrt(np.clip(2.0 * (1.0 - pan_ramp), 0.0, 1.0))
                    gain_r = np.sqrt(np.clip(2.0 * pan_ramp, 0.0, 1.0))
                    stage_out[:, 0] *= gain_l
                    stage_out[:, 1] *= gain_r

            elif active_mode == self.MODE_PITCH:
                # ==============================================================
                # MODE 5: REAL-TIME 1D PITCH MODULATOR (VARISPEED TAPE, Y-AXIS)
                # Y-Axis: -12 st (0.5x) <-> 0 st (1.0x) <-> +12 st (2.0x)
                # ==============================================================
                target_st = (self.params["pitch"] - 0.5) * 24.0  # -12.0 to +12.0 semitones
                start_st = self._current_pitch_st
                pitch_alpha = 1.0 - math.exp(-frames / (float(self.sample_rate) * 0.045))
                end_st = start_st + (target_st - start_st) * pitch_alpha
                if abs(target_st - end_st) < 1e-3:
                    end_st = target_st
                self._current_pitch_st = end_st

                st_ramp = np.linspace(start_st, end_st, frames, dtype=np.float64)

                # Instantaneous playback speed ratios and fractional sample positions
                ratios = np.power(2.0, st_ramp / 12.0)
                offsets = np.cumsum(ratios) - ratios[0]
                positions = (self._float_playhead + offsets) % float(self.total_frames)
                self._float_playhead = float((self._float_playhead + np.sum(ratios)) % float(self.total_frames))
                self._playhead = int(self._float_playhead) % self.total_frames

                # Vectorized linear interpolation across stereo channels (seamless loop wrap)
                idx0 = np.floor(positions).astype(np.int64) % self.total_frames
                idx1 = (idx0 + 1) % self.total_frames
                frac = (positions - np.floor(positions)).astype(np.float32)[:, np.newaxis]
                stage_out = self.audio_data[idx0] * (1.0 - frac) + self.audio_data[idx1] * frac

            elif active_mode == self.MODE_PITCH_SPEED:
                # ==============================================================
                # MODE 6: INDEPENDENT PITCH (Y) + SPEED (X) — PHASE VOCODER + RESAMPLER
                # 1. STFT Phase Vocoder stretches audio by (speed / pitch_ratio) at original pitch.
                # 2. Resampler reads PV output at pitch_ratio -> exact target pitch & exact target speed!
                # ==============================================================
                target_st = (self.params["pitch"] - 0.5) * 24.0  # -12 st .. +12 st
                sp_norm = self.params["speed"]
                target_speed = 2.0 ** ((sp_norm - 0.5) * 2.0)    # 0.5x .. 1.0x .. 2.0x (symmetric log)

                smooth_alpha = 1.0 - math.exp(-frames / (float(self.sample_rate) * 0.045))
                end_st = self._current_pitch_st + (target_st - self._current_pitch_st) * smooth_alpha
                if abs(target_st - end_st) < 1e-3:
                    end_st = target_st
                self._current_pitch_st = end_st

                end_speed = self._current_speed_ratio + (target_speed - self._current_speed_ratio) * smooth_alpha
                if abs(target_speed - end_speed) < 1e-3:
                    end_speed = target_speed
                self._current_speed_ratio = end_speed

                pitch_ratio = 2.0 ** (end_st / 12.0)
                N = self.PV_FFT_SIZE
                Hs = self.PV_HOP_SYNTH
                Ha = Hs * (end_speed / pitch_ratio)
                tot = self.total_frames
                tot_f = float(tot)

                # Generate enough Phase Vocoder frames to cover resampling `frames` at `pitch_ratio`
                needed = int(math.ceil(self._pv_read_pos + frames * pitch_ratio)) + 2
                produced_chunks = []
                have = len(self._pv_ready)
                cur_idx = int(self._float_playhead) % tot
                # Anti-aliasing cutoff bin when pitching up (prevents HF foldback noise)
                nyq_bin = int((N // 2) / pitch_ratio * 0.90) if pitch_ratio > 1.0 else (N // 2 + 1)

                while have < needed:
                    idx = (cur_idx + np.arange(N)) % tot
                    frame = self.audio_data[idx] * self._pv_win[:, np.newaxis]
                    spec = np.fft.rfft(frame, axis=0)
                    mag = np.abs(spec)
                    phase = np.angle(spec)

                    # Brick-wall anti-aliasing in frequency domain when pitching up
                    if nyq_bin < len(mag):
                        mag[nyq_bin:] = 0.0

                    if not self._pv_initialized:
                        self._pv_sum_phase = phase.copy()
                        self._pv_prev_phase = phase
                        self._pv_prev_mag = mag
                        self._pv_avg_flux = 0.0
                        self._pv_initialized = True
                    else:
                        # 1. Transient Detection (preserve sharp HF attacks instead of smearing into noise)
                        flux = float(np.sum(np.maximum(0.0, mag - self._pv_prev_mag)))
                        self._pv_avg_flux = 0.90 * self._pv_avg_flux + 0.10 * flux
                        is_transient = (self._pv_avg_flux > 1e-6) and (flux > 2.2 * self._pv_avg_flux)

                        if is_transient:
                            # Snap synthesis phase to original frame phase so sharp hits stay crisp!
                            self._pv_sum_phase = phase.copy()
                        else:
                            # 2. Identity Phase Locking (Laroche & Dolson): lock bins to spectral peaks
                            actual_ha = float(max(1, self._pv_last_ha))
                            dphi = phase - self._pv_prev_phase - self._pv_omega[:, np.newaxis] * actual_ha
                            dphi = dphi - 2.0 * np.pi * np.round(dphi / (2.0 * np.pi))
                            true_freq = self._pv_omega[:, np.newaxis] + dphi / actual_ha

                            # Mono magnitude for peak detection
                            m_mono = np.mean(mag, axis=1)
                            peaks = np.zeros(len(m_mono), dtype=bool)
                            peaks[1:-1] = (m_mono[1:-1] >= m_mono[:-2]) & (m_mono[1:-1] >= m_mono[2:])
                            peak_idx = np.flatnonzero(peaks)
                            if len(peak_idx) > 0:
                                # Advance only peak bins, then lock each bin's phase to its nearest peak
                                self._pv_sum_phase[peak_idx] += true_freq[peak_idx] * Hs
                                rot = self._pv_sum_phase[peak_idx] - phase[peak_idx]
                                # Assign every bin to its nearest peak index
                                bins = np.arange(len(m_mono))
                                pos_p = np.searchsorted(peak_idx, bins)
                                pos_p = np.clip(pos_p, 0, len(peak_idx) - 1)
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
                    produced_chunks.append(self._pv_ola[:Hs].copy())
                    self._pv_ola[:-Hs] = self._pv_ola[Hs:]
                    self._pv_ola[-Hs:] = 0.0
                    have += Hs

                    # Exact integer analysis hop with fractional accumulator -> ZERO phase jitter!
                    step_f = Ha + self._pv_frac_accum
                    ha_int = max(1, int(round(step_f)))
                    self._pv_frac_accum = step_f - ha_int
                    self._pv_last_ha = ha_int
                    cur_idx = (cur_idx + ha_int) % tot

                self._float_playhead = float(cur_idx)

                if produced_chunks:
                    if len(self._pv_ready) > 0:
                        self._pv_ready = np.vstack([self._pv_ready] + produced_chunks)
                    else:
                        self._pv_ready = np.vstack(produced_chunks)

                # Linearly resample `frames` from PV buffer at `pitch_ratio`
                pos = self._pv_read_pos + np.arange(frames, dtype=np.float64) * pitch_ratio
                i0 = np.floor(pos).astype(np.int64)
                i1 = i0 + 1
                fr = (pos - i0).astype(np.float32)[:, np.newaxis]
                stage_out = self._pv_ready[i0] * (1.0 - fr) + self._pv_ready[i1] * fr

                # Advance read pointer and discard consumed PV buffer samples
                self._pv_read_pos += frames * pitch_ratio
                drop = int(self._pv_read_pos)
                if drop > 0:
                    self._pv_ready = self._pv_ready[drop:]
                    self._pv_read_pos -= drop

                self._playhead = int(self._float_playhead) % tot

            else:
                # ==============================================================
                # MODE 7: 1D STEREO REVERB (Y-AXIS: DRY -> ROOM -> CATHEDRAL)
                # 6-comb stereo feedback network (all delays > block_size -> 100% vectorized)
                # ==============================================================
                pos = self._playhead
                end_pos = pos + frames
                if end_pos <= self.total_frames:
                    raw_chunk = self.audio_data[pos:end_pos]
                    self._playhead = end_pos % self.total_frames
                else:
                    part1 = self.audio_data[pos:]
                    rem = frames - len(part1)
                    part2 = self.audio_data[:rem]
                    raw_chunk = np.concatenate((part1, part2), axis=0)
                    self._playhead = rem

                target_rev = self.params["reverb"]
                start_rev = self._current_reverb
                rev_alpha = 1.0 - math.exp(-frames / (float(self.sample_rate) * 0.05))
                end_rev = start_rev + (target_rev - start_rev) * rev_alpha
                if abs(target_rev - end_rev) < 1e-4:
                    end_rev = target_rev
                self._current_reverb = end_rev

                # Room size / decay feedback scales with Y (0.38 small room -> 0.86 huge cathedral)
                fb = 0.38 + (end_rev ** 0.75) * 0.48
                in_l = raw_chunk[:, 0]
                in_r = raw_chunk[:, 1] if self.channels > 1 else in_l

                wet_l = np.zeros(frames, dtype=np.float32)
                wet_r = np.zeros(frames, dtype=np.float32)

                for c_idx in range(len(self._rev_bufs_l)):
                    # Left comb
                    bl = self._rev_bufs_l[c_idx]
                    dl = len(bl)
                    pl = self._rev_idx_l[c_idx]
                    if pl + frames <= dl:
                        out_cl = bl[pl:pl + frames].copy()
                        bl[pl:pl + frames] = in_l + out_cl * fb
                    else:
                        n1 = dl - pl
                        out_cl = np.concatenate((bl[pl:], bl[:frames - n1]))
                        new_vl = in_l + out_cl * fb
                        bl[pl:] = new_vl[:n1]
                        bl[:frames - n1] = new_vl[n1:]
                    self._rev_idx_l[c_idx] = (pl + frames) % dl
                    wet_l += out_cl

                    # Right comb (slightly offset prime delay for wide stereo image)
                    br = self._rev_bufs_r[c_idx]
                    dr = len(br)
                    pr = self._rev_idx_r[c_idx]
                    if pr + frames <= dr:
                        out_cr = br[pr:pr + frames].copy()
                        br[pr:pr + frames] = in_r + out_cr * fb
                    else:
                        n1 = dr - pr
                        out_cr = np.concatenate((br[pr:], br[:frames - n1]))
                        new_vr = in_r + out_cr * fb
                        br[pr:] = new_vr[:n1]
                        br[:frames - n1] = new_vr[n1:]
                    self._rev_idx_r[c_idx] = (pr + frames) % dr
                    wet_r += out_cr

                # Normalize 6 parallel combs & apply subtle stereo cross-diffusion + warm high-freq damping
                scale = 1.0 / 3.8
                wet_stereo = np.stack([
                    (0.82 * wet_l + 0.18 * wet_r) * scale,
                    (0.82 * wet_r + 0.18 * wet_l) * scale,
                ], axis=1)
                wet_damped, self._rev_damp_zi = signal.sosfilt(self._rev_damp_sos, wet_stereo, axis=0, zi=self._rev_damp_zi)

                # Smooth Dry/Wet ramp across block (0% wet at bottom -> 78% wet at top)
                wet_ramp = np.linspace(start_rev, end_rev, frames, dtype=np.float32)[:, np.newaxis] * 0.78
                dry_ramp = 1.0 - (wet_ramp * 0.55)
                if self.channels == 1:
                    stage_out = raw_chunk * dry_ramp + wet_damped[:, :1] * wet_ramp
                else:
                    stage_out = raw_chunk * dry_ramp + wet_damped * wet_ramp
                stage_out = np.clip(stage_out, -1.0, 1.0)

        outdata[:] = stage_out
        self._latest_chunk = stage_out

    def start(self):
        if self.is_running:
            return
        self.stream = sd.OutputStream(
            samplerate=self.sample_rate,
            channels=self.channels,
            blocksize=self.block_size,
            callback=self._audio_callback,
            dtype="float32",
        )
        self.stream.start()
        self.is_running = True

    def stop(self):
        if not self.is_running:
            return
        if self.stream:
            self.stream.stop()
            self.stream.close()
            self.stream = None
        self.is_running = False


# ==============================================================================
# GLOBAL CONVENIENCE INTERFACE (Teammate MediaPipe Handover)
# ==============================================================================

_default_engine: Optional[LowPassAudioEngine] = None
_engine_lock = threading.Lock()

def get_engine(audio_path: Optional[str] = None) -> LowPassAudioEngine:
    global _default_engine
    with _engine_lock:
        if _default_engine is None:
            _default_engine = LowPassAudioEngine(audio_path=audio_path)
        return _default_engine

def start_audio(audio_path: Optional[str] = None) -> LowPassAudioEngine:
    engine = get_engine(audio_path)
    engine.start()
    return engine

def stop_audio():
    global _default_engine
    with _engine_lock:
        if _default_engine is not None:
            _default_engine.stop()

def update_filter(norm_y: float, norm_x: float = 0.0) -> Tuple[float, float, float, float]:
    """
    2D Spatial controller update. Works seamlessly across both Mode 1 and Mode 2.
    """
    engine = get_engine()
    return engine.update_filter(norm_y, norm_x)

def set_params(updates: Dict[str, float]) -> Dict[str, float]:
    """Update named normalized [0.0 - 1.0] sound parameters (e.g. {'volume': 0.5})."""
    engine = get_engine()
    return engine.set_params(updates)

def set_muted(muted: bool) -> bool:
    """Smoothly stop/mute or resume audio."""
    engine = get_engine()
    return engine.set_muted(muted)

def toggle_mute() -> bool:
    """Toggle mute/stop state smoothly."""
    engine = get_engine()
    return engine.toggle_mute()

def set_mode(mode: int):
    """Switch active mode (1 = Ambient + Flutter, 2 = Sample & Hold Beeps)."""
    engine = get_engine()
    engine.set_mode(mode)

def toggle_mode() -> int:
    """Toggle between Mode 1 and Mode 2."""
    engine = get_engine()
    return engine.toggle_mode()

def load_audio(audio_path: str):
    """Hot-swap the current soundscape to a new audio file."""
    engine = get_engine()
    engine.load_audio(audio_path)

def get_available_tracks() -> List[str]:
    """Discover all supported audio files in 'audio/' directory and root folder."""
    valid_exts = (".wav", ".flac", ".mp3", ".ogg", ".aiff")
    tracks = []
    seen = set()
    
    search_dirs = [
        os.path.join(os.path.dirname(__file__), "audio"),
        "audio",
        os.path.dirname(__file__),
        "."
    ]
    
    for s_dir in search_dirs:
        if s_dir and os.path.isdir(s_dir):
            for fname in sorted(os.listdir(s_dir)):
                if fname.lower().endswith(valid_exts):
                    base_k = fname.lower()
                    if base_k not in seen:
                        seen.add(base_k)
                        tracks.append(os.path.abspath(os.path.join(s_dir, fname)))
    return tracks


# ==============================================================================
# DEMONSTRATION UI (Pygame)
# ==============================================================================

def run_mouse_simulator(audio_path: Optional[str] = None):
    import pygame

    pygame.init()
    pygame.font.init()

    # Demonstration studio window (1300 x 720)
    width, height = 1300, 720
    screen = pygame.display.set_mode((width, height))
    pygame.display.set_caption("Audiovisual Experience: Dual-Mode Sound Control Studio (v03 - Volume & Stop)")
    clock = pygame.time.Clock()

    # Fonts
    title_font = pygame.font.SysFont("Segoe UI, Arial, sans-serif", 17, bold=True)
    card_title_font = pygame.font.SysFont("Segoe UI, Arial, sans-serif", 15, bold=True)
    axis_title_font = pygame.font.SysFont("Segoe UI, Arial, sans-serif", 15, bold=True)
    axis_tick_font = pygame.font.SysFont("Segoe UI, Arial, sans-serif", 13, bold=True)
    big_stat_font = pygame.font.SysFont("Consolas, Courier New, monospace", 19, bold=True)
    body_font = pygame.font.SysFont("Segoe UI, Arial, sans-serif", 13)
    small_font = pygame.font.SysFont("Segoe UI, Arial, sans-serif", 12)
    mini_font = pygame.font.SysFont("Consolas, Courier New, monospace", 11)

    # Color Palette
    COLOR_BG = (12, 15, 23)
    COLOR_PANEL = (19, 24, 38)
    COLOR_PANEL_INNER = (13, 17, 28)
    COLOR_BORDER = (34, 43, 66)
    COLOR_ACCENT_CYAN = (0, 229, 255)
    COLOR_ACCENT_PURPLE = (175, 110, 255)
    COLOR_ACCENT_GOLD = (255, 195, 0)
    COLOR_ACCENT_GREEN = (0, 230, 118)
    COLOR_RAW_RED = (255, 80, 80)
    COLOR_TEXT_PRIMARY = (245, 247, 250)
    COLOR_TEXT_SECONDARY = (145, 158, 182)
    COLOR_TEXT_MUTED = (85, 98, 125)
    COLOR_GRID = (28, 35, 54)
    COLOR_GRID_ACTIVE = (45, 58, 88)

    # Start audio engine
    engine = get_engine(audio_path)
    engine.start()

    # Discover audio tracks
    available_tracks = get_available_tracks()
    if not available_tracks:
        available_tracks = [engine.audio_path]
    current_track = engine.audio_path

    # Animation buffers
    smooth_bands = np.zeros(engine.NUM_BANDS, dtype=np.float32)

    # Layout dimensions
    panels_y = 68
    panels_h = height - panels_y - 14

    stem_box_x = 20
    stem_box_w = 205
    stem_box_y = panels_y
    stem_box_h = panels_h

    pad_box_x = stem_box_x + stem_box_w + 14
    pad_box_w = 615
    pad_box_y = panels_y
    pad_box_h = panels_h

    # Exactly square 2D pad (1:1 aspect ratio)
    pad_size = 500
    pad_x = pad_box_x + 92
    pad_y = pad_box_y + 36
    pad_w = pad_size
    pad_h = pad_size

    side_x = pad_box_x + pad_box_w + 14
    side_w = width - side_x - 20

    track_buttons_last_frame = []

    # Mode Buttons Rectangles (Top Header)
    # 7 Independent Modes: 1=Drone+Flutter, 2=S&H Beeps, 3=Volume, 4=Panning, 5=Tape Pitch, 6=Pitch+Speed, 7=Reverb
    btn_m1_rect = pygame.Rect(144, 16, 122, 36)
    btn_m2_rect = pygame.Rect(271, 16, 114, 36)
    btn_m3_rect = pygame.Rect(390, 16, 96, 36)
    btn_m4_rect = pygame.Rect(491, 16, 102, 36)
    btn_m5_rect = pygame.Rect(598, 16, 110, 36)
    btn_m6_rect = pygame.Rect(713, 16, 114, 36)
    btn_m7_rect = pygame.Rect(832, 16, 98, 36)

    ui_mode = 1

    running = True
    try:
        while running:
            # 1. Event Handling
            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    running = False
                elif event.type == pygame.KEYDOWN:
                    if event.key == pygame.K_ESCAPE:
                        running = False
                    elif event.key == pygame.K_m:
                        ui_mode = engine.toggle_mode()
                    elif event.key == pygame.K_v:
                        engine.toggle_mute()
                    elif pygame.K_1 <= event.key <= pygame.K_9:
                        t_idx = event.key - pygame.K_1
                        if t_idx < len(available_tracks):
                            current_track = available_tracks[t_idx]
                            engine.load_audio(current_track)
                    elif event.key in (pygame.K_SPACE, pygame.K_TAB):
                        if current_track in available_tracks:
                            cur_idx = available_tracks.index(current_track)
                            next_idx = (cur_idx + 1) % len(available_tracks)
                        else:
                            next_idx = 0
                        current_track = available_tracks[next_idx]
                        engine.load_audio(current_track)
                elif event.type == pygame.MOUSEWHEEL:
                    cur_vol = engine.get_visual_data()["volume"]
                    new_vol = max(0.0, min(1.0, cur_vol + event.y * 0.05))
                    if engine.muted and new_vol > 0.0:
                        engine.set_muted(False)
                    engine.set_params({"volume": new_vol})
                elif event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
                    m_pos = event.pos
                    # Check Mode Switch Buttons
                    if btn_m1_rect.collidepoint(m_pos):
                        ui_mode = 1
                        engine.set_mode(LowPassAudioEngine.MODE_AMBIENT_FLUTTER)
                    elif btn_m2_rect.collidepoint(m_pos):
                        ui_mode = 2
                        engine.set_mode(LowPassAudioEngine.MODE_SAMPLE_AND_HOLD)
                    elif btn_m3_rect.collidepoint(m_pos):
                        ui_mode = 3
                        engine.set_mode(LowPassAudioEngine.MODE_VOLUME)
                    elif btn_m4_rect.collidepoint(m_pos):
                        ui_mode = 4
                        engine.set_mode(LowPassAudioEngine.MODE_PANNING)
                    elif btn_m5_rect.collidepoint(m_pos):
                        ui_mode = 5
                        engine.set_mode(LowPassAudioEngine.MODE_PITCH)
                    elif btn_m6_rect.collidepoint(m_pos):
                        ui_mode = 6
                        engine.set_mode(LowPassAudioEngine.MODE_PITCH_SPEED)
                    elif btn_m7_rect.collidepoint(m_pos):
                        ui_mode = 7
                        engine.set_mode(LowPassAudioEngine.MODE_REVERB)
                    else:
                        # Check Track Buttons
                        for b_rect, t_path in track_buttons_last_frame:
                            if b_rect.collidepoint(m_pos):
                                if os.path.normpath(current_track) != os.path.normpath(t_path):
                                    current_track = t_path
                                    engine.load_audio(current_track)

            # 2. Mouse Tracking on Matrix Pad
            mouse_x, mouse_y = pygame.mouse.get_pos()
            norm_x = (mouse_x - pad_x) / float(pad_w)
            norm_y = 1.0 - ((mouse_y - pad_y) / float(pad_h))
            if ui_mode in (1, 2):
                update_filter(norm_y, norm_x)
            elif ui_mode == 3:
                engine.set_params({"volume": norm_y})
            elif ui_mode == 4:
                engine.set_params({"pan": norm_x})
            elif ui_mode == 5:
                engine.set_params({"pitch": norm_y})
            elif ui_mode == 6:
                engine.set_params({"pitch": norm_y, "speed": norm_x})
            else:
                engine.set_params({"reverb": norm_y})

            # 3. Audio & DSP Acquisition
            vis = engine.get_visual_data()
            active_mode = vis["active_mode"]
            smooth_bands = np.maximum(vis["bands"], smooth_bands * 0.82)

            pulse_val = 0.0
            if active_mode == LowPassAudioEngine.MODE_AMBIENT_FLUTTER:
                if vis["flutter_active"]:
                    pulse_val = max(0.0, math.cos(vis["flutter_phase"]))
            else:
                pulse_val = vis["beep_flash"]

            # 4. Rendering
            screen.fill(COLOR_BG)

            # ==================================================================
            # TOP HEADER BAR WITH MODE SWITCH TABS
            # ==================================================================
            header_rect = pygame.Rect(20, 10, width - 40, 48)
            pygame.draw.rect(screen, COLOR_PANEL, header_rect, border_radius=8)
            pygame.draw.rect(screen, COLOR_BORDER, header_rect, width=1, border_radius=8)

            screen.blit(title_font.render("Soundscape", True, COLOR_TEXT_PRIMARY), (32, 14))
            screen.blit(small_font.render("Testbed (v03)", True, COLOR_TEXT_SECONDARY), (32, 34))

            # --- Mode Switch Tab 1: Ambient + Flutter ---
            m1_active = (ui_mode == 1)
            m1_hover = btn_m1_rect.collidepoint(pygame.mouse.get_pos())
            if m1_active:
                pygame.draw.rect(screen, (20, 48, 70), btn_m1_rect, border_radius=6)
                pygame.draw.rect(screen, COLOR_ACCENT_CYAN, btn_m1_rect, width=2, border_radius=6)
                pygame.draw.circle(screen, COLOR_ACCENT_CYAN, (btn_m1_rect.x + 10, btn_m1_rect.centery), 4)
                screen.blit(small_font.render("1: Drone+Flut", True, COLOR_ACCENT_CYAN), (btn_m1_rect.x + 19, btn_m1_rect.y + 10))
            else:
                bg_c = (28, 36, 52) if m1_hover else COLOR_PANEL_INNER
                pygame.draw.rect(screen, bg_c, btn_m1_rect, border_radius=6)
                pygame.draw.rect(screen, COLOR_BORDER, btn_m1_rect, width=1, border_radius=6)
                pygame.draw.circle(screen, (70, 80, 105), (btn_m1_rect.x + 10, btn_m1_rect.centery), 3)
                txt_c = COLOR_TEXT_PRIMARY if m1_hover else COLOR_TEXT_SECONDARY
                screen.blit(small_font.render("1: Drone+Flut", True, txt_c), (btn_m1_rect.x + 19, btn_m1_rect.y + 10))

            # --- Mode Switch Tab 2: Sample & Hold Beeps ---
            m2_active = (ui_mode == 2)
            m2_hover = btn_m2_rect.collidepoint(pygame.mouse.get_pos())
            if m2_active:
                pygame.draw.rect(screen, (40, 25, 65), btn_m2_rect, border_radius=6)
                pygame.draw.rect(screen, COLOR_ACCENT_PURPLE, btn_m2_rect, width=2, border_radius=6)
                pygame.draw.circle(screen, COLOR_ACCENT_PURPLE, (btn_m2_rect.x + 12, btn_m2_rect.centery), 4)
                screen.blit(small_font.render("2: S&H Beeps", True, COLOR_ACCENT_PURPLE), (btn_m2_rect.x + 22, btn_m2_rect.y + 10))
            else:
                bg_c = (28, 36, 52) if m2_hover else COLOR_PANEL_INNER
                pygame.draw.rect(screen, bg_c, btn_m2_rect, border_radius=6)
                pygame.draw.rect(screen, COLOR_BORDER, btn_m2_rect, width=1, border_radius=6)
                pygame.draw.circle(screen, (70, 80, 105), (btn_m2_rect.x + 12, btn_m2_rect.centery), 3)
                txt_c = COLOR_TEXT_PRIMARY if m2_hover else COLOR_TEXT_SECONDARY
                screen.blit(small_font.render("2: S&H Beeps", True, txt_c), (btn_m2_rect.x + 22, btn_m2_rect.y + 10))

            # --- Mode Switch Tab 3: Volume (Y-Axis) ---
            m3_active = (ui_mode == 3)
            m3_hover = btn_m3_rect.collidepoint(pygame.mouse.get_pos())
            if m3_active:
                pygame.draw.rect(screen, (58, 44, 14), btn_m3_rect, border_radius=6)
                pygame.draw.rect(screen, COLOR_ACCENT_GOLD, btn_m3_rect, width=2, border_radius=6)
                pygame.draw.circle(screen, COLOR_ACCENT_GOLD, (btn_m3_rect.x + 12, btn_m3_rect.centery), 4)
                screen.blit(small_font.render("3: Volume", True, COLOR_ACCENT_GOLD), (btn_m3_rect.x + 22, btn_m3_rect.y + 10))
            else:
                bg_c = (28, 36, 52) if m3_hover else COLOR_PANEL_INNER
                pygame.draw.rect(screen, bg_c, btn_m3_rect, border_radius=6)
                pygame.draw.rect(screen, COLOR_BORDER, btn_m3_rect, width=1, border_radius=6)
                pygame.draw.circle(screen, (70, 80, 105), (btn_m3_rect.x + 12, btn_m3_rect.centery), 3)
                txt_c = COLOR_TEXT_PRIMARY if m3_hover else COLOR_TEXT_SECONDARY
                screen.blit(small_font.render("3: Volume", True, txt_c), (btn_m3_rect.x + 22, btn_m3_rect.y + 10))

            # --- Mode Switch Tab 4: Panning (X-Axis) ---
            m4_active = (ui_mode == 4)
            m4_hover = btn_m4_rect.collidepoint(pygame.mouse.get_pos())
            if m4_active:
                pygame.draw.rect(screen, (14, 52, 42), btn_m4_rect, border_radius=6)
                pygame.draw.rect(screen, COLOR_ACCENT_GREEN, btn_m4_rect, width=2, border_radius=6)
                pygame.draw.circle(screen, COLOR_ACCENT_GREEN, (btn_m4_rect.x + 12, btn_m4_rect.centery), 4)
                screen.blit(small_font.render("4: Panning", True, COLOR_ACCENT_GREEN), (btn_m4_rect.x + 22, btn_m4_rect.y + 10))
            else:
                bg_c = (28, 36, 52) if m4_hover else COLOR_PANEL_INNER
                pygame.draw.rect(screen, bg_c, btn_m4_rect, border_radius=6)
                pygame.draw.rect(screen, COLOR_BORDER, btn_m4_rect, width=1, border_radius=6)
                pygame.draw.circle(screen, (70, 80, 105), (btn_m4_rect.x + 12, btn_m4_rect.centery), 3)
                txt_c = COLOR_TEXT_PRIMARY if m4_hover else COLOR_TEXT_SECONDARY
                screen.blit(small_font.render("4: Panning", True, txt_c), (btn_m4_rect.x + 22, btn_m4_rect.y + 10))

            # --- Mode Switch Tab 5: Tape Pitch (Varispeed) ---
            COLOR_ACCENT_PINK = (255, 105, 180)
            COLOR_ACCENT_ORANGE = (255, 145, 55)
            m5_active = (ui_mode == 5)
            m5_hover = btn_m5_rect.collidepoint(pygame.mouse.get_pos())
            if m5_active:
                pygame.draw.rect(screen, (62, 22, 46), btn_m5_rect, border_radius=6)
                pygame.draw.rect(screen, COLOR_ACCENT_PINK, btn_m5_rect, width=2, border_radius=6)
                pygame.draw.circle(screen, COLOR_ACCENT_PINK, (btn_m5_rect.x + 12, btn_m5_rect.centery), 4)
                screen.blit(small_font.render("5: Tape Pitch", True, COLOR_ACCENT_PINK), (btn_m5_rect.x + 22, btn_m5_rect.y + 10))
            else:
                bg_c = (28, 36, 52) if m5_hover else COLOR_PANEL_INNER
                pygame.draw.rect(screen, bg_c, btn_m5_rect, border_radius=6)
                pygame.draw.rect(screen, COLOR_BORDER, btn_m5_rect, width=1, border_radius=6)
                pygame.draw.circle(screen, (70, 80, 105), (btn_m5_rect.x + 12, btn_m5_rect.centery), 3)
                txt_c = COLOR_TEXT_PRIMARY if m5_hover else COLOR_TEXT_SECONDARY
                screen.blit(small_font.render("5: Tape Pitch", True, txt_c), (btn_m5_rect.x + 22, btn_m5_rect.y + 10))

            # --- Mode Switch Tab 6: Independent Pitch (Y) + Speed (X) ---
            COLOR_ACCENT_BLUE = (95, 165, 255)
            m6_active = (ui_mode == 6)
            m6_hover = btn_m6_rect.collidepoint(pygame.mouse.get_pos())
            if m6_active:
                pygame.draw.rect(screen, (65, 36, 14), btn_m6_rect, border_radius=6)
                pygame.draw.rect(screen, COLOR_ACCENT_ORANGE, btn_m6_rect, width=2, border_radius=6)
                pygame.draw.circle(screen, COLOR_ACCENT_ORANGE, (btn_m6_rect.x + 10, btn_m6_rect.centery), 4)
                screen.blit(small_font.render("6: Pitch+Spd", True, COLOR_ACCENT_ORANGE), (btn_m6_rect.x + 19, btn_m6_rect.y + 10))
            else:
                bg_c = (28, 36, 52) if m6_hover else COLOR_PANEL_INNER
                pygame.draw.rect(screen, bg_c, btn_m6_rect, border_radius=6)
                pygame.draw.rect(screen, COLOR_BORDER, btn_m6_rect, width=1, border_radius=6)
                pygame.draw.circle(screen, (70, 80, 105), (btn_m6_rect.x + 10, btn_m6_rect.centery), 3)
                txt_c = COLOR_TEXT_PRIMARY if m6_hover else COLOR_TEXT_SECONDARY
                screen.blit(small_font.render("6: Pitch+Spd", True, txt_c), (btn_m6_rect.x + 19, btn_m6_rect.y + 10))

            # --- Mode Switch Tab 7: 1D Stereo Reverb (Y-Axis) ---
            m7_active = (ui_mode == 7)
            m7_hover = btn_m7_rect.collidepoint(pygame.mouse.get_pos())
            if m7_active:
                pygame.draw.rect(screen, (20, 38, 72), btn_m7_rect, border_radius=6)
                pygame.draw.rect(screen, COLOR_ACCENT_BLUE, btn_m7_rect, width=2, border_radius=6)
                pygame.draw.circle(screen, COLOR_ACCENT_BLUE, (btn_m7_rect.x + 10, btn_m7_rect.centery), 4)
                screen.blit(small_font.render("7: Reverb", True, COLOR_ACCENT_BLUE), (btn_m7_rect.x + 19, btn_m7_rect.y + 10))
            else:
                bg_c = (28, 36, 52) if m7_hover else COLOR_PANEL_INNER
                pygame.draw.rect(screen, bg_c, btn_m7_rect, border_radius=6)
                pygame.draw.rect(screen, COLOR_BORDER, btn_m7_rect, width=1, border_radius=6)
                pygame.draw.circle(screen, (70, 80, 105), (btn_m7_rect.x + 10, btn_m7_rect.centery), 3)
                txt_c = COLOR_TEXT_PRIMARY if m7_hover else COLOR_TEXT_SECONDARY
                screen.blit(small_font.render("7: Reverb", True, txt_c), (btn_m7_rect.x + 19, btn_m7_rect.y + 10))

            screen.blit(mini_font.render("[M: cycle | V: mute]", True, COLOR_TEXT_MUTED), (btn_m7_rect.right + 10, 27))

            status_text = "● MUTED" if vis["muted"] else "● AUDIO ACTIVE"
            status_col = COLOR_RAW_RED if vis["muted"] else COLOR_ACCENT_CYAN
            screen.blit(small_font.render(status_text, True, status_col), (width - 135, 24))

            # ==================================================================
            # LEFT SECTION: AUDIO STEM SELECTOR
            # ==================================================================
            stem_panel_rect = pygame.Rect(stem_box_x, stem_box_y, stem_box_w, stem_box_h)
            pygame.draw.rect(screen, COLOR_PANEL, stem_panel_rect, border_radius=8)
            pygame.draw.rect(screen, COLOR_BORDER, stem_panel_rect, width=1, border_radius=8)

            screen.blit(card_title_font.render("Choose Audio", True, COLOR_TEXT_PRIMARY), (stem_box_x + 16, stem_box_y + 16))

            current_mouse_pos = pygame.mouse.get_pos()
            btn_y = stem_box_y + 48
            btn_h = 42
            btn_spacing = 8
            new_track_buttons = []

            for idx, t_path in enumerate(available_tracks):
                fname = os.path.basename(t_path)
                track_name = os.path.splitext(fname)[0]
                is_active = (os.path.normpath(t_path) == os.path.normpath(engine.audio_path))

                btn_rect = pygame.Rect(stem_box_x + 10, btn_y, stem_box_w - 20, btn_h)
                new_track_buttons.append((btn_rect, t_path))

                is_hovered = btn_rect.collidepoint(current_mouse_pos)

                if is_active:
                    pygame.draw.rect(screen, (20, 48, 70), btn_rect, border_radius=6)
                    pygame.draw.rect(screen, COLOR_ACCENT_CYAN, btn_rect, width=2, border_radius=6)
                    pygame.draw.circle(screen, COLOR_ACCENT_CYAN, (stem_box_x + 24, btn_y + btn_h // 2), 4)
                    screen.blit(small_font.render(track_name, True, COLOR_ACCENT_CYAN), (stem_box_x + 36, btn_y + 13))
                else:
                    bg_col = (28, 36, 52) if is_hovered else COLOR_PANEL_INNER
                    pygame.draw.rect(screen, bg_col, btn_rect, border_radius=6)
                    pygame.draw.rect(screen, COLOR_BORDER, btn_rect, width=1, border_radius=6)
                    pygame.draw.circle(screen, (70, 80, 105), (stem_box_x + 24, btn_y + btn_h // 2), 3)
                    txt_col = COLOR_TEXT_PRIMARY if is_hovered else COLOR_TEXT_SECONDARY
                    screen.blit(small_font.render(track_name, True, txt_col), (stem_box_x + 36, btn_y + 13))

                btn_y += btn_h + btn_spacing

            track_buttons_last_frame = new_track_buttons

            hint_surf = small_font.render("press space to change the audio", True, COLOR_TEXT_MUTED)
            screen.blit(hint_surf, (stem_box_x + (stem_box_w - hint_surf.get_width()) // 2, btn_y + 16))

            # Subtle Volume & Pan status footer at bottom of left panel
            vol_footer_y = stem_box_y + stem_box_h - 34
            p_val = vis["pan"]
            pan_short = "C" if 0.45 <= p_val <= 0.55 else (f"L{int(round((0.5 - p_val) * 200))}" if p_val < 0.5 else f"R{int(round((p_val - 0.5) * 200))}")
            vol_lbl = f"Vol: MUTED | Pan: {pan_short}" if vis["muted"] else f"Vol: {int(round(vis['volume'] * 100))}% | Pan: {pan_short}"
            vol_col = COLOR_RAW_RED if vis["muted"] else COLOR_TEXT_MUTED
            vf_surf = mini_font.render(vol_lbl, True, vol_col)
            screen.blit(vf_surf, (stem_box_x + (stem_box_w - vf_surf.get_width()) // 2, vol_footer_y))

            # ==================================================================
            # CENTER SECTION: THE 2D INTERACTION PAD
            # ==================================================================
            pygame.draw.rect(screen, COLOR_PANEL, (pad_box_x, pad_box_y, pad_box_w, pad_box_h), border_radius=8)
            pygame.draw.rect(screen, COLOR_BORDER, (pad_box_x, pad_box_y, pad_box_w, pad_box_h), width=1, border_radius=8)

            # Pad Surface (500 x 500 px)
            pygame.draw.rect(screen, COLOR_PANEL_INNER, (pad_x, pad_y, pad_w, pad_h), border_radius=6)
            pygame.draw.rect(screen, COLOR_BORDER, (pad_x, pad_y, pad_w, pad_h), width=1, border_radius=6)

            # Subdivisions
            for frac in [0.25, 0.50, 0.75]:
                gx = pad_x + int(frac * pad_w)
                col_g = COLOR_GRID_ACTIVE if frac == 0.50 else COLOR_GRID
                pygame.draw.line(screen, col_g, (gx, pad_y), (gx, pad_y + pad_h), 1)
                
                gy = pad_y + int(frac * pad_h)
                pygame.draw.line(screen, col_g, (pad_x, gy), (pad_x + pad_w, gy), 1)

            # Dynamic Zone Labels depending on UI Mode
            if ui_mode == 1:
                screen.blit(small_font.render("Bright + Continuous", True, (90, 110, 145)), (pad_x + 14, pad_y + 12))
                screen.blit(small_font.render("Bright + Fast Flutter", True, (135, 95, 175)), (pad_x + pad_w - 145, pad_y + 12))
                screen.blit(small_font.render("Deep + Continuous", True, (90, 110, 145)), (pad_x + 14, pad_y + pad_h - 26))
                screen.blit(small_font.render("Deep + Fast Flutter", True, (135, 95, 175)), (pad_x + pad_w - 140, pad_y + pad_h - 26))
            elif ui_mode == 2:
                screen.blit(small_font.render("Sharp Bleeps + Slow Pings", True, (100, 160, 200)), (pad_x + 14, pad_y + 12))
                screen.blit(small_font.render("Sharp Bleeps + Fast Stream", True, (175, 110, 255)), (pad_x + pad_w - 170, pad_y + 12))
                screen.blit(small_font.render("Warm Wood + Slow Pings", True, (90, 110, 145)), (pad_x + 14, pad_y + pad_h - 26))
                screen.blit(small_font.render("Warm Wood + Fast Stream", True, (140, 100, 180)), (pad_x + pad_w - 165, pad_y + pad_h - 26))
            elif ui_mode == 3:
                screen.blit(small_font.render("Full Volume (100%)", True, (195, 165, 80)), (pad_x + 14, pad_y + 12))
                screen.blit(small_font.render("Silent / Stopped (0%)", True, (165, 90, 90)), (pad_x + 14, pad_y + pad_h - 26))
            elif ui_mode == 4:
                screen.blit(small_font.render("← Hard Left (100% L)", True, (90, 180, 210)), (pad_x + 14, pad_y + 12))
                screen.blit(small_font.render("Hard Right (100% R) →", True, (90, 210, 150)), (pad_x + pad_w - 155, pad_y + 12))
            elif ui_mode == 5:
                screen.blit(small_font.render("+12 st (1 Octave Up)", True, (255, 130, 195)), (pad_x + 14, pad_y + 12))
                screen.blit(small_font.render("-12 st (1 Octave Down)", True, (185, 115, 175)), (pad_x + 14, pad_y + pad_h - 26))
            elif ui_mode == 6:
                screen.blit(small_font.render("High Pitch + Slow Speed", True, (220, 150, 95)), (pad_x + 14, pad_y + 12))
                screen.blit(small_font.render("High Pitch + Fast Speed", True, (255, 165, 80)), (pad_x + pad_w - 160, pad_y + 12))
                screen.blit(small_font.render("Deep Pitch + Slow Speed", True, (170, 115, 85)), (pad_x + 14, pad_y + pad_h - 26))
                screen.blit(small_font.render("Deep Pitch + Fast Speed", True, (215, 130, 75)), (pad_x + pad_w - 160, pad_y + pad_h - 26))
            else:
                screen.blit(small_font.render("Huge Cathedral (100% Reverb)", True, (125, 185, 255)), (pad_x + 14, pad_y + 12))
                screen.blit(small_font.render("Dry / Close (0% Reverb)", True, (110, 125, 155)), (pad_x + 14, pad_y + pad_h - 26))

            # Y-Axis: Vertical Rotated Label & Ticks
            COLOR_TICK_TEXT = (215, 225, 240)
            if ui_mode == 1:
                y_title_str = "Low-Pass Cutoff Frequency  →"
                y_ticks = [(0.0, "80 Hz"), (0.50, "800 Hz"), (1.0, "8 kHz")]
            elif ui_mode == 2:
                y_title_str = "Beep Timbre (Warm Wood ↔ Pure Sine ↔ Sharp)  →"
                y_ticks = [(0.0, "Warm Wood"), (0.50, "Pure Sine"), (1.0, "Sharp Sizzling")]
            elif ui_mode == 3:
                y_title_str = "Master Volume (Stop ↔ Full)  →"
                y_ticks = [(0.0, "0% Stop"), (0.50, "50%"), (1.0, "100%")]
            elif ui_mode == 4:
                y_title_str = "Y-Axis: Unused (Horizontal Panning Only)"
                y_ticks = []
            elif ui_mode == 5:
                y_title_str = "Tape Pitch + Speed (-12 st ↔ +12 st)  →"
                y_ticks = [(0.0, "-12 st"), (0.50, "0 st"), (1.0, "+12 st")]
            elif ui_mode == 6:
                y_title_str = "Independent Pitch (-12 st ↔ 0 st ↔ +12 st)  →"
                y_ticks = [(0.0, "-12 st"), (0.50, "0 st"), (1.0, "+12 st")]
            else:
                y_title_str = "Stereo Reverb (Dry ↔ Hall ↔ Cathedral)  →"
                y_ticks = [(0.0, "Dry"), (0.50, "Hall"), (1.0, "Cathedral")]

            y_axis_title = axis_title_font.render(y_title_str, True, (255, 210, 50))
            rot_y_title = pygame.transform.rotate(y_axis_title, 90)
            screen.blit(rot_y_title, (pad_box_x + 14, pad_y + (pad_h - rot_y_title.get_height()) // 2))

            for frac, lbl in y_ticks:
                ty = pad_y + pad_h - int(frac * pad_h)
                t_surf = axis_tick_font.render(lbl, True, COLOR_TICK_TEXT)
                screen.blit(t_surf, (pad_x - t_surf.get_width() - 8, ty - t_surf.get_height() // 2))
                pygame.draw.line(screen, COLOR_GRID_ACTIVE, (pad_x - 5, ty), (pad_x, ty), 1)

            # X-Axis Ticks & Label
            if ui_mode == 1:
                x_title_str = "Flutter Pulse  →"
                x_ticks = [(0.0, "Smooth"), (0.50, "5.4 Hz"), (1.0, "15 Hz")]
                x_col = (195, 130, 255)
            elif ui_mode == 2:
                x_title_str = "Beep Trigger Rate (Speed)  →"
                x_ticks = [(0.0, "2.0 Hz"), (0.50, "9.8 Hz"), (1.0, "22 Hz")]
                x_col = COLOR_ACCENT_GREEN
            elif ui_mode == 3:
                x_title_str = "X-Axis: Unused (Vertical Volume Control Only)"
                x_ticks = []
                x_col = COLOR_TEXT_MUTED
            elif ui_mode == 4:
                x_title_str = "Stereo Panning (Left ↔ Center ↔ Right)  →"
                x_ticks = [(0.0, "100% L"), (0.50, "Center"), (1.0, "100% R")]
                x_col = COLOR_ACCENT_GREEN
            elif ui_mode == 5:
                x_title_str = "X-Axis: Unused (Vertical Tape Pitch Only)"
                x_ticks = []
                x_col = COLOR_TEXT_MUTED
            elif ui_mode == 6:
                x_title_str = "Independent Playback Speed (0.5x ↔ 1.0x ↔ 2.0x)  →"
                x_ticks = [(0.0, "0.5x"), (0.50, "1.0x"), (1.0, "2.0x")]
                x_col = COLOR_ACCENT_ORANGE
            else:
                x_title_str = "X-Axis: Unused (Vertical Reverb Control Only)"
                x_ticks = []
                x_col = COLOR_TEXT_MUTED

            for frac, lbl in x_ticks:
                tx = pad_x + int(frac * pad_w)
                t_surf = axis_tick_font.render(lbl, True, COLOR_TICK_TEXT)
                screen.blit(t_surf, (tx - t_surf.get_width() // 2, pad_y + pad_h + 8))
                pygame.draw.line(screen, COLOR_GRID_ACTIVE, (tx, pad_y + pad_h), (tx, pad_y + pad_h + 5), 1)

            x_axis_title = axis_title_font.render(x_title_str, True, x_col)
            screen.blit(x_axis_title, (pad_x + (pad_w - x_axis_title.get_width()) // 2, pad_y + pad_h + 32))

            # Coordinates on Pad
            if ui_mode in (1, 2):
                raw_px = pad_x + int(vis["raw_x"] * pad_w)
                raw_py = pad_y + pad_h - int(vis["raw_y"] * pad_h)
                sm_px = pad_x + int(vis["smooth_x"] * pad_w)
                sm_py = pad_y + pad_h - int(vis["smooth_y"] * pad_h)
                puck_rad = 12 + int(pulse_val * 6)
                if ui_mode == 1:
                    puck_col = COLOR_ACCENT_PURPLE if vis["flutter_active"] else COLOR_ACCENT_CYAN
                else:
                    puck_col = COLOR_ACCENT_GREEN if pulse_val > 0.2 else COLOR_ACCENT_PURPLE
            elif ui_mode == 3:
                # Volume Layer (1D vertical): Full-width horizontal level bar across pad
                target_vol_ui = 0.0 if vis["muted"] else vis["volume"]
                actual_vol_ui = math.sqrt(max(0.0, vis["volume_gain"]))
                level_y = pad_y + pad_h - int(actual_vol_ui * pad_h)
                if actual_vol_ui > 0.0:
                    fill_h = pad_y + pad_h - level_y
                    vol_surf = pygame.Surface((pad_w - 2, max(1, fill_h)), pygame.SRCALPHA)
                    vol_surf.fill((255, 195, 0, 35))
                    screen.blit(vol_surf, (pad_x + 1, level_y))
                pygame.draw.line(screen, COLOR_RAW_RED if vis["muted"] else COLOR_ACCENT_GOLD, (pad_x, level_y), (pad_x + pad_w, level_y), 2)
                raw_px = pad_x + pad_w // 2
                raw_py = pad_y + pad_h - int(target_vol_ui * pad_h)
                sm_px = raw_px
                sm_py = level_y
                puck_rad = 10 + int(actual_vol_ui * 8)
                puck_col = COLOR_RAW_RED if vis["muted"] else COLOR_ACCENT_GOLD
            elif ui_mode == 4:
                # Panning Mode (1D horizontal X-axis): Vertical bar radiating left/right from Center
                target_pan_ui = vis["pan"]
                actual_pan_ui = vis["current_pan"]
                center_x = pad_x + pad_w // 2
                level_x = pad_x + int(actual_pan_ui * pad_w)
                left_fill = min(center_x, level_x)
                fill_w = abs(level_x - center_x)
                if fill_w > 1:
                    pan_surf = pygame.Surface((fill_w, pad_h - 2), pygame.SRCALPHA)
                    pan_surf.fill((0, 230, 118, 35))
                    screen.blit(pan_surf, (left_fill, pad_y + 1))
                pygame.draw.line(screen, COLOR_ACCENT_GREEN, (level_x, pad_y), (level_x, pad_y + pad_h), 2)
                raw_px = pad_x + int(target_pan_ui * pad_w)
                raw_py = pad_y + pad_h // 2
                sm_px = level_x
                sm_py = raw_py
                puck_rad = 13
                puck_col = COLOR_ACCENT_GREEN
            elif ui_mode == 5:
                # Pitch Modulator Mode (1D vertical Y-axis): Horizontal bar radiating from 0 st Center
                target_pitch_ui = vis["pitch"]
                actual_pitch_ui = (vis["pitch_semitones"] / 24.0) + 0.5
                center_y = pad_y + pad_h // 2
                level_y = pad_y + pad_h - int(actual_pitch_ui * pad_h)
                top_fill = min(center_y, level_y)
                fill_h = abs(level_y - center_y)
                if fill_h > 1:
                    pitch_surf = pygame.Surface((pad_w - 2, fill_h), pygame.SRCALPHA)
                    pitch_surf.fill((255, 105, 180, 35))
                    screen.blit(pitch_surf, (pad_x + 1, top_fill))
                pygame.draw.line(screen, COLOR_ACCENT_PINK, (pad_x, level_y), (pad_x + pad_w, level_y), 2)
                raw_px = pad_x + pad_w // 2
                raw_py = pad_y + pad_h - int(target_pitch_ui * pad_h)
                sm_px = raw_px
                sm_py = level_y
                puck_rad = 13
                puck_col = COLOR_ACCENT_PINK
            elif ui_mode == 6:
                # Mode 6 (2D Independent Pitch + Speed)
                target_pitch_ui = vis["pitch"]
                actual_pitch_ui = (vis["pitch_semitones"] / 24.0) + 0.5
                target_speed_ui = vis["speed"]
                sr_val = max(0.5, vis["speed_ratio"])
                actual_speed_ui = 0.5 + 0.5 * math.log2(sr_val)
                raw_px = pad_x + int(target_speed_ui * pad_w)
                raw_py = pad_y + pad_h - int(target_pitch_ui * pad_h)
                sm_px = pad_x + int(max(0.0, min(1.0, actual_speed_ui)) * pad_w)
                sm_py = pad_y + pad_h - int(max(0.0, min(1.0, actual_pitch_ui)) * pad_h)
                puck_rad = 13
                puck_col = COLOR_ACCENT_ORANGE
            else:
                # Mode 7 (1D Stereo Reverb on Y-axis): Full-width horizontal level bar
                target_rev_ui = vis["reverb"]
                actual_rev_ui = vis["current_reverb"]
                level_y = pad_y + pad_h - int(actual_rev_ui * pad_h)
                if actual_rev_ui > 0.0:
                    fill_h = pad_y + pad_h - level_y
                    rev_surf = pygame.Surface((pad_w - 2, max(1, fill_h)), pygame.SRCALPHA)
                    rev_surf.fill((95, 165, 255, 38))
                    screen.blit(rev_surf, (pad_x + 1, level_y))
                pygame.draw.line(screen, COLOR_ACCENT_BLUE, (pad_x, level_y), (pad_x + pad_w, level_y), 2)
                raw_px = pad_x + pad_w // 2
                raw_py = pad_y + pad_h - int(target_rev_ui * pad_h)
                sm_px = raw_px
                sm_py = level_y
                puck_rad = 11 + int(actual_rev_ui * 8)
                puck_col = COLOR_ACCENT_BLUE

            # Smoothing Connector Line
            pygame.draw.line(screen, (85, 100, 135), (raw_px, raw_py), (sm_px, sm_py), 1)

            # Raw / Target Cursor Indicator (Red)
            pygame.draw.circle(screen, COLOR_RAW_RED, (raw_px, raw_py), 4)

            # Smoothed Audio Puck
            pygame.draw.circle(screen, puck_col, (sm_px, sm_py), puck_rad, 2)
            pygame.draw.circle(screen, COLOR_TEXT_PRIMARY, (sm_px, sm_py), 4)

            # ==================================================================
            # RIGHT SECTION: PARAMETER CARDS
            # ==================================================================

            # ------------------------------------------------------------------
            # CARD 1: VERTICAL AXIS (SOUND BRIGHTNESS / TIMBRE)
            # ------------------------------------------------------------------
            c1_y = pad_box_y
            c1_h = 210
            c1_rect = pygame.Rect(side_x, c1_y, side_w, c1_h)
            pygame.draw.rect(screen, COLOR_PANEL, c1_rect, border_radius=8)
            pygame.draw.rect(screen, COLOR_BORDER, c1_rect, width=1, border_radius=8)

            if ui_mode == 1:
                c1_title = "Y-Axis: Sound Brightness (Filter)"
                cutoff_val_str = f"Filter Cutoff: {vis['cutoff_hz']:5.0f} Hz"
                mood_str = "Deep underwater rumble (highs cut off)" if vis["cutoff_hz"] < 400 else ("Warm midrange ambient" if vis["cutoff_hz"] < 2500 else "Bright, open, airy ambient")
            elif ui_mode == 2:
                c1_title = "Y-Axis: Timbre (Warm Wood ↔ Sine ↔ Sharp)"
                sy = vis['smooth_y']
                if sy > 0.52:
                    pct = int((sy - 0.5) * 200)
                    cutoff_val_str = f"Timbre: +{pct}% Brightness (High Harmonics)"
                    mood_str = "Sharp, biting, crystalline sci-fi computer data buzz"
                elif sy < 0.48:
                    pct = int((0.5 - sy) * 200)
                    cutoff_val_str = f"Timbre: +{pct}% Warmth (Sub-Octave & Mallet)"
                    mood_str = "Deep, velvety warm wooden mallet & sub-octave bloom"
                else:
                    cutoff_val_str = "Timbre: Pure Sine Wave (Neutral Center)"
                    mood_str = "Pure, smooth fundamental sine wave (zero harshness)"
            elif ui_mode == 3:
                c1_title = "Y-Axis: Master Volume (Clean Audio)"
                cutoff_val_str = "Volume: MUTED (Stopped)" if vis["muted"] else f"Target Volume: {int(round(vis['volume'] * 100)):3d}%"
                mood_str = "Music completely stopped (silence)" if (vis["muted"] or vis["volume"] < 0.02) else ("Soft background presence" if vis["volume"] < 0.5 else "Full soundscape volume")
            elif ui_mode == 4:
                c1_title = "Y-Axis: Unused (1D Panning Mode)"
                cutoff_val_str = "Clean Unfiltered Audio"
                mood_str = "Move left/right on the pad to control Stereo Panning"
            elif ui_mode == 5:
                c1_title = "Y-Axis: Tape Pitch (Linked Speed)"
                st = vis["pitch_semitones"]
                ratio = vis["pitch_ratio"]
                sign = "+" if st >= 0.05 else ""
                cutoff_val_str = f"Pitch: {sign}{st:4.1f} st  ({ratio:.2f}x speed)"
                mood_str = "Deep, slowed-down sub-octave feel" if st < -2.0 else ("Original natural pitch & tempo" if abs(st) <= 2.0 else "High, bright, ethereal pitched-up feel")
            elif ui_mode == 6:
                c1_title = "Y-Axis: Independent Pitch (Time-Preserving)"
                st = vis["pitch_semitones"]
                sign = "+" if st >= 0.05 else ""
                cutoff_val_str = f"Pitch: {sign}{st:4.1f} semitones"
                mood_str = "Pitch shifted independently of playback speed (Phase Vocoder)"
            else:
                c1_title = "Y-Axis: Stereo Reverb (Space & Decay)"
                rv = vis["current_reverb"]
                cutoff_val_str = f"Reverb Depth: {int(round(rv * 100)):3d}%"
                mood_str = "Dry, close, intimate sound" if rv < 0.15 else ("Warm room / concert hall acoustics" if rv < 0.65 else "Vast, dreamy cathedral ambience")

            screen.blit(card_title_font.render(c1_title, True, COLOR_ACCENT_GOLD), (side_x + 18, c1_y + 12))
            screen.blit(big_stat_font.render(cutoff_val_str, True, COLOR_TEXT_PRIMARY), (side_x + 18, c1_y + 36))
            screen.blit(small_font.render(f"Timbre: {mood_str}", True, COLOR_TEXT_SECONDARY), (side_x + 18, c1_y + 64))

            # Spectrum Visualizer
            sgraph_x = side_x + 18
            sgraph_y = c1_y + 88
            sgraph_w = side_w - 36
            sgraph_h = 86

            pygame.draw.rect(screen, COLOR_PANEL_INNER, (sgraph_x, sgraph_y, sgraph_w, sgraph_h), border_radius=6)
            pygame.draw.rect(screen, COLOR_BORDER, (sgraph_x, sgraph_y, sgraph_w, sgraph_h), width=1, border_radius=6)

            num_bars = len(smooth_bands)
            bar_spacing = 2
            total_bar_w = (sgraph_w - (num_bars * bar_spacing)) / float(num_bars)
            max_mag_scale = 0.008

            log_min = math.log10(vis["min_freq"])
            log_max = math.log10(vis["max_freq"])
            log_range = log_max - log_min

            spec_col = COLOR_ACCENT_CYAN if active_mode == LowPassAudioEngine.MODE_AMBIENT_FLUTTER else COLOR_ACCENT_PURPLE

            for i in range(num_bars):
                mag = smooth_bands[i]
                norm_mag = min(1.0, mag / max_mag_scale)
                h_frac = math.sqrt(norm_mag)
                b_height = int(h_frac * (sgraph_h - 10))

                bx = int(sgraph_x + i * (total_bar_w + bar_spacing)) + 1
                by = sgraph_y + sgraph_h - b_height - 6

                if b_height > 2:
                    pygame.draw.rect(screen, spec_col, (bx, by, max(2, int(total_bar_w)), b_height), border_radius=2)

            # Cutoff Frequency Line on Spectrum
            cutoff_frac = max(0.0, min(1.0, (math.log10(vis["cutoff_hz"]) - log_min) / log_range))
            cutoff_x = sgraph_x + int(cutoff_frac * sgraph_w)

            if cutoff_x < sgraph_x + sgraph_w:
                shade_w = (sgraph_x + sgraph_w) - cutoff_x
                shade_surf = pygame.Surface((shade_w, sgraph_h), pygame.SRCALPHA)
                shade_surf.fill((10, 12, 20, 180))
                screen.blit(shade_surf, (cutoff_x, sgraph_y))

            pygame.draw.line(screen, COLOR_ACCENT_GOLD, (cutoff_x, sgraph_y), (cutoff_x, sgraph_y + sgraph_h), 2)
            screen.blit(mini_font.render("CUTOFF", True, COLOR_ACCENT_GOLD), (cutoff_x - 22, sgraph_y + 4))

            min_lbl = f"{int(vis['min_freq'])} Hz"
            screen.blit(small_font.render(f"Bass ({min_lbl})", True, COLOR_TEXT_MUTED), (sgraph_x + 4, sgraph_y + sgraph_h + 4))
            screen.blit(small_font.render("Treble (8 kHz)", True, COLOR_TEXT_MUTED), (sgraph_x + sgraph_w - 80, sgraph_y + sgraph_h + 4))

            # ------------------------------------------------------------------
            # CARD 2: HORIZONTAL AXIS (RHYTHMIC FLUTTER OR S&H SPEED)
            # ------------------------------------------------------------------
            c2_y = c1_y + c1_h + 12
            c2_h = 195
            c2_rect = pygame.Rect(side_x, c2_y, side_w, c2_h)
            pygame.draw.rect(screen, COLOR_PANEL, c2_rect, border_radius=8)
            pygame.draw.rect(screen, COLOR_BORDER, c2_rect, width=1, border_radius=8)

            pbox_x = side_x + 18
            pbox_y = c2_y + 88
            pbox_w = side_w - 36
            pbox_h = 86

            pygame.draw.rect(screen, COLOR_PANEL_INNER, (pbox_x, pbox_y, pbox_w, pbox_h), border_radius=6)
            pygame.draw.rect(screen, COLOR_BORDER, (pbox_x, pbox_y, pbox_w, pbox_h), width=1, border_radius=6)

            if ui_mode == 3:
                # Mode 3 (Volume Layer): Clean 1D Output Level Meter
                screen.blit(card_title_font.render("X-Axis: Unused (1D Volume Layer)", True, COLOR_TEXT_SECONDARY), (side_x + 18, c2_y + 12))
                status_v = "STOPPED / MUTED" if (vis["muted"] or vis["volume"] < 0.02) else f"Output Level: {int(round(math.sqrt(max(0.0, vis['volume_gain'])) * 100)):3d}%"
                screen.blit(big_stat_font.render(status_v, True, COLOR_RAW_RED if vis["muted"] else COLOR_ACCENT_GOLD), (side_x + 18, c2_y + 36))
                screen.blit(small_font.render("Move up/down on the pad to fade; press V to instant mute", True, COLOR_TEXT_SECONDARY), (side_x + 18, c2_y + 64))

                bar_x = pbox_x + 16
                bar_w = pbox_w - 32
                actual_v = math.sqrt(max(0.0, vis["volume_gain"]))
                screen.blit(mini_font.render("MASTER OUTPUT LEVEL", True, COLOR_TEXT_MUTED), (bar_x, pbox_y + 18))
                pygame.draw.rect(screen, (25, 32, 48), (bar_x, pbox_y + 38, bar_w, 22), border_radius=5)
                if actual_v > 0:
                    pygame.draw.rect(screen, COLOR_ACCENT_GOLD, (bar_x, pbox_y + 38, int(bar_w * actual_v), 22), border_radius=5)

            elif ui_mode == 4:
                # Mode 4 (Panning Mode): X-Axis Stereo L <-> R Balance Meter
                screen.blit(card_title_font.render("X-Axis: Stereo Panning (Left ↔ Right)", True, COLOR_ACCENT_GREEN), (side_x + 18, c2_y + 12))
                pv = vis["current_pan"]
                pan_read = "CENTER (50/50)" if 0.46 <= pv <= 0.54 else (f"{int(round((0.5 - pv) * 200))}% LEFT" if pv < 0.5 else f"{int(round((pv - 0.5) * 200))}% RIGHT")
                screen.blit(big_stat_font.render(f"Balance: {pan_read}", True, COLOR_TEXT_PRIMARY), (side_x + 18, c2_y + 36))
                screen.blit(small_font.render("Move left/right on the pad: Left = 100% L, Middle = Center, Right = 100% R", True, COLOR_TEXT_SECONDARY), (side_x + 18, c2_y + 64))

                bar_x = pbox_x + 28
                bar_w = pbox_w - 56
                bar_y = pbox_y + 38
                center_x = bar_x + bar_w // 2
                pan_x = bar_x + int(pv * bar_w)

                screen.blit(small_font.render("L", True, COLOR_ACCENT_CYAN), (pbox_x + 10, bar_y + 2))
                screen.blit(small_font.render("R", True, COLOR_ACCENT_GREEN), (pbox_x + pbox_w - 20, bar_y + 2))
                pygame.draw.rect(screen, (25, 32, 48), (bar_x, bar_y, bar_w, 20), border_radius=5)
                pygame.draw.line(screen, COLOR_TEXT_MUTED, (center_x, bar_y - 3), (center_x, bar_y + 23), 1)
                fill_left = min(center_x, pan_x)
                fill_w = abs(pan_x - center_x)
                if fill_w > 1:
                    pygame.draw.rect(screen, COLOR_ACCENT_GREEN, (fill_left, bar_y + 2, fill_w, 16), border_radius=3)
                pygame.draw.circle(screen, COLOR_TEXT_PRIMARY, (pan_x, bar_y + 10), 7)

            elif ui_mode == 5:
                # Mode 5 (1D Pitch Mode): Visual Pitch Bar (-12 st <-> 0 st <-> +12 st)
                screen.blit(card_title_font.render("X-Axis: Unused (1D Pitch Mode)", True, COLOR_TEXT_SECONDARY), (side_x + 18, c2_y + 12))
                st = vis["pitch_semitones"]
                sign = "+" if st >= 0.05 else ""
                screen.blit(big_stat_font.render(f"Shift: {sign}{st:4.1f} semitones", True, COLOR_ACCENT_PINK), (side_x + 18, c2_y + 36))
                screen.blit(small_font.render("Move up/down on the pad: Bottom = -12 st, Middle = 0 st, Top = +12 st", True, COLOR_TEXT_SECONDARY), (side_x + 18, c2_y + 64))

                bar_x = pbox_x + 42
                bar_w = pbox_w - 84
                bar_y = pbox_y + 38
                center_x = bar_x + bar_w // 2
                p_norm = (st / 24.0) + 0.5
                p_x = bar_x + int(p_norm * bar_w)

                screen.blit(mini_font.render("-12", True, COLOR_TEXT_MUTED), (pbox_x + 10, bar_y + 4))
                screen.blit(mini_font.render("+12", True, COLOR_TEXT_MUTED), (pbox_x + pbox_w - 32, bar_y + 4))
                pygame.draw.rect(screen, (25, 32, 48), (bar_x, bar_y, bar_w, 20), border_radius=5)
                pygame.draw.line(screen, COLOR_TEXT_MUTED, (center_x, bar_y - 3), (center_x, bar_y + 23), 1)
                fill_left = min(center_x, p_x)
                fill_w = abs(p_x - center_x)
                if fill_w > 1:
                    pygame.draw.rect(screen, COLOR_ACCENT_PINK, (fill_left, bar_y + 2, fill_w, 16), border_radius=3)
                pygame.draw.circle(screen, COLOR_TEXT_PRIMARY, (p_x, bar_y + 10), 7)

            elif ui_mode == 6:
                # Mode 6 (Independent Pitch + Speed): X-Axis Speed Meter
                screen.blit(card_title_font.render("X-Axis: Independent Speed (Pitch-Preserving)", True, COLOR_ACCENT_ORANGE), (side_x + 18, c2_y + 12))
                sr_val = vis["speed_ratio"]
                sp_desc = "Slow-motion stretch" if sr_val < 0.85 else ("Normal original tempo" if sr_val <= 1.15 else "Accelerated double-time")
                screen.blit(big_stat_font.render(f"Speed: {sr_val:4.2f}x  ({int(round(sr_val * 100))}%)", True, COLOR_TEXT_PRIMARY), (side_x + 18, c2_y + 36))
                screen.blit(small_font.render(f"{sp_desc} — pitch stays locked to Y-axis", True, COLOR_TEXT_SECONDARY), (side_x + 18, c2_y + 64))

                bar_x = pbox_x + 48
                bar_w = pbox_w - 96
                bar_y = pbox_y + 38
                center_x = bar_x + bar_w // 2
                s_norm = 0.5 + 0.5 * math.log2(max(0.5, sr_val))
                s_x = bar_x + int(max(0.0, min(1.0, s_norm)) * bar_w)

                screen.blit(mini_font.render("0.5x", True, COLOR_TEXT_MUTED), (pbox_x + 12, bar_y + 4))
                screen.blit(mini_font.render("2.0x", True, COLOR_TEXT_MUTED), (pbox_x + pbox_w - 36, bar_y + 4))
                pygame.draw.rect(screen, (25, 32, 48), (bar_x, bar_y, bar_w, 20), border_radius=5)
                pygame.draw.line(screen, COLOR_TEXT_MUTED, (center_x, bar_y - 3), (center_x, bar_y + 23), 1)
                fill_left = min(center_x, s_x)
                fill_w = abs(s_x - center_x)
                if fill_w > 1:
                    pygame.draw.rect(screen, COLOR_ACCENT_ORANGE, (fill_left, bar_y + 2, fill_w, 16), border_radius=3)
                pygame.draw.circle(screen, COLOR_TEXT_PRIMARY, (s_x, bar_y + 10), 7)

            elif ui_mode == 7:
                # Mode 7 (1D Reverb Mode): Space & Wet/Dry Bar
                screen.blit(card_title_font.render("X-Axis: Unused (1D Reverb Mode)", True, COLOR_TEXT_SECONDARY), (side_x + 18, c2_y + 12))
                rv = vis["current_reverb"]
                space_lbl = "Dry (0%)" if rv < 0.08 else ("Small Room" if rv < 0.35 else ("Concert Hall" if rv < 0.72 else "Vast Cathedral"))
                screen.blit(big_stat_font.render(f"Space: {space_lbl}", True, COLOR_ACCENT_BLUE), (side_x + 18, c2_y + 36))
                screen.blit(small_font.render("Move up/down on the pad: Bottom = Dry, Middle = Hall, Top = Cathedral", True, COLOR_TEXT_SECONDARY), (side_x + 18, c2_y + 64))

                bar_x = pbox_x + 16
                bar_w = pbox_w - 32
                screen.blit(mini_font.render("REVERB WETNESS & ROOM SIZE", True, COLOR_TEXT_MUTED), (bar_x, pbox_y + 18))
                pygame.draw.rect(screen, (25, 32, 48), (bar_x, pbox_y + 38, bar_w, 22), border_radius=5)
                if rv > 0.0:
                    pygame.draw.rect(screen, COLOR_ACCENT_BLUE, (bar_x, pbox_y + 38, int(bar_w * rv), 22), border_radius=5)

            elif ui_mode == 1:
                # Mode 1 Original Readout & Wave
                screen.blit(card_title_font.render("X-Axis: Rhythmic Flutter (Pulse)", True, COLOR_ACCENT_PURPLE), (side_x + 18, c2_y + 12))
                fl_text = f"Flutter Rate: {vis['flutter_rate_hz']:4.1f} Pulses / sec" if vis["flutter_active"] else "Flutter Rate: OFF (Smooth Drone)"
                screen.blit(big_stat_font.render(fl_text, True, COLOR_TEXT_PRIMARY), (side_x + 18, c2_y + 36))
                effect_desc = "Chopping the ambient drone into rapid pulsating energy" if vis["flutter_active"] else "Sound flows continuously without rhythm interruptions"
                screen.blit(small_font.render(effect_desc, True, COLOR_TEXT_SECONDARY), (side_x + 18, c2_y + 64))

                light_cx = pbox_x + 45
                light_cy = pbox_y + 43
                light_rad = 14 + int(pulse_val * 14)
                light_alpha = int(pulse_val * 220)
                
                if vis["flutter_active"]:
                    pygame.draw.circle(screen, (80, 40, 120), (light_cx, light_cy), 28)
                    pulse_surf = pygame.Surface((60, 60), pygame.SRCALPHA)
                    pygame.draw.circle(pulse_surf, (180, 115, 255, light_alpha), (30, 30), light_rad)
                    screen.blit(pulse_surf, (light_cx - 30, light_cy - 30))
                    pygame.draw.circle(screen, COLOR_TEXT_PRIMARY, (light_cx, light_cy), 5)
                else:
                    pygame.draw.circle(screen, (30, 40, 60), (light_cx, light_cy), 18)
                    pygame.draw.circle(screen, COLOR_ACCENT_CYAN, (light_cx, light_cy), 6)

                screen.blit(small_font.render("Live Pulse", True, COLOR_TEXT_MUTED), (light_cx - 26, light_cy + 24))

                wave_x = pbox_x + 105
                wave_y = pbox_y + 12
                wave_w = pbox_w - 118
                wave_h = pbox_h - 24

                if vis["flutter_active"]:
                    pts = []
                    for px in range(wave_w):
                        t_val = (px / float(wave_w)) * 4.0 * np.pi
                        lfo_val = 0.5 + 0.5 * math.cos(t_val + vis["flutter_phase"])
                        g_val = max(0.0, min(1.0, (lfo_val - 0.35) * 5.0))
                        py = wave_y + wave_h - 4 - int(g_val * (wave_h - 8))
                        pts.append((wave_x + px, py))
                    if len(pts) > 1:
                        pygame.draw.lines(screen, COLOR_ACCENT_PURPLE, False, pts, 2)
                else:
                    pygame.draw.line(screen, COLOR_ACCENT_CYAN, (wave_x, wave_y + wave_h // 2), (wave_x + wave_w, wave_y + wave_h // 2), 2)
                    screen.blit(small_font.render("Continuous Sustained Drone", True, (90, 110, 145)), (wave_x + 20, wave_y + wave_h // 2 - 18))

            else:
                # Mode 2 S&H Readout & Stepper
                screen.blit(card_title_font.render("X-Axis: S&H Trigger Rate (Speed)", True, COLOR_ACCENT_GREEN), (side_x + 18, c2_y + 12))
                rate_str = f"Beep Rate: {vis['beep_rate_hz']:4.1f} Beeps / sec"
                screen.blit(big_stat_font.render(rate_str, True, COLOR_TEXT_PRIMARY), (side_x + 18, c2_y + 36))
                cur_note_str = f"Current Pitch: {vis['current_beep_pitch']:5.1f} Hz | S&H Synthesizer"
                screen.blit(small_font.render(cur_note_str, True, COLOR_ACCENT_GREEN), (side_x + 18, c2_y + 64))

                led_cx = pbox_x + 45
                led_cy = pbox_y + 43
                led_glow = int(pulse_val * 240)
                led_rad = 12 + int(pulse_val * 10)

                pygame.draw.circle(screen, (20, 50, 35), (led_cx, led_cy), 26)
                if led_glow > 20:
                    glow_surf = pygame.Surface((56, 56), pygame.SRCALPHA)
                    pygame.draw.circle(glow_surf, (0, 230, 118, led_glow), (28, 28), led_rad)
                    screen.blit(glow_surf, (led_cx - 28, led_cy - 28))
                pygame.draw.circle(screen, (180, 255, 210) if pulse_val > 0.4 else (40, 100, 60), (led_cx, led_cy), 6)
                screen.blit(small_font.render("S&H Clock", True, COLOR_TEXT_MUTED), (led_cx - 28, led_cy + 24))

                matrix_x = pbox_x + 105
                matrix_y = pbox_y + 10
                matrix_w = pbox_w - 118
                matrix_h = pbox_h - 20

                for row_y in [0.25, 0.50, 0.75]:
                    gy = matrix_y + int(row_y * matrix_h)
                    pygame.draw.line(screen, (25, 34, 50), (matrix_x, gy), (matrix_x + matrix_w, gy), 1)

                history = vis["beep_history"]
                if len(history) >= 2:
                    step_w = matrix_w / max(1, len(history))
                    for idx, (p_hz, _) in enumerate(history):
                        p_norm = max(0.0, min(1.0, (math.log(p_hz) - math.log(220.0)) / (math.log(1760.0) - math.log(220.0))))
                        bar_h = int(p_norm * (matrix_h - 8)) + 4
                        bx = int(matrix_x + idx * step_w)
                        by = matrix_y + matrix_h - bar_h
                        bar_col = COLOR_ACCENT_GREEN if idx == len(history) - 1 else (60, 130, 100)
                        pygame.draw.rect(screen, bar_col, (bx, by, max(3, int(step_w) - 2), bar_h), border_radius=2)

                screen.blit(mini_font.render("S&H Random Note Stepper", True, (70, 100, 125)), (matrix_x + 6, matrix_y + 2))

            # ------------------------------------------------------------------
            # CARD 3: MOTION SMOOTHING (ANTI-JITTER)
            # ------------------------------------------------------------------
            c3_y = c2_y + c2_h + 12
            c3_h = pad_box_h - (c1_h + c2_h + 24)
            c3_rect = pygame.Rect(side_x, c3_y, side_w, c3_h)
            pygame.draw.rect(screen, COLOR_PANEL, c3_rect, border_radius=8)
            pygame.draw.rect(screen, COLOR_BORDER, c3_rect, width=1, border_radius=8)

            screen.blit(card_title_font.render("Motion Smoothing (Anti-Jitter)", True, COLOR_TEXT_PRIMARY), (side_x + 18, c3_y + 12))

            pygame.draw.circle(screen, COLOR_RAW_RED, (side_x + 26, c3_y + 44), 5)
            screen.blit(body_font.render("Red Marker   = Raw coordinate (instant camera / mouse input)", True, COLOR_TEXT_PRIMARY), (side_x + 40, c3_y + 36))

            pygame.draw.circle(screen, (255, 255, 255), (side_x + 26, c3_y + 72), 5)
            screen.blit(body_font.render("White Marker = Filtered coordinate (smooth sweeps without clicks)", True, COLOR_TEXT_PRIMARY), (side_x + 40, c3_y + 64))

            screen.blit(small_font.render("Normalized [0.0 - 1.0] contract ready for MediaPipe hand tracking.", True, COLOR_TEXT_MUTED), (side_x + 18, c3_y + 100))

            pygame.display.flip()
            clock.tick(60)

    finally:
        engine.stop()
        pygame.quit()
        print("[Demo Studio v02] Exited cleanly.")


# ==============================================================================
# ENTRY POINT
# ==============================================================================

def main():
    parser = argparse.ArgumentParser(description="2D Matrix: Technical Audio Demonstration (v02)")
    parser.add_argument("--test", action="store_true", help="Run automated test without launching UI")
    parser.add_argument("--mode", type=int, default=1, choices=[1, 2], help="Initial mode (1 or 2)")
    parser.add_argument("--audio", type=str, default=None, help="Path to audio file (.wav or .flac)")
    args = parser.parse_args()

    if args.test:
        print("[Running Technical Verification Test: Dual-Mode Audio Engine]")
        engine = LowPassAudioEngine(audio_path=args.audio)
        engine.start()

        # Test Mode 1
        print("Testing Mode 1 (Original Low-Pass + Depth-Modulated Flutter)...")
        engine.set_mode(LowPassAudioEngine.MODE_AMBIENT_FLUTTER)
        for step in range(50):
            norm_y = 0.5 + 0.4 * math.sin(step / 10.0)
            norm_x = 0.5 + 0.4 * math.cos(step / 10.0)
            engine.update_filter(norm_y, norm_x)
            vis = engine.get_visual_data()
            assert vis["active_mode"] == LowPassAudioEngine.MODE_AMBIENT_FLUTTER
            assert engine.MIN_LP_FREQ <= vis["cutoff_hz"] <= engine.MAX_LP_FREQ
            time.sleep(0.005)

        # Test Mode 2 (Sample & Hold)
        print("Testing Mode 2 (Sample & Hold Computer Beeps)...")
        engine.set_mode(LowPassAudioEngine.MODE_SAMPLE_AND_HOLD)
        for step in range(50):
            norm_y = 0.5 + 0.4 * math.sin(step / 10.0)
            norm_x = 0.5 + 0.4 * math.cos(step / 10.0)
            engine.update_filter(norm_y, norm_x)
            vis = engine.get_visual_data()
            assert vis["active_mode"] == LowPassAudioEngine.MODE_SAMPLE_AND_HOLD
            assert engine.M2_MIN_LP_FREQ <= vis["cutoff_hz"] <= engine.M2_MAX_LP_FREQ
            assert engine.M2_MIN_BEEP_RATE <= vis["beep_rate_hz"] <= engine.M2_MAX_BEEP_RATE
            time.sleep(0.005)

        engine.stop()
        print("[Verification PASSED] Dual-mode audio engine verified.")
        return

    try:
        run_mouse_simulator(audio_path=args.audio)
    except Exception as e:
        print(f"Interactive window could not be opened: {e}", file=sys.stderr)
        print("Running console fallback test...", file=sys.stderr)
        engine = LowPassAudioEngine(audio_path=args.audio)
        engine.start()
        for mode in [1, 2]:
            engine.set_mode(mode)
            print(f"\n--- Testing Mode {mode} ---")
            for i in range(6):
                norm_y = i / 6.0
                norm_x = i / 6.0
                engine.update_filter(norm_y, norm_x)
                vis = engine.get_visual_data()
                print(f"Mode {mode} Step {i}: Y={norm_y:.2f} (Cutoff={vis['cutoff_hz']:5.0f}Hz) | X={norm_x:.2f} (Speed={vis['beep_rate_hz' if mode == 2 else 'flutter_rate_hz']:4.1f}Hz, Peak={vis['peak_l']:.3f})")
                time.sleep(0.05)
        engine.stop()
        print("[Fallback Test Complete] Engine verified.")

if __name__ == "__main__":
    main()
