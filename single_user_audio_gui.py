"""
Audiovisual Dance Experience — Demo Soundscape Controller (v03)

Two Top-Level Demo Modes:
  1. SINGLE PERSON (3 Curated Audio Scenes, 4 Simultaneous Parameters each):
       * Scene 1 — DreamyDrone.wav:
           1. Low-Pass Cutoff   (80 Hz – 8000 Hz)
           2. Flutter Pulse     (Smooth -> 15 Hz)
           3. Stereo Pan        (100% L <-> Center <-> 100% R)
           4. S&H Beeps         (OFF -> 22 Hz random sine pings, speed only)
       * Scene 2 — DarkCinematic.wav:
           1. Low-Pass Cutoff   (80 Hz – 8000 Hz)
           2. Flutter Pulse     (Smooth -> 15 Hz)
           3. Stereo Pan        (100% L <-> Center <-> 100% R)
           4. Pitch & Speed     (Linked varispeed: -12 st / 0.5x <-> +12 st / 2.0x)
       * Scene 3 — Techno.wav:
           1. Low-Pass Cutoff   (80 Hz – 8000 Hz)
           2. Stereo Reverb     (Dry 0% -> Hall -> Cathedral 100%)
           3. Pitch Only        (-12 st <-> 0 st <-> +12 st, decoupled)
           4. Speed Only        (0.5x <-> 1.0x <-> 2.0x, decoupled)

  2. MULTIPLE PEOPLE (Synchronized Multi-Stem Mixer):
       * Loads audio/Stems_WaterSigns/ (3 synced stems on one shared playhead)
       * 3 independent vertical stem faders (Person 1, Person 2, Person 3)

MediaPipe-Ready Decoupled Interface:
  - set_top_mode("single" | "multiple")
  - set_scene(1 | 2 | 3)
  - set_params({...})   # normalized [0.0 - 1.0] float dictionary
"""

import os
import sys
import math
import time
import random
import threading
import argparse
from typing import Dict, List, Optional, Tuple, Any

import numpy as np
import soundfile as sf
import sounddevice as sd
from scipy import signal


# ==============================================================================
# SCENE DEFINITIONS (Single Person Mode)
# ==============================================================================

SCENES = [
    {
        "id": 1,
        "name": "DreamyDrone",
        "file": "DreamyDrone.wav",
        "subtitle": "Ambient drone + pulse + spatial pan + S&H pings",
        "params": [
            {"key": "lowpass",  "label": "Low-Pass Cutoff", "default": 1.0, "color": (255, 195, 0)},
            {"key": "flutter",  "label": "Flutter Pulse",   "default": 0.0, "color": (175, 110, 255)},
            {"key": "pan",      "label": "Stereo Pan",      "default": 0.5, "color": (0, 230, 118)},
            {"key": "sh_speed", "label": "S&H Beeps",       "default": 0.0, "color": (0, 229, 255)},
        ],
    },
    {
        "id": 2,
        "name": "DarkCinematic",
        "file": "DarkCinematic.wav",
        "subtitle": "Cinematic tension + linked pitch & speed",
        "params": [
            {"key": "lowpass",   "label": "Low-Pass Cutoff", "default": 1.0, "color": (255, 195, 0)},
            {"key": "flutter",   "label": "Flutter Pulse",   "default": 0.0, "color": (175, 110, 255)},
            {"key": "pan",       "label": "Stereo Pan",      "default": 0.5, "color": (0, 230, 118)},
            {"key": "varispeed", "label": "Pitch & Speed",   "default": 0.5, "color": (255, 105, 180)},
        ],
    },
    {
        "id": 3,
        "name": "Techno",
        "file": "Techno.wav",
        "subtitle": "Rhythmic beat + reverb + decoupled pitch & speed",
        "params": [
            {"key": "lowpass", "label": "Low-Pass Cutoff", "default": 1.0, "color": (255, 195, 0)},
            {"key": "reverb",  "label": "Stereo Reverb",   "default": 0.0, "color": (95, 165, 255)},
            {"key": "pitch",   "label": "Pitch Only",      "default": 0.5, "color": (255, 105, 180)},
            {"key": "speed",   "label": "Speed Only",      "default": 0.5, "color": (255, 145, 55)},
        ],
    },
]


# ==============================================================================
# UNIFIED DEMO AUDIO ENGINE (Single Person Scenes + Multiple People Stems)
# ==============================================================================

class DemoSoundEngine:
    """
    Thread-safe real-time audio engine supporting:
      - top_mode == "single":   3 curated audio scenes, each with 4 simultaneous effects
      - top_mode == "multiple": 3 synchronized stems (Stems_WaterSigns) on one shared playhead
    """

    MIN_LP_FREQ = 80.0
    MAX_LP_FREQ = 8000.0
    FILTER_ORDER = 4
    GAIN_BOOST_MAX = 2.6

    MIN_FLUTTER_RATE = 1.5
    MAX_FLUTTER_RATE = 15.0

    M2_MIN_BEEP_RATE = 2.0
    M2_MAX_BEEP_RATE = 22.0
    S_AND_H_PITCHES = (
        220.00, 261.63, 293.66, 329.63, 392.00, 440.00,
        523.25, 587.33, 659.25, 783.99, 880.00, 1046.50,
        1174.66, 1318.51, 1567.98, 1760.00,
    )

    PV_FFT_SIZE = 2048
    PV_HOP_SYNTH = 512

    REVERB_DELAYS_L = (1117, 1361, 1559, 1783, 2027, 2293)
    REVERB_DELAYS_R = (1153, 1399, 1597, 1823, 2069, 2339)

    NUM_BANDS = 36
    BAND_MIN_FREQ = 40.0
    BAND_MAX_FREQ = 12000.0

    def __init__(self, block_size: int = 512):
        self.block_size = block_size
        self._lock = threading.Lock()
        self.is_running = False
        self.stream: Optional[sd.OutputStream] = None

        # Top-level mode: "single" or "multiple"
        self.top_mode: str = "single"
        self.scene_id: int = 1  # 1=DreamyDrone, 2=DarkCinematic, 3=Techno

        # Preload all 3 Single-Person audio files into RAM for instant zero-lag scene switching
        self._scene_audio: Dict[int, Tuple[np.ndarray, int]] = {}
        for sc_cfg in SCENES:
            path = self._resolve_audio_file(sc_cfg["file"])
            data, sr = sf.read(path, dtype="float32")
            data = self._ensure_stereo(data)
            self._scene_audio[sc_cfg["id"]] = (data, sr)

        # Preload Multiple-People synchronized stems (Stems_WaterSigns)
        self.stems_folder = self._resolve_stems_folder("Stems_WaterSigns")
        self.stem_names: List[str] = []
        self.stems_data: List[np.ndarray] = []
        self.stems_sr: int = 44100
        self._load_stems_folder(self.stems_folder)

        # Active audio buffer state (start on Single -> Scene 1)
        self.audio_data, self.sample_rate = self._scene_audio[self.scene_id]
        self.channels = 2
        self.total_frames = len(self.audio_data)
        self._playhead = 0
        self._float_playhead = 0.0
        self._stems_playhead = 0

        # Parameter targets (normalized 0.0 - 1.0)
        self.params: Dict[str, float] = {
            "lowpass":   1.0,
            "flutter":   0.0,
            "pan":       0.5,
            "sh_speed":  0.0,
            "varispeed": 0.5,
            "reverb":    0.0,
            "pitch":     0.5,
            "speed":     0.5,
        }
        self.stem_levels: List[float] = [1.0] * len(self.stems_data)
        self._stem_gains: List[float] = [1.0] * len(self.stems_data)
        self._stem_peaks: List[float] = [0.0] * len(self.stems_data)

        # Smoothed DSP state
        self._sm_lowpass = 1.0
        self._sm_flutter = 0.0
        self._sm_pan = 0.5
        self._sm_sh_speed = 0.0
        self._sm_varispeed_st = 0.0
        self._sm_reverb = 0.0
        self._sm_pitch_st = 0.0
        self._sm_speed_ratio = 1.0
        self.cutoff_hz = self._calc_cutoff(self._sm_lowpass)

        # Flutter LFO
        self._flutter_phase = 0.0

        # S&H pure sine beep synth state (Scene 1)
        self._sh_clock_phase = 0.0
        self._beep_osc_phase = 0.0
        self._beep_env = 0.0
        self._beep_att = 0
        self._current_beep_pitch = 440.0
        self._beep_flash = 0.0

        # DSP Filters, Phase Vocoder, Reverb & Visual buffers
        self._init_dsp_for_sr(self.sample_rate)

    @staticmethod
    def _ensure_stereo(data: np.ndarray) -> np.ndarray:
        if data.ndim == 1:
            return np.stack([data, data], axis=1)
        if data.shape[1] > 2:
            return data[:, :2]
        return data

    @staticmethod
    def _resolve_audio_file(filename: str) -> str:
        base_dir = os.path.dirname(os.path.abspath(__file__))
        candidates = [
            os.path.join(base_dir, "audio", filename),
            os.path.join("audio", filename),
            os.path.join(base_dir, filename),
            filename,
        ]
        for p in candidates:
            if os.path.isfile(p):
                return os.path.abspath(p)
        raise FileNotFoundError(f"Could not find audio file '{filename}' in audio/ folder.")

    @staticmethod
    def _resolve_stems_folder(folder_name: str) -> str:
        base_dir = os.path.dirname(os.path.abspath(__file__))
        candidates = [
            os.path.join(base_dir, "audio", folder_name),
            os.path.join("audio", folder_name),
            os.path.join(base_dir, folder_name),
            folder_name,
        ]
        for p in candidates:
            if os.path.isdir(p):
                return os.path.abspath(p)
        raise FileNotFoundError(f"Could not find stems folder '{folder_name}'.")

    def _load_stems_folder(self, folder: str):
        valid_exts = (".wav", ".flac", ".ogg", ".mp3", ".aiff")
        files = [os.path.join(folder, f) for f in sorted(os.listdir(folder)) if f.lower().endswith(valid_exts)]
        if not files:
            raise FileNotFoundError(f"No audio stems found in '{folder}'.")
        arrays = []
        sr_ref = None
        self.stem_names = []
        for path in files:
            data, sr = sf.read(path, dtype="float32")
            if sr_ref is None:
                sr_ref = sr
            arrays.append(self._ensure_stereo(data))
            self.stem_names.append(os.path.splitext(os.path.basename(path))[0])
        common_len = min(len(a) for a in arrays)
        self.stems_data = [a[:common_len] for a in arrays]
        self.stems_total_frames = common_len
        self.stems_sr = sr_ref or 44100

    def _init_dsp_for_sr(self, sr: int):
        """Initialize filters, Phase Vocoder, Reverb, and FFT bands for sample rate `sr`."""
        self.sample_rate = sr
        self.cutoff_hz = self._calc_cutoff(self._sm_lowpass)
        self._lp_sos = signal.butter(self.FILTER_ORDER, self.cutoff_hz, btype="low", fs=sr, output="sos")
        self._lp_zi = np.zeros((self._lp_sos.shape[0], 2, 2), dtype=np.float32)

        # Phase Vocoder state (Scene 3: Techno decoupled pitch + speed)
        self._pv_win = signal.windows.hann(self.PV_FFT_SIZE, sym=False).astype(np.float32)
        self._pv_omega = 2.0 * np.pi * np.arange(self.PV_FFT_SIZE // 2 + 1, dtype=np.float64) / float(self.PV_FFT_SIZE)
        self._pv_prev_phase = np.zeros((self.PV_FFT_SIZE // 2 + 1, 2), dtype=np.float64)
        self._pv_prev_mag = np.zeros((self.PV_FFT_SIZE // 2 + 1, 2), dtype=np.float64)
        self._pv_sum_phase = np.zeros((self.PV_FFT_SIZE // 2 + 1, 2), dtype=np.float64)
        self._pv_avg_flux = 0.0
        self._pv_ola = np.zeros((self.PV_FFT_SIZE, 2), dtype=np.float32)
        self._pv_ready = np.zeros((0, 2), dtype=np.float32)
        self._pv_read_pos = 0.0
        self._pv_frac_accum = 0.0
        self._pv_last_ha = self.PV_HOP_SYNTH
        self._pv_initialized = False

        # Reverb comb buffers (Scene 3: Techno)
        self._rev_bufs_l = [np.zeros(d, dtype=np.float32) for d in self.REVERB_DELAYS_L]
        self._rev_bufs_r = [np.zeros(d, dtype=np.float32) for d in self.REVERB_DELAYS_R]
        self._rev_idx_l = [0] * len(self.REVERB_DELAYS_L)
        self._rev_idx_r = [0] * len(self.REVERB_DELAYS_R)
        self._rev_damp_sos = signal.butter(1, 4200.0, btype="low", fs=sr, output="sos")
        self._rev_damp_zi = np.zeros((self._rev_damp_sos.shape[0], 2, 2), dtype=np.float32)

        # Spectrum analysis buffers
        self._latest_chunk = np.zeros((self.block_size, 2), dtype=np.float32)
        self._window = np.hanning(self.block_size)
        self.band_edges = np.geomspace(self.BAND_MIN_FREQ, self.BAND_MAX_FREQ, self.NUM_BANDS + 1)
        fft_freqs = np.fft.rfftfreq(self.block_size, 1.0 / sr)
        self._band_indices = [
            np.where((fft_freqs >= self.band_edges[i]) & (fft_freqs < self.band_edges[i + 1]))[0]
            for i in range(self.NUM_BANDS)
        ]

    def _calc_cutoff(self, norm_val: float) -> float:
        c = max(0.0, min(1.0, float(norm_val)))
        return float(self.MIN_LP_FREQ * ((self.MAX_LP_FREQ / self.MIN_LP_FREQ) ** c))

    def _calc_gain(self, norm_val: float) -> float:
        c = max(0.0, min(1.0, float(norm_val)))
        return float(1.0 + self.GAIN_BOOST_MAX * ((1.0 - c) ** 1.6))

    def _reset_scene_defaults(self, scene_id: int):
        cfg = next(s for s in SCENES if s["id"] == scene_id)
        for p in cfg["params"]:
            self.params[p["key"]] = p["default"]
        self._sm_lowpass = self.params["lowpass"]
        self._sm_flutter = self.params["flutter"]
        self._sm_pan = self.params["pan"]
        self._sm_sh_speed = self.params["sh_speed"]
        self._sm_varispeed_st = (self.params["varispeed"] - 0.5) * 24.0
        self._sm_reverb = self.params["reverb"]
        self._sm_pitch_st = (self.params["pitch"] - 0.5) * 24.0
        self._sm_speed_ratio = 2.0 ** ((self.params["speed"] - 0.5) * 2.0)

    def _switch_sample_rate_if_needed(self, target_sr: int, apply_fn):
        need_restart = self.is_running and (target_sr != self.sample_rate)
        if need_restart:
            self.stop()
            with self._lock:
                apply_fn()
                self._init_dsp_for_sr(target_sr)
            self.start()
        else:
            with self._lock:
                apply_fn()
                self._init_dsp_for_sr(target_sr)

    def set_top_mode(self, mode: str):
        """Switch between 'single' (3 scenes) and 'multiple' (3 synced stems)."""
        if mode not in ("single", "multiple"):
            return
        if mode == self.top_mode:
            return
        if mode == "single":
            data, sr = self._scene_audio[self.scene_id]
            def _apply():
                self.top_mode = "single"
                self.audio_data = data
                self.total_frames = len(data)
                self._playhead = 0
                self._float_playhead = 0.0
                self._reset_scene_defaults(self.scene_id)
            self._switch_sample_rate_if_needed(sr, _apply)
        else:
            def _apply():
                self.top_mode = "multiple"
                self._stems_playhead = 0
            self._switch_sample_rate_if_needed(self.stems_sr, _apply)

    def set_scene(self, scene_id: int):
        """Select Single-Person scene (1=DreamyDrone, 2=DarkCinematic, 3=Techno)."""
        if scene_id not in self._scene_audio:
            return
        data, sr = self._scene_audio[scene_id]
        def _apply():
            self.top_mode = "single"
            self.scene_id = scene_id
            self.audio_data = data
            self.total_frames = len(data)
            self._playhead = 0
            self._float_playhead = 0.0
            self._reset_scene_defaults(scene_id)
        self._switch_sample_rate_if_needed(sr, _apply)

    def reset_current_params(self, level: Optional[float] = None):
        """Reset all active faders to their default neutral values (or a given level in multiple mode)."""
        with self._lock:
            if self.top_mode == "single":
                self._reset_scene_defaults(self.scene_id)
                self.cutoff_hz = self._calc_cutoff(self._sm_lowpass)
                self._lp_sos = signal.butter(self.FILTER_ORDER, self.cutoff_hz, btype="low", fs=self.sample_rate, output="sos")
            else:
                val = 1.0 if level is None else max(0.0, min(1.0, float(level)))
                for i in range(len(self.stem_levels)):
                    self.stem_levels[i] = val

    def set_params(self, updates: Dict[str, float]) -> Dict[str, float]:
        """
        Thread-safe MediaPipe-ready parameter setter taking normalized [0.0 - 1.0] floats.
        Supports:
          Single mode keys:   lowpass, flutter, pan, sh_speed, varispeed, reverb, pitch, speed
          Multiple mode keys: stem_1, stem_2, stem_3
        """
        with self._lock:
            for k, v in updates.items():
                clamped = max(0.0, min(1.0, float(v)))
                if k in self.params:
                    self.params[k] = clamped
                elif k.startswith("stem_"):
                    try:
                        idx = int(k.split("_")[1]) - 1
                        if 0 <= idx < len(self.stem_levels):
                            self.stem_levels[idx] = clamped
                    except ValueError:
                        pass
            return dict(self.params)

    def update_filter(self, norm_y: float, norm_x: float = 0.0):
        """Backward-compatible helper mapping (norm_y, norm_x) to the active scene's first 2 parameters."""
        cfg = next(s for s in SCENES if s["id"] == self.scene_id)
        k1 = cfg["params"][0]["key"]
        k2 = cfg["params"][1]["key"]
        self.set_params({k1: norm_y, k2: norm_x})
        return norm_y, norm_y, norm_x, norm_x

    def get_visual_data(self) -> Dict[str, Any]:
        with self._lock:
            chunk = self._latest_chunk.copy()
            top_mode = self.top_mode
            scene_id = self.scene_id
            params = dict(self.params)
            cutoff = self.cutoff_hz
            sm_fl = self._sm_flutter
            sm_pan = self._sm_pan
            sm_sh = self._sm_sh_speed
            sm_vs_st = self._sm_varispeed_st
            sm_rev = self._sm_reverb
            sm_p_st = self._sm_pitch_st
            sm_sp = self._sm_speed_ratio
            stem_lvls = list(self.stem_levels)
            stem_peaks = list(self._stem_peaks)
            sr = self.sample_rate

        if len(chunk) > 0:
            mono = np.mean(chunk, axis=1)
            fft_mags = np.abs(np.fft.rfft(mono * self._window)) * (2.0 / self.block_size)
            bands = np.array([
                float(np.mean(fft_mags[idx])) if len(idx) > 0 else 0.0
                for idx in self._band_indices
            ], dtype=np.float32)
        else:
            bands = np.zeros(self.NUM_BANDS, dtype=np.float32)

        return {
            "top_mode": top_mode,
            "scene_id": scene_id,
            "params": params,
            "cutoff_hz": cutoff,
            "flutter_hz": 0.0 if sm_fl < 0.04 else (self.MIN_FLUTTER_RATE + (sm_fl ** 1.8) * (self.MAX_FLUTTER_RATE - self.MIN_FLUTTER_RATE)),
            "pan": sm_pan,
            "sh_hz": 0.0 if sm_sh < 0.04 else (self.M2_MIN_BEEP_RATE + (sm_sh ** 1.2) * (self.M2_MAX_BEEP_RATE - self.M2_MIN_BEEP_RATE)),
            "varispeed_st": sm_vs_st,
            "reverb": sm_rev,
            "pitch_st": sm_p_st,
            "speed_ratio": sm_sp,
            "stem_levels": stem_lvls,
            "stem_peaks": stem_peaks,
            "bands": bands,
            "sample_rate": sr,
        }

    # --- Reusable DSP Helpers (called inside _audio_callback under self._lock) ---

    def _read_loop_chunk(self, frames: int) -> np.ndarray:
        pos = self._playhead
        tot = self.total_frames
        end_pos = pos + frames
        if end_pos <= tot:
            self._playhead = end_pos % tot
            return self.audio_data[pos:end_pos]
        part1 = self.audio_data[pos:]
        rem = frames - len(part1)
        part2 = self.audio_data[:rem]
        self._playhead = rem
        return np.concatenate((part1, part2), axis=0)

    def _apply_lowpass(self, chunk: np.ndarray, frames: int) -> np.ndarray:
        alpha = 1.0 - math.exp(-frames / (float(self.sample_rate) * 0.035))
        target = self.params["lowpass"]
        self._sm_lowpass += (target - self._sm_lowpass) * alpha
        if abs(target - self._sm_lowpass) < 1e-4:
            self._sm_lowpass = target
        self.cutoff_hz = self._calc_cutoff(self._sm_lowpass)
        if self._sm_lowpass > 0.995:
            return chunk
        self._lp_sos = signal.butter(self.FILTER_ORDER, self.cutoff_hz, btype="low", fs=self.sample_rate, output="sos")
        filtered, self._lp_zi = signal.sosfilt(self._lp_sos, chunk, axis=0, zi=self._lp_zi)
        return filtered * self._calc_gain(self._sm_lowpass)

    def _apply_flutter(self, chunk: np.ndarray, frames: int) -> np.ndarray:
        alpha = 1.0 - math.exp(-frames / (float(self.sample_rate) * 0.035))
        self._sm_flutter += (self.params["flutter"] - self._sm_flutter) * alpha
        sm_x = self._sm_flutter
        if sm_x < 0.04:
            self._flutter_phase = 0.0
            return chunk
        rate_hz = self.MIN_FLUTTER_RATE + (sm_x ** 1.8) * (self.MAX_FLUTTER_RATE - self.MIN_FLUTTER_RATE)
        t = np.arange(frames, dtype=np.float32) / float(self.sample_rate)
        lfo = 0.5 + 0.5 * np.cos(2.0 * np.pi * rate_hz * t + self._flutter_phase)
        gate = np.clip((lfo - 0.35) * 5.0, 0.0, 1.0)
        depth = min(1.0, sm_x * 1.35)
        mod = (1.0 - depth) + depth * gate
        self._flutter_phase = float((self._flutter_phase + 2.0 * np.pi * rate_hz * frames / float(self.sample_rate)) % (2.0 * np.pi))
        return chunk * mod[:, np.newaxis]

    def _apply_pan(self, chunk: np.ndarray, frames: int) -> np.ndarray:
        target = self.params["pan"]
        start_p = self._sm_pan
        if start_p == target and abs(start_p - 0.5) < 1e-4:
            return chunk
        alpha = 1.0 - math.exp(-frames / (float(self.sample_rate) * 0.035))
        end_p = start_p + (target - start_p) * alpha
        if abs(target - end_p) < 1e-4:
            end_p = target
        self._sm_pan = end_p
        pan_ramp = np.linspace(start_p, end_p, frames, dtype=np.float32)
        gain_l = np.sqrt(np.clip(2.0 * (1.0 - pan_ramp), 0.0, 1.0))
        gain_r = np.sqrt(np.clip(2.0 * pan_ramp, 0.0, 1.0))
        out = chunk.copy()
        out[:, 0] *= gain_l
        out[:, 1] *= gain_r
        return out

    def _synth_sh_beeps(self, frames: int) -> np.ndarray:
        """Pure clean sine S&H computer beeps (speed only, no tone-quality axis)."""
        alpha = 1.0 - math.exp(-frames / (float(self.sample_rate) * 0.035))
        self._sm_sh_speed += (self.params["sh_speed"] - self._sm_sh_speed) * alpha
        if self._sm_sh_speed < 0.04 and self._beep_env < 1e-4:
            return np.zeros((frames, 2), dtype=np.float32)

        active = self._sm_sh_speed >= 0.04
        rate_hz = self.M2_MIN_BEEP_RATE + (self._sm_sh_speed ** 1.2) * (self.M2_MAX_BEEP_RATE - self.M2_MIN_BEEP_RATE) if active else 0.0
        clock_step = rate_hz / float(self.sample_rate)
        env_decay = math.exp(-1.0 / (float(self.sample_rate) * 0.045))
        att_frames = max(1, int(self.sample_rate * 0.003))

        buf = np.zeros((frames, 1), dtype=np.float32)
        cp = self._sh_clock_phase
        op = self._beep_osc_phase
        ev = self._beep_env
        ea = self._beep_att
        pv = self._current_beep_pitch
        mix_lvl = min(1.0, self._sm_sh_speed * 4.0) * 0.35

        for i in range(frames):
            if active:
                cp += clock_step
                if cp >= 1.0:
                    cp -= 1.0
                    pv = float(random.choice(self.S_AND_H_PITCHES))
                    op = 0.0
                    ev = 1.0
                    ea = 0
            att_g = (ea / float(att_frames)) if ea < att_frames else 1.0
            if ea < att_frames:
                ea += 1
            op += 2.0 * np.pi * pv / float(self.sample_rate)
            if op > 2.0 * np.pi:
                op -= 2.0 * np.pi
            buf[i, 0] = math.sin(op) * ev * att_g * mix_lvl
            ev *= env_decay

        self._sh_clock_phase = cp
        self._beep_osc_phase = op
        self._beep_env = ev
        self._beep_att = ea
        self._current_beep_pitch = pv
        return np.repeat(buf, 2, axis=1)

    def _read_varispeed_chunk(self, frames: int) -> np.ndarray:
        """Scene 2: Linked Pitch & Speed varispeed linear interpolation."""
        target_st = (self.params["varispeed"] - 0.5) * 24.0
        start_st = self._sm_varispeed_st
        alpha = 1.0 - math.exp(-frames / (float(self.sample_rate) * 0.04))
        end_st = start_st + (target_st - start_st) * alpha
        if abs(target_st - end_st) < 1e-3:
            end_st = target_st
        self._sm_varispeed_st = end_st

        st_ramp = np.linspace(start_st, end_st, frames, dtype=np.float64)
        ratios = np.power(2.0, st_ramp / 12.0)
        offsets = np.cumsum(ratios) - ratios[0]
        tot = self.total_frames
        positions = (self._float_playhead + offsets) % float(tot)
        self._float_playhead = float((self._float_playhead + np.sum(ratios)) % float(tot))
        self._playhead = int(self._float_playhead) % tot

        i0 = np.floor(positions).astype(np.int64) % tot
        i1 = (i0 + 1) % tot
        fr = (positions - np.floor(positions)).astype(np.float32)[:, np.newaxis]
        return self.audio_data[i0] * (1.0 - fr) + self.audio_data[i1] * fr

    def _read_phase_vocoder_chunk(self, frames: int) -> np.ndarray:
        """Scene 3: Decoupled Pitch Only + Speed Only (Phase-Locked Phase Vocoder + Resampler)."""
        target_st = (self.params["pitch"] - 0.5) * 24.0
        target_speed = 2.0 ** ((self.params["speed"] - 0.5) * 2.0)  # 0.5x .. 2.0x
        alpha = 1.0 - math.exp(-frames / (float(self.sample_rate) * 0.045))

        end_st = self._sm_pitch_st + (target_st - self._sm_pitch_st) * alpha
        if abs(target_st - end_st) < 1e-3:
            end_st = target_st
        self._sm_pitch_st = end_st

        end_speed = self._sm_speed_ratio + (target_speed - self._sm_speed_ratio) * alpha
        if abs(target_speed - end_speed) < 1e-3:
            end_speed = target_speed
        self._sm_speed_ratio = end_speed

        # Fast-path bypass when both pitch and speed are neutral (0 st, 1.0x)
        if abs(end_st) < 0.05 and abs(end_speed - 1.0) < 0.005 and len(self._pv_ready) == 0:
            self._pv_initialized = False
            chunk = self._read_loop_chunk(frames)
            self._float_playhead = float(self._playhead)
            return chunk

        pitch_ratio = 2.0 ** (end_st / 12.0)
        N = self.PV_FFT_SIZE
        Hs = self.PV_HOP_SYNTH
        Ha = Hs * (end_speed / pitch_ratio)
        tot = self.total_frames

        needed = int(math.ceil(self._pv_read_pos + frames * pitch_ratio)) + 2
        produced = []
        have = len(self._pv_ready)
        cur_idx = int(self._float_playhead) % tot
        nyq_bin = int((N // 2) / pitch_ratio * 0.90) if pitch_ratio > 1.0 else (N // 2 + 1)

        while have < needed:
            idx = (cur_idx + np.arange(N)) % tot
            frame = self.audio_data[idx] * self._pv_win[:, np.newaxis]
            spec = np.fft.rfft(frame, axis=0)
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
                flux = float(np.sum(np.maximum(0.0, mag - self._pv_prev_mag)))
                self._pv_avg_flux = 0.90 * self._pv_avg_flux + 0.10 * flux
                if self._pv_avg_flux > 1e-6 and flux > 2.2 * self._pv_avg_flux:
                    self._pv_sum_phase = phase.copy()
                else:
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
                        nearest = np.where(np.abs(bins - peak_idx[prev_p]) < np.abs(bins - peak_idx[pos_p]), prev_p, pos_p)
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

            step_f = Ha + self._pv_frac_accum
            ha_int = max(1, int(round(step_f)))
            self._pv_frac_accum = step_f - ha_int
            self._pv_last_ha = ha_int
            cur_idx = (cur_idx + ha_int) % tot

        self._float_playhead = float(cur_idx)
        self._playhead = cur_idx
        if produced:
            self._pv_ready = np.vstack([self._pv_ready] + produced) if len(self._pv_ready) > 0 else np.vstack(produced)

        pos = self._pv_read_pos + np.arange(frames, dtype=np.float64) * pitch_ratio
        i0 = np.floor(pos).astype(np.int64)
        i1 = i0 + 1
        fr = (pos - i0).astype(np.float32)[:, np.newaxis]
        out = self._pv_ready[i0] * (1.0 - fr) + self._pv_ready[i1] * fr

        self._pv_read_pos += frames * pitch_ratio
        drop = int(self._pv_read_pos)
        if drop > 0:
            self._pv_ready = self._pv_ready[drop:]
            self._pv_read_pos -= drop
        return out

    def _apply_reverb(self, chunk: np.ndarray, frames: int) -> np.ndarray:
        """Scene 3: 6-comb stereo damped reverb (100% vectorized)."""
        target = self.params["reverb"]
        start_r = self._sm_reverb
        alpha = 1.0 - math.exp(-frames / (float(self.sample_rate) * 0.05))
        end_r = start_r + (target - start_r) * alpha
        if abs(target - end_r) < 1e-4:
            end_r = target
        self._sm_reverb = end_r
        if start_r < 1e-4 and end_r < 1e-4:
            return chunk

        fb = 0.38 + (end_r ** 0.75) * 0.48
        in_l, in_r = chunk[:, 0], chunk[:, 1]
        wet_l = np.zeros(frames, dtype=np.float32)
        wet_r = np.zeros(frames, dtype=np.float32)

        for ci in range(len(self._rev_bufs_l)):
            bl, dl, pl = self._rev_bufs_l[ci], len(self._rev_bufs_l[ci]), self._rev_idx_l[ci]
            if pl + frames <= dl:
                ocl = bl[pl:pl + frames].copy()
                bl[pl:pl + frames] = in_l + ocl * fb
            else:
                n1 = dl - pl
                ocl = np.concatenate((bl[pl:], bl[:frames - n1]))
                nv = in_l + ocl * fb
                bl[pl:], bl[:frames - n1] = nv[:n1], nv[n1:]
            self._rev_idx_l[ci] = (pl + frames) % dl
            wet_l += ocl

            br, dr, pr = self._rev_bufs_r[ci], len(self._rev_bufs_r[ci]), self._rev_idx_r[ci]
            if pr + frames <= dr:
                ocr = br[pr:pr + frames].copy()
                br[pr:pr + frames] = in_r + ocr * fb
            else:
                n1 = dr - pr
                ocr = np.concatenate((br[pr:], br[:frames - n1]))
                nv = in_r + ocr * fb
                br[pr:], br[:frames - n1] = nv[:n1], nv[n1:]
            self._rev_idx_r[ci] = (pr + frames) % dr
            wet_r += ocr

        scale = 1.0 / 3.8
        wet_st = np.stack([(0.82 * wet_l + 0.18 * wet_r) * scale, (0.82 * wet_r + 0.18 * wet_l) * scale], axis=1)
        wet_d, self._rev_damp_zi = signal.sosfilt(self._rev_damp_sos, wet_st, axis=0, zi=self._rev_damp_zi)

        wet_ramp = np.linspace(start_r, end_r, frames, dtype=np.float32)[:, np.newaxis] * 0.78
        dry_ramp = 1.0 - (wet_ramp * 0.55)
        return chunk * dry_ramp + wet_d * wet_ramp

    def _audio_callback(self, outdata: np.ndarray, frames: int, time_info, status):
        if status and status.output_underflow:
            pass

        with self._lock:
            if self.top_mode == "single":
                if self.scene_id == 1:
                    # Scene 1 (DreamyDrone): Low-Pass + Flutter + Pan + S&H Beeps (speed only)
                    chunk = self._read_loop_chunk(frames)
                    stage = self._apply_lowpass(chunk, frames)
                    stage = self._apply_flutter(stage, frames)
                    stage = self._apply_pan(stage, frames)
                    stage = stage + self._synth_sh_beeps(frames)
                elif self.scene_id == 2:
                    # Scene 2 (DarkCinematic): Varispeed (Pitch+Speed Linked) + Low-Pass + Flutter + Pan
                    chunk = self._read_varispeed_chunk(frames)
                    stage = self._apply_lowpass(chunk, frames)
                    stage = self._apply_flutter(stage, frames)
                    stage = self._apply_pan(stage, frames)
                else:
                    # Scene 3 (Techno): Decoupled Pitch & Speed + Low-Pass + Reverb
                    chunk = self._read_phase_vocoder_chunk(frames)
                    stage = self._apply_lowpass(chunk, frames)
                    stage = self._apply_reverb(stage, frames)
                stage_out = np.clip(stage, -1.0, 1.0)
            else:
                # Multiple People: 3 synchronized stems from Stems_WaterSigns
                pos = self._stems_playhead
                tot = self.stems_total_frames
                end_pos = pos + frames
                wrap = end_pos > tot
                self._stems_playhead = (end_pos % tot) if not wrap else (frames - (tot - pos))

                fade_alpha = 1.0 - math.exp(-frames / (float(self.sample_rate) * 0.005))
                mix = np.zeros((frames, 2), dtype=np.float32)
                for i, stem_arr in enumerate(self.stems_data):
                    if not wrap:
                        ch = stem_arr[pos:end_pos]
                    else:
                        p1 = stem_arr[pos:]
                        ch = np.concatenate((p1, stem_arr[:frames - len(p1)]), axis=0)
                    target_g = self.stem_levels[i] ** 1.25
                    sg = self._stem_gains[i]
                    eg = sg + (target_g - sg) * fade_alpha
                    if abs(target_g - eg) < 1e-4:
                        eg = target_g
                    self._stem_gains[i] = eg
                    if sg > 0.0 or eg > 0.0:
                        ramp = np.linspace(sg, eg, frames, dtype=np.float32)[:, np.newaxis]
                        scaled = ch * ramp
                        mix += scaled
                        self._stem_peaks[i] = float(np.max(np.abs(scaled)))
                    else:
                        self._stem_peaks[i] = 0.0
                stage_out = np.clip(mix, -1.0, 1.0)

        outdata[:] = stage_out
        self._latest_chunk = stage_out

    def start(self):
        if self.is_running:
            return
        # Prefer low-latency Windows WASAPI output if available, otherwise fall back to OS default
        wasapi_dev = None
        try:
            for api in sd.query_hostapis():
                if "WASAPI" in api.get("name", "") and api.get("default_output_device", -1) >= 0:
                    wasapi_dev = api["default_output_device"]
                    break
        except Exception:
            wasapi_dev = None

        if wasapi_dev is not None:
            try:
                self.stream = sd.OutputStream(
                    device=wasapi_dev,
                    samplerate=self.sample_rate,
                    channels=self.channels,
                    blocksize=self.block_size,
                    latency="low",
                    extra_settings=sd.WasapiSettings(auto_convert=True),
                    callback=self._audio_callback,
                    dtype="float32",
                )
                self.stream.start()
                self.is_running = True
                return
            except Exception:
                self.stream = None

        self.stream = sd.OutputStream(
            samplerate=self.sample_rate,
            channels=self.channels,
            blocksize=self.block_size,
            latency="low",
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
# GLOBAL CONVENIENCE INTERFACE (MediaPipe Handover)
# ==============================================================================

_default_engine: Optional[DemoSoundEngine] = None
_engine_lock = threading.Lock()

def get_engine() -> DemoSoundEngine:
    global _default_engine
    with _engine_lock:
        if _default_engine is None:
            _default_engine = DemoSoundEngine()
        return _default_engine

def start_audio() -> DemoSoundEngine:
    eng = get_engine()
    eng.start()
    return eng

def stop_audio():
    global _default_engine
    with _engine_lock:
        if _default_engine is not None:
            _default_engine.stop()

def set_top_mode(mode: str):
    get_engine().set_top_mode(mode)

def set_scene(scene_id: int):
    get_engine().set_scene(scene_id)

def set_params(updates: Dict[str, float]) -> Dict[str, float]:
    return get_engine().set_params(updates)

def update_filter(norm_y: float, norm_x: float = 0.0):
    return get_engine().update_filter(norm_y, norm_x)


# ==============================================================================
# DEMO UI (Pygame): Single Person (3 Scenes x 4 Faders) + Multiple People (3 Stems)
# ==============================================================================

def _format_param_readout(key: str, vis: dict) -> str:
    if key == "lowpass":
        hz = vis["cutoff_hz"]
        return f"{hz:5.0f} Hz" if hz < 1000 else f"{hz / 1000.0:4.2f} kHz"
    if key == "flutter":
        hz = vis["flutter_hz"]
        return "Smooth" if hz < 0.1 else f"{hz:4.1f} Hz"
    if key == "pan":
        p = vis["pan"]
        if 0.46 <= p <= 0.54:
            return "CENTER"
        return f"{int(round((0.5 - p) * 200))}% L" if p < 0.5 else f"{int(round((p - 0.5) * 200))}% R"
    if key == "sh_speed":
        hz = vis["sh_hz"]
        return "OFF" if hz < 0.1 else f"{hz:4.1f} Hz"
    if key == "varispeed":
        st = vis["varispeed_st"]
        sign = "+" if st >= 0.05 else ""
        return f"{sign}{st:4.1f} st"
    if key == "reverb":
        rv = vis["reverb"]
        return "Dry" if rv < 0.05 else f"{int(round(rv * 100)):3d}%"
    if key == "pitch":
        st = vis["pitch_st"]
        sign = "+" if st >= 0.05 else ""
        return f"{sign}{st:4.1f} st"
    if key == "speed":
        return f"{vis['speed_ratio']:4.2f}x"
    return f"{int(round(vis['params'].get(key, 0.0) * 100))}%"


def run_demo_ui():
    import pygame

    engine = start_audio()

    pygame.init()
    pygame.font.init()

    width, height = 1140, 680
    screen = pygame.display.set_mode((width, height))
    pygame.display.set_caption("Sound of Gestures — Demo Controller (Single & Multiple People)")
    clock = pygame.time.Clock()

    # Fonts
    title_font = pygame.font.SysFont("Segoe UI, Arial, sans-serif", 18, bold=True)
    card_font = pygame.font.SysFont("Segoe UI, Arial, sans-serif", 15, bold=True)
    stat_font = pygame.font.SysFont("Consolas, Courier New, monospace", 16, bold=True)
    small_font = pygame.font.SysFont("Segoe UI, Arial, sans-serif", 12)
    mini_font = pygame.font.SysFont("Consolas, Courier New, monospace", 11)

    # Color Palette
    COLOR_BG = (12, 15, 23)
    COLOR_PANEL = (19, 24, 38)
    COLOR_PANEL_INNER = (13, 17, 28)
    COLOR_BORDER = (34, 43, 66)
    COLOR_CYAN = (0, 229, 255)
    COLOR_PURPLE = (175, 110, 255)
    COLOR_GREEN = (0, 230, 118)
    COLOR_GOLD = (255, 195, 0)
    COLOR_RED = (255, 80, 80)
    COLOR_TEXT_PRIMARY = (245, 247, 250)
    COLOR_TEXT_SECONDARY = (145, 158, 182)
    COLOR_TEXT_MUTED = (85, 98, 125)

    STEM_COLORS = [COLOR_CYAN, COLOR_PURPLE, COLOR_GREEN]

    # Top Header Tabs: Single Person vs Multiple People
    btn_single = pygame.Rect(350, 15, 195, 38)
    btn_multi = pygame.Rect(555, 15, 215, 38)
    btn_reset = pygame.Rect(width - 140, 17, 108, 34)

    # Left Scene Sidebar (used in Single Person mode)
    sidebar_x, sidebar_y, sidebar_w, sidebar_h = 20, 74, 220, height - 114
    scene_rects = [
        pygame.Rect(sidebar_x + 12, sidebar_y + 52 + i * 74, sidebar_w - 24, 62)
        for i in range(len(SCENES))
    ]

    smooth_bands = np.zeros(engine.NUM_BANDS, dtype=np.float32)
    smooth_stem_peaks = [0.0] * len(engine.stems_data)
    active_drag_idx: Optional[int] = None
    fader_rects: List[pygame.Rect] = []
    strip_rects: List[pygame.Rect] = []

    def _apply_fader(idx: int, my: int):
        if idx < 0 or idx >= len(fader_rects):
            return
        fr = fader_rects[idx]
        rel = max(0.0, min(1.0, 1.0 - ((my - fr.top) / float(fr.height))))
        if engine.top_mode == "single":
            cfg = next(s for s in SCENES if s["id"] == engine.scene_id)
            key = cfg["params"][idx]["key"]
            engine.set_params({key: rel})
        else:
            engine.set_params({f"stem_{idx + 1}": rel})

    running = True
    try:
        while running:
            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    running = False
                elif event.type == pygame.KEYDOWN:
                    if event.key == pygame.K_ESCAPE:
                        running = False
                    elif event.key == pygame.K_TAB:
                        engine.set_top_mode("multiple" if engine.top_mode == "single" else "single")
                        active_drag_idx = None
                    elif event.key == pygame.K_r:
                        engine.reset_current_params()
                    elif event.key == pygame.K_0 and engine.top_mode == "multiple":
                        engine.reset_current_params(0.0)
                    elif event.key == pygame.K_SPACE and engine.top_mode == "single":
                        next_sc = (engine.scene_id % len(SCENES)) + 1
                        engine.set_scene(next_sc)
                        active_drag_idx = None
                    elif event.key in (pygame.K_1, pygame.K_2, pygame.K_3) and engine.top_mode == "single":
                        engine.set_scene(event.key - pygame.K_0)
                        active_drag_idx = None
                elif event.type == pygame.MOUSEBUTTONUP and event.button == 1:
                    active_drag_idx = None
                elif event.type == pygame.MOUSEMOTION and active_drag_idx is not None:
                    _apply_fader(active_drag_idx, event.pos[1])
                elif event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
                    m_pos = event.pos
                    if btn_single.collidepoint(m_pos):
                        engine.set_top_mode("single")
                        active_drag_idx = None
                    elif btn_multi.collidepoint(m_pos):
                        engine.set_top_mode("multiple")
                        active_drag_idx = None
                    elif btn_reset.collidepoint(m_pos):
                        engine.reset_current_params()
                    else:
                        handled = False
                        if engine.top_mode == "single":
                            for i, s_rect in enumerate(scene_rects):
                                if s_rect.collidepoint(m_pos):
                                    engine.set_scene(SCENES[i]["id"])
                                    active_drag_idx = None
                                    handled = True
                                    break
                        if not handled:
                            for i, fr in enumerate(fader_rects):
                                if fr.inflate(32, 16).collidepoint(m_pos):
                                    active_drag_idx = i
                                    _apply_fader(i, m_pos[1])
                                    break
                elif event.type == pygame.MOUSEWHEEL:
                    m_pos = pygame.mouse.get_pos()
                    vis_now = engine.get_visual_data()
                    for i, sr in enumerate(strip_rects):
                        if sr.collidepoint(m_pos):
                            if engine.top_mode == "single":
                                cfg = next(s for s in SCENES if s["id"] == engine.scene_id)
                                key = cfg["params"][i]["key"]
                                cur_v = vis_now["params"][key]
                                engine.set_params({key: cur_v + event.y * 0.05})
                            else:
                                cur_v = vis_now["stem_levels"][i]
                                engine.set_params({f"stem_{i + 1}": cur_v + event.y * 0.05})
                            break

            vis = engine.get_visual_data()
            smooth_bands = np.maximum(vis["bands"], smooth_bands * 0.82)
            for i in range(len(smooth_stem_peaks)):
                smooth_stem_peaks[i] = max(vis["stem_peaks"][i], smooth_stem_peaks[i] * 0.84)

            m_pos = pygame.mouse.get_pos()
            screen.fill(COLOR_BG)

            # ==================================================================
            # TOP HEADER BAR
            # ==================================================================
            header_rect = pygame.Rect(20, 10, width - 40, 50)
            pygame.draw.rect(screen, COLOR_PANEL, header_rect, border_radius=8)
            pygame.draw.rect(screen, COLOR_BORDER, header_rect, width=1, border_radius=8)

            screen.blit(title_font.render("Sound of Gestures", True, COLOR_TEXT_PRIMARY), (36, 15))
            screen.blit(small_font.render("Interactive Demo Controller", True, COLOR_TEXT_SECONDARY), (36, 36))

            # Top Mode 1: Single Person
            s_act = (vis["top_mode"] == "single")
            s_hov = btn_single.collidepoint(m_pos)
            pygame.draw.rect(screen, (20, 48, 70) if s_act else ((28, 36, 52) if s_hov else COLOR_PANEL_INNER), btn_single, border_radius=6)
            pygame.draw.rect(screen, COLOR_CYAN if s_act else COLOR_BORDER, btn_single, width=2 if s_act else 1, border_radius=6)
            pygame.draw.circle(screen, COLOR_CYAN if s_act else (70, 80, 105), (btn_single.x + 16, btn_single.centery), 4 if s_act else 3)
            screen.blit(card_font.render("Single Person", True, COLOR_CYAN if s_act else (COLOR_TEXT_PRIMARY if s_hov else COLOR_TEXT_SECONDARY)), (btn_single.x + 30, btn_single.y + 9))

            # Top Mode 2: Multiple People
            m_act = (vis["top_mode"] == "multiple")
            m_hov = btn_multi.collidepoint(m_pos)
            pygame.draw.rect(screen, (22, 54, 42) if m_act else ((28, 36, 52) if m_hov else COLOR_PANEL_INNER), btn_multi, border_radius=6)
            pygame.draw.rect(screen, COLOR_GREEN if m_act else COLOR_BORDER, btn_multi, width=2 if m_act else 1, border_radius=6)
            pygame.draw.circle(screen, COLOR_GREEN if m_act else (70, 80, 105), (btn_multi.x + 16, btn_multi.centery), 4 if m_act else 3)
            screen.blit(card_font.render("Multiple People", True, COLOR_GREEN if m_act else (COLOR_TEXT_PRIMARY if m_hov else COLOR_TEXT_SECONDARY)), (btn_multi.x + 30, btn_multi.y + 9))

            screen.blit(mini_font.render("[Tab: switch]", True, COLOR_TEXT_MUTED), (btn_multi.right + 14, 28))

            # Reset Button
            r_hov = btn_reset.collidepoint(m_pos)
            pygame.draw.rect(screen, (32, 40, 58) if r_hov else COLOR_PANEL_INNER, btn_reset, border_radius=6)
            pygame.draw.rect(screen, COLOR_BORDER, btn_reset, width=1, border_radius=6)
            r_txt = small_font.render("Reset (R)", True, COLOR_TEXT_PRIMARY if r_hov else COLOR_TEXT_SECONDARY)
            screen.blit(r_txt, (btn_reset.centerx - r_txt.get_width() // 2, btn_reset.centery - r_txt.get_height() // 2))

            # ==================================================================
            # BODY: SINGLE PERSON vs MULTIPLE PEOPLE
            # ==================================================================
            fader_rects = []
            strip_rects = []

            if vis["top_mode"] == "single":
                # --- Left Sidebar: 3 Curated Audio Scenes ---
                pygame.draw.rect(screen, COLOR_PANEL, (sidebar_x, sidebar_y, sidebar_w, sidebar_h), border_radius=8)
                pygame.draw.rect(screen, COLOR_BORDER, (sidebar_x, sidebar_y, sidebar_w, sidebar_h), width=1, border_radius=8)
                screen.blit(card_font.render("Audio Modes", True, COLOR_TEXT_PRIMARY), (sidebar_x + 16, sidebar_y + 16))

                for i, sc_cfg in enumerate(SCENES):
                    sr = scene_rects[i]
                    is_sel = (vis["scene_id"] == sc_cfg["id"])
                    is_hov = sr.collidepoint(m_pos)
                    pygame.draw.rect(screen, (20, 48, 70) if is_sel else ((28, 36, 52) if is_hov else COLOR_PANEL_INNER), sr, border_radius=7)
                    pygame.draw.rect(screen, COLOR_CYAN if is_sel else COLOR_BORDER, sr, width=2 if is_sel else 1, border_radius=7)
                    pygame.draw.circle(screen, COLOR_CYAN if is_sel else (70, 80, 105), (sr.x + 16, sr.y + 22), 4 if is_sel else 3)
                    screen.blit(card_font.render(f"{sc_cfg['id']}. {sc_cfg['name']}", True, COLOR_CYAN if is_sel else COLOR_TEXT_PRIMARY), (sr.x + 28, sr.y + 11))
                    p_summary = " · ".join(p["label"].split()[0] for p in sc_cfg["params"])
                    screen.blit(mini_font.render(p_summary, True, COLOR_TEXT_SECONDARY if is_sel else COLOR_TEXT_MUTED), (sr.x + 14, sr.y + 38))

                hint_s = mini_font.render("Press 1-3 or Space to switch", True, COLOR_TEXT_MUTED)
                screen.blit(hint_s, (sidebar_x + (sidebar_w - hint_s.get_width()) // 2, sidebar_y + 290))

                # Mini live spectrum at bottom of sidebar
                sp_x, sp_y, sp_w, sp_h = sidebar_x + 14, sidebar_y + sidebar_h - 125, sidebar_w - 28, 108
                screen.blit(mini_font.render("LIVE SPECTRUM", True, COLOR_TEXT_MUTED), (sp_x, sp_y - 18))
                pygame.draw.rect(screen, COLOR_PANEL_INNER, (sp_x, sp_y, sp_w, sp_h), border_radius=6)
                pygame.draw.rect(screen, COLOR_BORDER, (sp_x, sp_y, sp_w, sp_h), width=1, border_radius=6)
                nb = len(smooth_bands)
                bw = (sp_w - 10) / float(nb)
                for bi in range(nb):
                    bh = int(math.sqrt(min(1.0, smooth_bands[bi] / 0.008)) * (sp_h - 10))
                    if bh > 1:
                        bx = int(sp_x + 5 + bi * bw)
                        pygame.draw.rect(screen, COLOR_CYAN, (bx, sp_y + sp_h - 5 - bh, max(2, int(bw) - 1), bh), border_radius=1)

                # --- Right Main Area: 4 Simultaneous Parameter Faders ---
                active_cfg = next(s for s in SCENES if s["id"] == vis["scene_id"])
                main_x = sidebar_x + sidebar_w + 16
                main_w = width - main_x - 20
                main_y = sidebar_y
                main_h = sidebar_h

                # Scene Title Banner
                banner_h = 54
                pygame.draw.rect(screen, COLOR_PANEL, (main_x, main_y, main_w, banner_h), border_radius=8)
                pygame.draw.rect(screen, COLOR_BORDER, (main_x, main_y, main_w, banner_h), width=1, border_radius=8)
                screen.blit(title_font.render(f"Scene {active_cfg['id']}: {active_cfg['name']}", True, COLOR_TEXT_PRIMARY), (main_x + 18, main_y + 8))
                screen.blit(small_font.render(active_cfg["subtitle"], True, COLOR_TEXT_SECONDARY), (main_x + 18, main_y + 30))

                # 4 Fader Channel Strips
                f_area_y = main_y + banner_h + 14
                f_area_h = main_h - banner_h - 14
                gap = 14
                sw = (main_w - gap * 3) // 4

                for i, p_cfg in enumerate(active_cfg["params"]):
                    sx = main_x + i * (sw + gap)
                    sr = pygame.Rect(sx, f_area_y, sw, f_area_h)
                    fr = pygame.Rect(sx + sw // 2 - 13, f_area_y + 68, 26, f_area_h - 134)
                    strip_rects.append(sr)
                    fader_rects.append(fr)

                    key = p_cfg["key"]
                    accent = p_cfg["color"]
                    val = vis["params"][key]

                    pygame.draw.rect(screen, COLOR_PANEL, sr, border_radius=10)
                    pygame.draw.rect(screen, accent if active_drag_idx == i else COLOR_BORDER, sr, width=2 if active_drag_idx == i else 1, border_radius=10)

                    lbl_s = card_font.render(p_cfg["label"], True, accent)
                    screen.blit(lbl_s, (sr.centerx - lbl_s.get_width() // 2, sr.y + 16))
                    key_s = mini_font.render(f"param: {key}", True, COLOR_TEXT_MUTED)
                    screen.blit(key_s, (sr.centerx - key_s.get_width() // 2, sr.y + 38))

                    # Track
                    track = pygame.Rect(fr.centerx - 4, fr.top, 8, fr.height)
                    pygame.draw.rect(screen, COLOR_PANEL_INNER, track, border_radius=4)
                    pygame.draw.rect(screen, COLOR_BORDER, track, width=1, border_radius=4)
                    for frac in (0.0, 0.25, 0.5, 0.75, 1.0):
                        ty = fr.bottom - int(frac * fr.height)
                        pygame.draw.line(screen, COLOR_BORDER, (fr.left - 12, ty), (fr.left - 3, ty), 1)
                        pygame.draw.line(screen, COLOR_BORDER, (fr.right + 3, ty), (fr.right + 12, ty), 1)

                    # Fill (from center for bipolar params, from bottom for unipolar)
                    is_bipolar = key in ("pan", "varispeed", "pitch", "speed")
                    knob_y = fr.bottom - int(val * fr.height)
                    if is_bipolar:
                        mid_y = fr.top + fr.height // 2
                        top_f = min(mid_y, knob_y)
                        fh = abs(knob_y - mid_y)
                        if fh > 1:
                            pygame.draw.rect(screen, accent, (track.x, top_f, track.w, fh), border_radius=4)
                    else:
                        fh = int(val * fr.height)
                        if fh > 1:
                            pygame.draw.rect(screen, accent, (track.x, fr.bottom - fh, track.w, fh), border_radius=4)

                    # Knob
                    knob = pygame.Rect(fr.centerx - 20, knob_y - 9, 40, 18)
                    pygame.draw.rect(screen, (36, 46, 68), knob, border_radius=5)
                    pygame.draw.rect(screen, accent, knob, width=2, border_radius=5)
                    pygame.draw.line(screen, COLOR_TEXT_PRIMARY, (knob.x + 8, knob_y), (knob.right - 8, knob_y), 2)

                    # Live value readout
                    rd_str = _format_param_readout(key, vis)
                    rd_s = stat_font.render(rd_str, True, COLOR_TEXT_PRIMARY)
                    screen.blit(rd_s, (sr.centerx - rd_s.get_width() // 2, fr.bottom + 18))

            else:
                # ==============================================================
                # MULTIPLE PEOPLE MODE: 3 Synchronized Stem Faders (Stems_WaterSigns)
                # ==============================================================
                n_stems = len(engine.stems_data)
                banner_rect = pygame.Rect(20, sidebar_y, width - 40, 54)
                pygame.draw.rect(screen, COLOR_PANEL, banner_rect, border_radius=8)
                pygame.draw.rect(screen, COLOR_BORDER, banner_rect, width=1, border_radius=8)
                screen.blit(title_font.render("Multiple People  ·  Stems_WaterSigns", True, COLOR_TEXT_PRIMARY), (38, sidebar_y + 8))
                screen.blit(small_font.render(f"{n_stems} synchronized stems on one shared loop — each person controls one layer", True, COLOR_TEXT_SECONDARY), (38, sidebar_y + 30))

                f_area_y = sidebar_y + 68
                f_area_h = sidebar_h - 68
                sw = 250
                gap = 28
                start_x = (width - (n_stems * sw + (n_stems - 1) * gap)) // 2

                for i in range(n_stems):
                    sx = start_x + i * (sw + gap)
                    sr = pygame.Rect(sx, f_area_y, sw, f_area_h)
                    fr = pygame.Rect(sx + 82, f_area_y + 72, 26, f_area_h - 134)
                    strip_rects.append(sr)
                    fader_rects.append(fr)

                    accent = STEM_COLORS[i % len(STEM_COLORS)]
                    lvl = vis["stem_levels"][i]

                    pygame.draw.rect(screen, COLOR_PANEL, sr, border_radius=10)
                    pygame.draw.rect(screen, accent if active_drag_idx == i else COLOR_BORDER, sr, width=2 if active_drag_idx == i else 1, border_radius=10)

                    t_s = card_font.render(f"Person {i + 1}  (Stem {i + 1})", True, accent if lvl > 0.0 else COLOR_TEXT_MUTED)
                    screen.blit(t_s, (sr.centerx - t_s.get_width() // 2, sr.y + 16))
                    raw_n = engine.stem_names[i]
                    disp_n = raw_n if len(raw_n) <= 26 else "..." + raw_n[-23:]
                    n_s = mini_font.render(disp_n, True, COLOR_TEXT_SECONDARY)
                    screen.blit(n_s, (sr.centerx - n_s.get_width() // 2, sr.y + 40))

                    # Track
                    track = pygame.Rect(fr.centerx - 4, fr.top, 8, fr.height)
                    pygame.draw.rect(screen, COLOR_PANEL_INNER, track, border_radius=4)
                    pygame.draw.rect(screen, COLOR_BORDER, track, width=1, border_radius=4)
                    for frac in (0.0, 0.25, 0.5, 0.75, 1.0):
                        ty = fr.bottom - int(frac * fr.height)
                        pygame.draw.line(screen, COLOR_BORDER, (fr.left - 12, ty), (fr.left - 3, ty), 1)

                    fh = int(lvl * fr.height)
                    if fh > 1:
                        pygame.draw.rect(screen, accent, (track.x, fr.bottom - fh, track.w, fh), border_radius=4)

                    knob_y = fr.bottom - int(lvl * fr.height)
                    knob = pygame.Rect(fr.centerx - 20, knob_y - 9, 40, 18)
                    pygame.draw.rect(screen, (36, 46, 68), knob, border_radius=5)
                    pygame.draw.rect(screen, accent if lvl > 0.0 else COLOR_TEXT_MUTED, knob, width=2, border_radius=5)
                    pygame.draw.line(screen, COLOR_TEXT_PRIMARY, (knob.x + 8, knob_y), (knob.right - 8, knob_y), 2)

                    # Live VU Meter
                    vu = pygame.Rect(fr.right + 36, fr.top, 16, fr.height)
                    pygame.draw.rect(screen, COLOR_PANEL_INNER, vu, border_radius=4)
                    pygame.draw.rect(screen, COLOR_BORDER, vu, width=1, border_radius=4)
                    vu_h = int(min(1.0, math.sqrt(smooth_stem_peaks[i] * 1.6)) * (vu.height - 4))
                    if vu_h > 1:
                        vu_col = COLOR_RED if smooth_stem_peaks[i] > 0.85 else accent
                        pygame.draw.rect(screen, vu_col, (vu.x + 2, vu.bottom - 2 - vu_h, vu.w - 4, vu_h), border_radius=3)

                    pct_s = stat_font.render(f"{int(round(lvl * 100)):3d}%", True, COLOR_TEXT_PRIMARY if lvl > 0.0 else COLOR_TEXT_MUTED)
                    screen.blit(pct_s, (sr.centerx - pct_s.get_width() // 2, fr.bottom + 18))

            # Footer
            foot_txt = "Drag faders or scroll wheel  |  Tab: Single / Multiple  |  1-3 / Space: Scene  |  R: Reset  |  Esc: Quit"
            f_s = mini_font.render(foot_txt, True, COLOR_TEXT_MUTED)
            screen.blit(f_s, ((width - f_s.get_width()) // 2, height - 26))

            pygame.display.flip()
            clock.tick(60)
    finally:
        engine.stop()
        pygame.quit()


# ==============================================================================
# ENTRY POINT
# ==============================================================================

def main():
    parser = argparse.ArgumentParser(description="Sound of Gestures — Demo Controller (Single & Multiple People)")
    parser.add_argument("--test", action="store_true", help="Run automated verification without UI")
    args = parser.parse_args()

    if args.test:
        print("[Testing DemoSoundEngine: Single Person (3 Scenes) + Multiple People (3 Stems)]")
        eng = DemoSoundEngine()
        frames = eng.block_size
        out = np.zeros((frames, 2), dtype=np.float32)

        # Scene 1: DreamyDrone (lowpass, flutter, pan, sh_speed)
        eng.set_scene(1)
        eng.set_params({"lowpass": 0.4, "flutter": 0.6, "pan": 0.2, "sh_speed": 0.7})
        for _ in range(15):
            eng._audio_callback(out, frames, None, None)
        assert not np.isnan(out).any() and float(np.max(np.abs(out))) > 0.005
        print("  Scene 1 (DreamyDrone: lowpass, flutter, pan, S&H) -> OK")

        # Scene 2: DarkCinematic (lowpass, flutter, pan, varispeed)
        eng.set_scene(2)
        eng.set_params({"lowpass": 0.6, "flutter": 0.4, "pan": 0.8, "varispeed": 0.75})
        for _ in range(15):
            eng._audio_callback(out, frames, None, None)
        assert not np.isnan(out).any() and float(np.max(np.abs(out))) > 0.005
        print("  Scene 2 (DarkCinematic: lowpass, flutter, pan, varispeed) -> OK")

        # Scene 3: Techno (lowpass, reverb, pitch, speed)
        eng.set_scene(3)
        eng.set_params({"lowpass": 0.7, "reverb": 0.6, "pitch": 0.75, "speed": 0.25})
        for _ in range(15):
            eng._audio_callback(out, frames, None, None)
        assert not np.isnan(out).any() and float(np.max(np.abs(out))) > 0.005
        print("  Scene 3 (Techno: lowpass, reverb, decoupled pitch & speed) -> OK")

        # Multiple People: Stems_WaterSigns (3 synced stems)
        eng.set_top_mode("multiple")
        eng._stems_playhead = eng.stems_total_frames // 2
        eng.set_params({"stem_1": 1.0, "stem_2": 0.5, "stem_3": 0.0})
        for _ in range(15):
            eng._audio_callback(out, frames, None, None)
        assert not np.isnan(out).any() and float(np.max(np.abs(out))) > 0.005
        print("  Multiple People (Stems_WaterSigns: 3 synced stems) -> OK")

        print("[Verification PASSED] All Single & Multiple People demo modes verified cleanly!")
        return

    run_demo_ui()


if __name__ == "__main__":
    main()
