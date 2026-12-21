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
    {
        "id": 4,
        "name": "Funky Stem 1",
        "stem_index": 0,
        "subtitle": "Funky Stems (Layer 1) + Volume, Resonant LP, Ping-Pong & Box-to-Big-Room",
        "params": [
            {"key": "volume",      "label": "Volume",          "default": 0.85, "color": (0, 230, 118)},
            {"key": "res_lowpass", "label": "Resonant LP",     "default": 1.0,  "color": (255, 195, 0)},
            {"key": "pingpong",    "label": "Ping-Pong Delay", "default": 0.0,  "color": (0, 229, 255)},
            {"key": "openness",    "label": "Box -> Big Room", "default": 0.50, "color": (95, 165, 255)},
        ],
    },
    {
        "id": 5,
        "name": "Funky Stem 2",
        "stem_index": 1,
        "subtitle": "Funky Stems (Layer 2) + Volume, Resonant LP, Ping-Pong & Box-to-Big-Room",
        "params": [
            {"key": "volume",      "label": "Volume",          "default": 0.85, "color": (0, 230, 118)},
            {"key": "res_lowpass", "label": "Resonant LP",     "default": 1.0,  "color": (255, 195, 0)},
            {"key": "pingpong",    "label": "Ping-Pong Delay", "default": 0.0,  "color": (0, 229, 255)},
            {"key": "openness",    "label": "Box -> Big Room", "default": 0.50, "color": (95, 165, 255)},
        ],
    },
    {
        "id": 6,
        "name": "Funky Stem 3",
        "stem_index": 2,
        "subtitle": "Funky Stems (Layer 3) + Volume, Resonant LP, Ping-Pong & Box-to-Big-Room",
        "params": [
            {"key": "volume",      "label": "Volume",          "default": 0.85, "color": (0, 230, 118)},
            {"key": "res_lowpass", "label": "Resonant LP",     "default": 1.0,  "color": (255, 195, 0)},
            {"key": "pingpong",    "label": "Ping-Pong Delay", "default": 0.0,  "color": (0, 229, 255)},
            {"key": "openness",    "label": "Box -> Big Room", "default": 0.50, "color": (95, 165, 255)},
        ],
    },
]


# ==============================================================================
# REUSABLE 4-EFFECT FUNKY STEM DSP STRIP
# ==============================================================================

class FunkyStemStrip:
    """
    Independent real-time 4-effect DSP channel for one Funky Stem:
      1. volume      (0.0 silence -> 1.0 full)
      2. res_lowpass (80 Hz - 8 kHz with bold singing Q=7.0 resonance; bypassed at 1.0)
      3. pingpong    (Fixed 240 ms double-time @ 125 BPM L<->R bounce; fader = feedback)
      4. openness    (Bipolar Box <-> Neutral 0.50 <-> Big Room spatializer + built-in Boxy EQ)
    """

    MIN_LP_FREQ = 80.0
    MAX_LP_FREQ = 8000.0
    REVERB_DELAYS_L = (1117, 1361, 1559, 1783, 2027, 2293)
    REVERB_DELAYS_R = (1153, 1399, 1597, 1823, 2069, 2339)

    def __init__(self, sr: int = 44100, default_volume: float = 0.85):
        self.sr = sr
        self.params: Dict[str, float] = {
            "volume": default_volume,
            "res_lowpass": 1.0,
            "pingpong": 0.0,
            "openness": 0.50,
        }
        self._sm_volume = default_volume
        self._sm_res_lp = 1.0
        self._sm_pingpong = 0.0
        self._sm_openness = 0.50

        self.res_cutoff_hz = self._calc_cutoff(1.0)
        self.btr_lp_hz = 12000.0
        self.btr_wet_mix = 0.0
        self.btr_width = 1.0
        self.peak = 0.0

        # Audio-owned presence state: "active" | "idle" (soft breathing glow)
        self.state: str = "active"
        self._idle_blend: float = 0.0
        self._breath_phase: float = 0.0

        self.init_for_sr(sr)

    @classmethod
    def _calc_cutoff(cls, norm_val: float) -> float:
        c = max(0.0, min(1.0, float(norm_val)))
        return float(cls.MIN_LP_FREQ * ((cls.MAX_LP_FREQ / cls.MIN_LP_FREQ) ** c))

    @staticmethod
    def _biquad_lp_sos(cutoff_hz: float, q: float, sr: int) -> np.ndarray:
        fc = max(40.0, min(0.45 * sr, float(cutoff_hz)))
        qv = max(0.5, min(12.0, float(q)))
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

    @staticmethod
    def _biquad_hp_sos(cutoff_hz: float, q: float, sr: int) -> np.ndarray:
        fc = max(18.0, min(0.42 * sr, float(cutoff_hz)))
        qv = max(0.5, min(8.0, float(q)))
        w0 = 2.0 * math.pi * fc / sr
        cos_w0 = math.cos(w0)
        alpha = math.sin(w0) / (2.0 * qv)
        b0 = 0.5 * (1.0 + cos_w0)
        b1 = -(1.0 + cos_w0)
        b2 = 0.5 * (1.0 + cos_w0)
        a0 = 1.0 + alpha
        a1 = -2.0 * cos_w0
        a2 = 1.0 - alpha
        return np.array([[b0 / a0, b1 / a0, b2 / a0, 1.0, a1 / a0, a2 / a0]], dtype=np.float64)

    @staticmethod
    def _biquad_peaking_sos(center_hz: float, q: float, gain_db: float, sr: int) -> np.ndarray:
        fc = max(40.0, min(0.45 * sr, float(center_hz)))
        qv = max(0.5, min(10.0, float(q)))
        A = 10.0 ** (float(gain_db) / 40.0)
        w0 = 2.0 * math.pi * fc / sr
        cos_w0 = math.cos(w0)
        alpha = math.sin(w0) / (2.0 * qv)
        b0 = 1.0 + alpha * A
        b1 = -2.0 * cos_w0
        b2 = 1.0 - alpha * A
        a0 = 1.0 + alpha / A
        a1 = -2.0 * cos_w0
        a2 = 1.0 - alpha / A
        return np.array([[b0 / a0, b1 / a0, b2 / a0, 1.0, a1 / a0, a2 / a0]], dtype=np.float64)

    def init_for_sr(self, sr: int):
        self.sr = sr
        self.res_cutoff_hz = self._calc_cutoff(self._sm_res_lp)
        self._rlp_sos = self._biquad_lp_sos(self.res_cutoff_hz, 7.0, sr)
        self._rlp_zi = np.zeros((1, 2, 2), dtype=np.float64)

        self._pp_len = int(sr * 0.75)
        self._pp_buf = np.zeros((self._pp_len, 2), dtype=np.float32)
        self._pp_w = 0

        self._rev_bufs_l = [np.zeros(d, dtype=np.float32) for d in self.REVERB_DELAYS_L]
        self._rev_bufs_r = [np.zeros(d, dtype=np.float32) for d in self.REVERB_DELAYS_R]
        self._rev_idx_l = [0] * len(self.REVERB_DELAYS_L)
        self._rev_idx_r = [0] * len(self.REVERB_DELAYS_R)
        self._rev_damp_sos = signal.butter(1, 4200.0, btype="low", fs=sr, output="sos")
        self._rev_damp_zi = np.zeros((self._rev_damp_sos.shape[0], 2, 2), dtype=np.float32)

        self._btr_lp_sos = self._biquad_lp_sos(12000.0, 0.71, sr)
        self._btr_lp_zi = np.zeros((1, 2, 2), dtype=np.float64)
        self._btr_hp_sos = self._biquad_hp_sos(20.0, 0.71, sr)
        self._btr_hp_zi = np.zeros((1, 2, 2), dtype=np.float64)
        self._btr_bell_sos = self._biquad_peaking_sos(500.0, 2.2, 0.0, sr)
        self._btr_bell_zi = np.zeros((1, 2, 2), dtype=np.float64)
        self._haas_len = int(sr * 0.025) + 16
        self._haas_buf = np.zeros(self._haas_len, dtype=np.float32)
        self._haas_w = 0

    def reset(self, volume: float = 0.85):
        self.params["volume"] = max(0.0, min(1.0, float(volume)))
        self.params["res_lowpass"] = 1.0
        self.params["pingpong"] = 0.0
        self.params["openness"] = 0.50
        self._sm_volume = self.params["volume"]
        self._sm_res_lp = 1.0
        self._sm_pingpong = 0.0
        self._sm_openness = 0.50
        self.res_cutoff_hz = self._calc_cutoff(1.0)
        self.btr_lp_hz = 12000.0
        self.btr_wet_mix = 0.0
        self.btr_width = 1.0
        self._rlp_zi.fill(0.0)
        self._pp_buf.fill(0.0)
        self._btr_lp_zi.fill(0.0)
        self._btr_hp_zi.fill(0.0)
        self._btr_bell_zi.fill(0.0)
        self._haas_buf.fill(0.0)

    def set_params(self, updates: Dict[str, float]):
        for k, v in updates.items():
            if k in self.params:
                self.params[k] = max(0.0, min(1.0, float(v)))

    def set_state(self, state: str):
        """Set stem presence state: 'active' (full control) or 'idle' / 'empty' (soft breathing glow)."""
        self.state = "idle" if state in ("idle", "empty") else "active"

    def process_block(
        self,
        chunk: np.ndarray,
        frames: int,
        welcome_env: float = 0.0,
        duck_scale: float = 1.0,
    ) -> np.ndarray:
        """Process one stereo block through Resonant LP -> Ping-Pong -> Box-to-Big-Room -> Volume."""
        # Smooth idle/empty breathing state (0.0 = active, 1.0 = soft breathing glow)
        dt = frames / float(self.sr)
        self._breath_phase = (self._breath_phase + dt * 0.80) % (2.0 * math.pi)
        breath = 0.5 + 0.5 * math.sin(self._breath_phase)
        if self.state == "idle":
            self._idle_blend = min(1.0, self._idle_blend + dt * 0.65)
        else:
            self._idle_blend = max(0.0, self._idle_blend - dt * 5.0)
        ib = self._idle_blend

        # Effective targets after blending idle breathing + welcome swell + spotlight duck
        idle_vol = 0.20 + 0.08 * breath
        tgt_v = self.params["volume"] * (1.0 - ib) + idle_vol * ib
        if welcome_env > 0.005:
            tgt_v = max(tgt_v, 0.25 + 0.72 * welcome_env)
        tgt_v = max(0.0, min(1.0, tgt_v * duck_scale))

        # Fast silent bypass check (volume ramping to 0)
        alpha_v = 1.0 - math.exp(-frames / (float(self.sr) * 0.015))
        start_v = self._sm_volume
        end_v = start_v + (tgt_v - start_v) * alpha_v
        if abs(tgt_v - end_v) < 1e-4:
            end_v = tgt_v
        self._sm_volume = end_v

        if start_v < 1e-4 and end_v < 1e-4:
            self.peak = 0.0
            return np.zeros((frames, 2), dtype=np.float32)

        # 1. Bold Singing Resonant Low-Pass (blends into warm breathing 260-370 Hz when idle; opens cleanly on welcome)
        alpha_lp = 1.0 - math.exp(-frames / (float(self.sr) * 0.025))
        tgt_lp = self.params["res_lowpass"]
        self._sm_res_lp += (tgt_lp - self._sm_res_lp) * alpha_lp
        if abs(tgt_lp - self._sm_res_lp) < 1e-4:
            self._sm_res_lp = tgt_lp
        base_cutoff = self._calc_cutoff(self._sm_res_lp)
        idle_cutoff = 260.0 + 110.0 * breath
        eff_cutoff = math.exp(math.log(max(base_cutoff, 80.0)) * (1.0 - ib) + math.log(idle_cutoff) * ib)
        if welcome_env > 0.005:
            eff_cutoff = max(eff_cutoff, 400.0 * ((8000.0 / 400.0) ** welcome_env))
        self.res_cutoff_hz = eff_cutoff

        out = chunk
        if self._sm_res_lp <= 0.992 or ib > 0.005:
            engage = min(1.0, max(0.0, (0.992 - self._sm_res_lp) / 0.05))
            active_q = 0.71 + (7.0 - 0.71) * engage
            q_val = active_q * (1.0 - ib) + 1.15 * ib
            if welcome_env > 0.005:
                q_val = q_val * (1.0 - welcome_env) + 0.71 * welcome_env
            self._rlp_sos = self._biquad_lp_sos(self.res_cutoff_hz, q_val, self.sr)
            filtered, self._rlp_zi = signal.sosfilt(self._rlp_sos, out, axis=0, zi=self._rlp_zi)
            out = np.tanh(filtered.astype(np.float32, copy=False) * (1.0 / (1.0 + 0.05 * max(0.0, q_val - 1.0))))

        # 2. Fixed Double-Time Ping-Pong Delay (fades cleanly off when idle)
        alpha_pp = 1.0 - math.exp(-frames / (float(self.sr) * 0.03))
        tgt_pp = self.params["pingpong"] * (1.0 - ib)
        start_p = self._sm_pingpong
        end_p = start_p + (tgt_pp - start_p) * alpha_pp
        if abs(tgt_pp - end_p) < 1e-4:
            end_p = tgt_pp
        self._sm_pingpong = end_p

        d_samp = max(64, min(self._pp_len - frames - 1, int(round(self.sr * 0.240))))
        fb_pp = end_p * 0.78
        idx_w = (self._pp_w + np.arange(frames)) % self._pp_len
        idx_r = (idx_w - d_samp) % self._pp_len
        tap = self._pp_buf[idx_r].copy()
        dry_mono = 0.5 * (out[:, 0] + out[:, 1])
        self._pp_buf[idx_w, 0] = np.tanh(dry_mono + tap[:, 1] * fb_pp)
        self._pp_buf[idx_w, 1] = np.tanh(tap[:, 0] * fb_pp)
        self._pp_w = (self._pp_w + frames) % self._pp_len

        if start_p >= 1e-4 or end_p >= 1e-4:
            sw = min(1.0, start_p / 0.12) * 0.72
            ew = min(1.0, end_p / 0.12) * 0.72
            out = out + tap * np.linspace(sw, ew, frames, dtype=np.float32)[:, np.newaxis]

        # 3. Bipolar Box-to-Big-Room Spatializer (relaxes toward neutral 0.50 when idle)
        raw_open = self.params["openness"] * (1.0 - ib) + 0.50 * ib
        prev_open = self._sm_openness
        sm_open = prev_open * 0.85 + raw_open * 0.15
        if abs(raw_open - sm_open) < 1e-4:
            sm_open = raw_open
        self._sm_openness = sm_open

        box_amt = max(0.0, (0.5 - sm_open) * 2.0)
        prev_room = max(0.0, (prev_open - 0.5) * 2.0)
        room_amt = max(0.0, (sm_open - 0.5) * 2.0)

        if box_amt > 0.005:
            hp_hz = 20.0 * ((230.0 / 20.0) ** (box_amt ** 1.15))
            if hp_hz > 24.0:
                self._btr_hp_sos = self._biquad_hp_sos(hp_hz, 0.75, self.sr)
                out, self._btr_hp_zi = signal.sosfilt(self._btr_hp_sos, out, axis=0, zi=self._btr_hp_zi)
                out = out.astype(np.float32, copy=False)
            bell_db = 7.5 * (box_amt ** 1.2)
            if bell_db > 0.1:
                self._btr_bell_sos = self._biquad_peaking_sos(500.0, 2.2, bell_db, self.sr)
                out, self._btr_bell_zi = signal.sosfilt(self._btr_bell_sos, out, axis=0, zi=self._btr_bell_zi)
                out = out.astype(np.float32, copy=False)
            lp_hz = 12000.0 * ((350.0 / 12000.0) ** box_amt)
            self.btr_lp_hz = lp_hz
            self._btr_lp_sos = self._biquad_lp_sos(lp_hz, 0.71, self.sr)
            out, self._btr_lp_zi = signal.sosfilt(self._btr_lp_sos, out, axis=0, zi=self._btr_lp_zi)
            out = out.astype(np.float32, copy=False) * (1.0 + 1.45 * (box_amt ** 1.3))
        else:
            self.btr_lp_hz = 12000.0
            self._btr_lp_zi.fill(0.0)
            self._btr_hp_zi.fill(0.0)
            self._btr_bell_zi.fill(0.0)

        start_wet = 0.50 * (prev_room ** 1.15)
        end_wet = 0.50 * (room_amt ** 1.15)
        self.btr_wet_mix = end_wet

        if start_wet > 1e-4 or end_wet > 1e-4:
            fb_r = 0.25 + 0.65 * (room_amt ** 0.75)
            in_l, in_r = out[:, 0], out[:, 1]
            wet_l = np.zeros(frames, dtype=np.float32)
            wet_r = np.zeros(frames, dtype=np.float32)
            for ci in range(len(self._rev_bufs_l)):
                bl, dl, pl = self._rev_bufs_l[ci], len(self._rev_bufs_l[ci]), self._rev_idx_l[ci]
                if pl + frames <= dl:
                    ocl = bl[pl:pl + frames].copy()
                    bl[pl:pl + frames] = in_l + ocl * fb_r
                else:
                    n1 = dl - pl
                    ocl = np.concatenate((bl[pl:], bl[:frames - n1]))
                    nv = in_l + ocl * fb_r
                    bl[pl:], bl[:frames - n1] = nv[:n1], nv[n1:]
                self._rev_idx_l[ci] = (pl + frames) % dl
                wet_l += ocl

                br, dr, pr = self._rev_bufs_r[ci], len(self._rev_bufs_r[ci]), self._rev_idx_r[ci]
                if pr + frames <= dr:
                    ocr = br[pr:pr + frames].copy()
                    br[pr:pr + frames] = in_r + ocr * fb_r
                else:
                    n1 = dr - pr
                    ocr = np.concatenate((br[pr:], br[:frames - n1]))
                    nv = in_r + ocr * fb_r
                    br[pr:], br[:frames - n1] = nv[:n1], nv[n1:]
                self._rev_idx_r[ci] = (pr + frames) % dr
                wet_r += ocr

            fb_norm = 1.0 / (2.4 + 2.6 * (fb_r ** 1.4))
            wet_st = np.stack([(0.80 * wet_l + 0.20 * wet_r) * fb_norm, (0.80 * wet_r + 0.20 * wet_l) * fb_norm], axis=1)
            wet_d, self._rev_damp_zi = signal.sosfilt(self._rev_damp_sos, wet_st, axis=0, zi=self._rev_damp_zi)
            wet_ramp = np.linspace(start_wet, end_wet, frames, dtype=np.float32)[:, np.newaxis]
            dry_ramp = np.sqrt(np.clip(1.0 - wet_ramp * 0.75, 0.35, 1.0))
            out = out * dry_ramp + wet_d * wet_ramp

        if abs(prev_open - 0.5) < 1e-3 and abs(sm_open - 0.5) < 1e-3:
            self.btr_width = 1.0
        else:
            haas_d = max(16, int(self.sr * 0.012))
            hi_w = (self._haas_w + np.arange(frames)) % self._haas_len
            hi_r = (hi_w - haas_d) % self._haas_len
            self._haas_buf[hi_w] = out[:, 1]
            haas_r = self._haas_buf[hi_r]
            self._haas_w = (self._haas_w + frames) % self._haas_len

            haas_blend = 0.22 * (room_amt ** 1.4)
            r_sig = out[:, 1] * (1.0 - haas_blend) + haas_r * haas_blend
            l_sig = out[:, 0]

            start_w = (prev_open * 2.0) if prev_open <= 0.5 else (1.0 + (prev_open - 0.5) * 0.90)
            end_w = (sm_open * 2.0) if sm_open <= 0.5 else (1.0 + (sm_open - 0.5) * 0.90)
            self.btr_width = end_w
            w_ramp = np.linspace(start_w, end_w, frames, dtype=np.float32)
            mid = 0.5 * (l_sig + r_sig)
            side = 0.5 * (l_sig - r_sig) * w_ramp
            ms_comp = np.sqrt(1.12 / (1.0 + 0.12 * (w_ramp ** 2)))
            out = np.stack([(mid + side) * ms_comp, (mid - side) * ms_comp], axis=1)

        # 4. Per-Sample Volume Ramp
        ramp = np.linspace(start_v ** 1.2, end_v ** 1.2, frames, dtype=np.float32)[:, np.newaxis]
        out = out * ramp
        self.peak = float(np.max(np.abs(out)))
        return out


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

        # Preload Multiple-People synchronized stems (Stems_WaterSigns)
        self.stems_folder = self._resolve_stems_folder("Stems_WaterSigns")
        self.stem_names: List[str] = []
        self.stems_data: List[np.ndarray] = []
        self.stems_sr: int = 44100
        self._load_stems_folder(self.stems_folder)

        # Preload all Single-Person audio files (plus Water Stem tabs reusing stems_data)
        self._scene_audio: Dict[int, Tuple[np.ndarray, int]] = {}
        for sc_cfg in SCENES:
            if "file" in sc_cfg:
                path = self._resolve_audio_file(sc_cfg["file"])
                data, sr = sf.read(path, dtype="float32")
                data = self._ensure_stereo(data)
                self._scene_audio[sc_cfg["id"]] = (data, sr)
            elif "stem_index" in sc_cfg:
                s_idx = sc_cfg["stem_index"]
                if s_idx < len(self.stems_data):
                    self._scene_audio[sc_cfg["id"]] = (self.stems_data[s_idx], self.stems_sr)

        # Active audio buffer state (start on Single -> Scene 1)
        self.audio_data, self.sample_rate = self._scene_audio[self.scene_id]
        self.channels = 2
        self.total_frames = len(self.audio_data)
        self._playhead = 0
        self._float_playhead = 0.0
        self._stems_playhead = 0

        # Parameter targets (normalized 0.0 - 1.0)
        self.params: Dict[str, float] = {
            "lowpass":     1.0,
            "flutter":     0.0,
            "pan":         0.5,
            "sh_speed":    0.0,
            "varispeed":   0.5,
            "reverb":      0.0,
            "pitch":       0.5,
            "speed":       0.5,
            "volume":      0.85,
            "res_lowpass": 1.0,
            "pingpong":    0.0,
            "openness":    0.50,
        }
        self.stem_levels: List[float] = [1.0] * len(self.stems_data)
        self._stem_peaks: List[float] = [0.0] * len(self.stems_data)
        self.stem_strips: List[FunkyStemStrip] = [
            FunkyStemStrip(self.stems_sr, default_volume=1.0) for _ in range(len(self.stems_data))
        ]
        # Per-stem welcome swell timers (triggered by trigger_stem_welcome)
        self._stem_welcome_start: List[float] = [-10.0] * len(self.stems_data)

        # Smoothed DSP state (Single-Person Scenes 1-3)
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

        # Re-initialize the 3 independent FunkyStemStrip DSP channels for sample rate `sr`
        if hasattr(self, "stem_strips"):
            for strip in self.stem_strips:
                strip.init_for_sr(sr)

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
        if "stem_index" in cfg and hasattr(self, "stem_strips"):
            s_idx = cfg["stem_index"]
            if 0 <= s_idx < len(self.stem_strips):
                self.stem_strips[s_idx].reset(volume=self.params["volume"])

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
                    self.stem_strips[i].reset(volume=val)

    def set_stem_params(self, stem_idx: int, updates: Dict[str, float]) -> Dict[str, float]:
        """
        Thread-safe per-stem 4-effect setter for Multiple People / StemMixer mode.
        `stem_idx`: 0, 1, or 2 (Funky Stem 1, 2, 3)
        `updates`: normalized [0.0 - 1.0] floats for keys:
                   'volume', 'res_lowpass', 'pingpong', 'openness'
        """
        with self._lock:
            if 0 <= stem_idx < len(self.stem_strips):
                self.stem_strips[stem_idx].set_params(updates)
                if "volume" in updates:
                    self.stem_levels[stem_idx] = self.stem_strips[stem_idx].params["volume"]
                return dict(self.stem_strips[stem_idx].params)
            return {}

    def get_stem_params(self, stem_idx: int) -> Dict[str, float]:
        with self._lock:
            if 0 <= stem_idx < len(self.stem_strips):
                return dict(self.stem_strips[stem_idx].params)
            return {}

    def set_stem_state(self, stem_idx: int, state: str) -> None:
        """
        Tell audio_engine whether stem `stem_idx` (0, 1, 2) is 'active' or 'idle'/'empty'.
        audio_engine owns how idle/empty sounds (soft, warm breathing glow).
        """
        with self._lock:
            if 0 <= stem_idx < len(self.stem_strips):
                self.stem_strips[stem_idx].set_state(state)

    def trigger_stem_welcome(self, stem_idx: int) -> None:
        """
        Trigger the clean ~0.9s Welcome Volume Swell on `stem_idx` (+ subtle duck on others)
        when a new player enters that stem's zone.
        """
        with self._lock:
            if 0 <= stem_idx < len(self._stem_welcome_start):
                self._stem_welcome_start[stem_idx] = time.monotonic()

    def set_params(self, updates: Dict[str, float]) -> Dict[str, float]:
        """
        Thread-safe MediaPipe-ready parameter setter taking normalized [0.0 - 1.0] floats.
        Supports:
          Single mode keys:   lowpass, flutter, pan, sh_speed, varispeed, reverb, pitch, speed,
                              volume, res_lowpass, pingpong, openness
          Multiple mode keys: stem_1, stem_2, stem_3
        """
        with self._lock:
            active_strip_idx = (self.scene_id - 4) if (self.top_mode == "single" and self.scene_id >= 4) else -1
            for k, v in updates.items():
                clamped = max(0.0, min(1.0, float(v)))
                if k in self.params:
                    self.params[k] = clamped
                    if 0 <= active_strip_idx < len(self.stem_strips) and k in self.stem_strips[active_strip_idx].params:
                        self.stem_strips[active_strip_idx].params[k] = clamped
                elif k.startswith("stem_"):
                    try:
                        idx = int(k.split("_")[1]) - 1
                        if 0 <= idx < len(self.stem_levels):
                            self.stem_levels[idx] = clamped
                            self.stem_strips[idx].params["volume"] = clamped
                    except ValueError:
                        pass
            return dict(self.params)

    def update_openness(self, value: float, stem_idx: Optional[int] = None) -> float:
        """
        Cleanly decoupled Box-to-Big-Room controller (0.0 = small box, 0.5 = neutral, 1.0 = big hall).
        Optionally pass `stem_idx` (0, 1, 2) to target a specific Funky Stem in Multiple People mode.
        """
        clamped = max(0.0, min(1.0, float(value)))
        with self._lock:
            if stem_idx is not None and 0 <= stem_idx < len(self.stem_strips):
                self.stem_strips[stem_idx].params["openness"] = clamped
            else:
                self.params["openness"] = clamped
                if self.top_mode == "single" and 0 <= (self.scene_id - 4) < len(self.stem_strips):
                    self.stem_strips[self.scene_id - 4].params["openness"] = clamped
        return clamped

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
            if top_mode == "single" and 0 <= (scene_id - 4) < len(self.stem_strips):
                st = self.stem_strips[scene_id - 4]
                sm_vol = st._sm_volume
                res_cut = st.res_cutoff_hz
                sm_pp = st._sm_pingpong
                sm_open = st._sm_openness
                btr_lp = st.btr_lp_hz
                btr_wet = st.btr_wet_mix
                btr_w = st.btr_width
            else:
                sm_vol = self.params["volume"]
                res_cut = 8000.0
                sm_pp = 0.0
                sm_open = 0.50
                btr_lp = 12000.0
                btr_wet = 0.0
                btr_w = 1.0
            stem_lvls = [st.params["volume"] for st in self.stem_strips]
            stem_states = [st.state for st in self.stem_strips]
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
            "volume": sm_vol,
            "res_cutoff_hz": res_cut,
            "pingpong": sm_pp,
            "openness": sm_open,
            "btr_lp_hz": btr_lp,
            "btr_wet_mix": btr_wet,
            "btr_width": btr_w,
            "stem_levels": stem_lvls,
            "stem_states": stem_states,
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
                elif self.scene_id == 3:
                    # Scene 3 (Techno): Decoupled Pitch & Speed + Low-Pass + Reverb
                    chunk = self._read_phase_vocoder_chunk(frames)
                    stage = self._apply_lowpass(chunk, frames)
                    stage = self._apply_reverb(stage, frames)
                else:
                    # Scenes 4-6 (Funky Stems 1-3): Volume + Resonant LP + Ping-Pong Delay + Box-to-Big-Room
                    chunk = self._read_loop_chunk(frames)
                    s_idx = max(0, min(len(self.stem_strips) - 1, self.scene_id - 4))
                    stage = self.stem_strips[s_idx].process_block(chunk, frames)
                stage_out = np.clip(stage, -1.0, 1.0)
            else:
                # Multiple People: 3 synchronized Funky Stems, each with its own independent 4-effect strip
                pos = self._stems_playhead
                tot = self.stems_total_frames
                end_pos = pos + frames
                wrap = end_pos > tot
                self._stems_playhead = (end_pos % tot) if not wrap else (frames - (tot - pos))

                # Compute Welcome Volume Swell envelopes (and subtle spotlight duck on other stems)
                now_t = time.monotonic()
                welcome_envs = [0.0] * len(self.stems_data)
                max_w = 0.0
                for i in range(len(self.stems_data)):
                    age = now_t - self._stem_welcome_start[i]
                    if 0.0 <= age < 0.90:
                        env = (age / 0.16) if age < 0.16 else max(0.0, 1.0 - (age - 0.16) / 0.74) ** 1.5
                        welcome_envs[i] = env
                        if env > max_w:
                            max_w = env

                mix = np.zeros((frames, 2), dtype=np.float32)
                for i, stem_arr in enumerate(self.stems_data):
                    if not wrap:
                        ch = stem_arr[pos:end_pos]
                    else:
                        p1 = stem_arr[pos:]
                        ch = np.concatenate((p1, stem_arr[:frames - len(p1)]), axis=0)
                    w_env = welcome_envs[i]
                    duck = 1.0 if w_env > 0.005 else (1.0 - 0.22 * max_w)
                    processed = self.stem_strips[i].process_block(ch, frames, welcome_env=w_env, duck_scale=duck)
                    mix += processed
                    self._stem_peaks[i] = self.stem_strips[i].peak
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

def set_stem_params(stem_idx: int, updates: Dict[str, float]) -> Dict[str, float]:
    return get_engine().set_stem_params(stem_idx, updates)

def set_stem_state(stem_idx: int, state: str) -> None:
    get_engine().set_stem_state(stem_idx, state)

def trigger_stem_welcome(stem_idx: int) -> None:
    get_engine().trigger_stem_welcome(stem_idx)

def update_openness(value: float, stem_idx: Optional[int] = None) -> float:
    return get_engine().update_openness(value, stem_idx=stem_idx)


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
    if key == "volume":
        v = vis["volume"]
        return "MUTE" if v < 0.01 else f"{int(round(v * 100)):3d}%"
    if key == "res_lowpass":
        hz = vis["res_cutoff_hz"]
        return f"{hz:5.0f} Hz" if hz < 1000 else f"{hz / 1000.0:4.2f} kHz"
    if key == "pingpong":
        pp = vis["pingpong"]
        return "OFF" if pp < 0.03 else f"{int(round(pp * 100)):3d}%"
    if key == "openness":
        op = vis["openness"]
        if 0.46 <= op <= 0.54:
            return "NEUTRAL"
        if op < 0.46:
            return f"BOX {int(round((0.5 - op) * 200))}%"
        return f"HALL {int(round((op - 0.5) * 200))}%"
    return f"{int(round(vis['params'].get(key, 0.0) * 100))}%"


def _format_param_specs(key: str, vis: dict) -> str:
    """Detailed live specs shown under the Scene Title for whichever parameter box is selected."""
    if key == "volume":
        v = vis["volume"]
        return f"Volume: {int(round(v * 100)):3d}%   |   Gain: {v ** 1.2:.2f}x   |   Range: 0% (Mute) -> 100%"
    if key == "res_lowpass":
        hz = vis["res_cutoff_hz"]
        sm_lp = vis["params"].get("res_lowpass", 1.0)
        if sm_lp > 0.992:
            return "Resonant LP: OPEN (Bypassed)   |   Resonance: Q = 0.71   |   Range: 80 Hz – 8.0 kHz (log)"
        hz_s = f"{hz:4.0f} Hz" if hz < 1000 else f"{hz / 1000.0:.2f} kHz"
        engage = min(1.0, (0.992 - sm_lp) / 0.05)
        q_val = 0.71 + (7.0 - 0.71) * engage
        return f"Resonant LP: {hz_s}   |   Resonance: Q = {q_val:.2f} (Singing Peak)   |   Range: 80 Hz – 8.0 kHz (log)"
    if key == "pingpong":
        pp = vis["pingpong"]
        fb_pct = int(round(pp * 78))
        st = "OFF" if pp < 0.03 else f"ON ({int(round(pp * 100))}%)"
        return f"Ping-Pong Delay: {st}   |   Time: 240 ms (1/8 @ 125 BPM)   |   Feedback: {fb_pct:2d}%"
    if key == "openness":
        op_val = vis["openness"]
        lp_hz = vis["btr_lp_hz"]
        lp_str = "OPEN" if lp_hz >= 11900 else (f"{lp_hz:4.0f} Hz" if lp_hz < 1000 else f"{lp_hz / 1000.0:.2f} kHz")
        wet_pct = int(round(vis["btr_wet_mix"] * 100))
        w_pct = int(round(vis["btr_width"] * 100))
        return f"Openness: {op_val:.2f}   |   Box LPF: {lp_str}   |   Hall Wet: {wet_pct:2d}%   |   Stereo Width: {w_pct:3d}%"
    if key == "lowpass":
        hz = vis["cutoff_hz"]
        hz_s = f"{hz:4.0f} Hz" if hz < 1000 else f"{hz / 1000.0:.2f} kHz"
        return f"Low-Pass Cutoff: {hz_s}   |   4th-Order Butterworth   |   Range: 80 Hz – 8.0 kHz"
    if key == "flutter":
        hz = vis["flutter_hz"]
        st = "Smooth (OFF)" if hz < 0.1 else f"{hz:.1f} Hz"
        return f"Flutter Pulse: {st}   |   Amplitude Tremolo   |   Range: 1.5 – 15.0 Hz"
    if key == "pan":
        return f"Stereo Pan: {_format_param_readout('pan', vis)}   |   Equal-Power Left <-> Center <-> Right"
    if key == "sh_speed":
        hz = vis["sh_hz"]
        st = "OFF" if hz < 0.1 else f"{hz:.1f} Hz"
        return f"S&H Beeps: {st}   |   Pentatonic Sine Pings   |   Range: 2.0 – 22.0 Hz"
    if key == "varispeed":
        st = vis["varispeed_st"]
        ratio = 2.0 ** (st / 12.0)
        return f"Pitch & Speed: {st:+.1f} st ({ratio:.2f}x)   |   Linked Varispeed (-12 to +12 st)"
    if key == "reverb":
        rv = vis["reverb"]
        return f"Stereo Reverb: {int(round(rv * 100)):3d}%   |   6-Comb Damped Hall   |   Range: Dry -> 100%"
    if key == "pitch":
        st = vis["pitch_st"]
        return f"Pitch Only: {st:+.1f} st   |   Phase Vocoder (Tempo Locked)   |   Range: -12 to +12 st"
    if key == "speed":
        sp = vis["speed_ratio"]
        return f"Speed Only: {sp:.2f}x   |   Phase Vocoder (Pitch Locked)   |   Range: 0.50x – 2.00x"
    return f"{key}: {int(round(vis['params'].get(key, 0.0) * 100))}%"


def run_demo_ui():
    import pygame

    engine = start_audio()
    engine.set_scene(4)  # Start standalone test UI on Active Demo (Funky Stem 1)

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

    # Top Header Buttons: Idle & Reset
    btn_idle = pygame.Rect(width - 252, 17, 102, 34)
    btn_reset = pygame.Rect(width - 140, 17, 108, 34)

    # Left Scene Sidebar: ACTIVE (Funky Stems) on top, ARCHIVE (older scenes) below
    sidebar_x, sidebar_y, sidebar_w, sidebar_h = 20, 74, 212, height - 114
    active_scenes = [s for s in SCENES if "stem_index" in s]
    legacy_scenes = [s for s in SCENES if "stem_index" not in s]
    sidebar_items: List[Tuple[Dict[str, Any], pygame.Rect, bool]] = []
    for idx, sc_cfg in enumerate(active_scenes):
        sidebar_items.append((sc_cfg, pygame.Rect(sidebar_x + 12, sidebar_y + 38 + idx * 46, sidebar_w - 24, 38), True))
    legacy_header_y = sidebar_y + 38 + len(active_scenes) * 46 + 18
    for idx, sc_cfg in enumerate(legacy_scenes):
        sidebar_items.append((sc_cfg, pygame.Rect(sidebar_x + 12, legacy_header_y + 24 + idx * 44, sidebar_w - 24, 36), False))

    smooth_bands = np.zeros(engine.NUM_BANDS, dtype=np.float32)
    smooth_stem_peaks = [0.0] * len(engine.stems_data)
    active_drag_idx: Optional[int] = None
    selected_param_idx: int = 0
    fader_rects: List[pygame.Rect] = []
    strip_rects: List[pygame.Rect] = []

    def _apply_fader(idx: int, my: int):
        if idx < 0 or idx >= len(fader_rects):
            return
        fr = fader_rects[idx]
        rel = max(0.0, min(1.0, 1.0 - ((my - fr.top) / float(fr.height))))
        cfg = next(s for s in SCENES if s["id"] == engine.scene_id)
        key = cfg["params"][idx]["key"]
        if key == "openness":
            engine.update_openness(rel)
        else:
            engine.set_params({key: rel})

    def _toggle_idle():
        if engine.scene_id >= 4:
            idx = engine.scene_id - 4
            cur = engine.stem_strips[idx].state
            engine.set_stem_state(idx, "active" if cur == "idle" else "idle")

    running = True
    try:
        while running:
            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    running = False
                elif event.type == pygame.KEYDOWN:
                    if event.key == pygame.K_ESCAPE:
                        running = False
                    elif event.key == pygame.K_r:
                        engine.reset_current_params()
                    elif event.key == pygame.K_i:
                        _toggle_idle()
                    elif event.key == pygame.K_SPACE:
                        next_sc = (engine.scene_id % len(SCENES)) + 1
                        engine.set_scene(next_sc)
                        active_drag_idx = None
                        selected_param_idx = 0
                    elif event.key in (pygame.K_1, pygame.K_2, pygame.K_3, pygame.K_4, pygame.K_5, pygame.K_6):
                        engine.set_scene(event.key - pygame.K_0)
                        active_drag_idx = None
                        selected_param_idx = 0
                elif event.type == pygame.MOUSEBUTTONUP and event.button == 1:
                    active_drag_idx = None
                elif event.type == pygame.MOUSEMOTION and active_drag_idx is not None:
                    _apply_fader(active_drag_idx, event.pos[1])
                elif event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
                    m_pos = event.pos
                    if btn_reset.collidepoint(m_pos):
                        engine.reset_current_params()
                    elif btn_idle.collidepoint(m_pos) and engine.scene_id >= 4:
                        _toggle_idle()
                    else:
                        handled = False
                        for sc_cfg, s_rect, _ in sidebar_items:
                            if s_rect.collidepoint(m_pos):
                                engine.set_scene(sc_cfg["id"])
                                active_drag_idx = None
                                selected_param_idx = 0
                                handled = True
                                break
                        if not handled:
                            for i, fr in enumerate(fader_rects):
                                if fr.inflate(32, 16).collidepoint(m_pos):
                                    active_drag_idx = i
                                    selected_param_idx = i
                                    _apply_fader(i, m_pos[1])
                                    handled = True
                                    break
                        if not handled:
                            for i, sr in enumerate(strip_rects):
                                if sr.collidepoint(m_pos):
                                    selected_param_idx = i
                                    break
                elif event.type == pygame.MOUSEWHEEL:
                    m_pos = pygame.mouse.get_pos()
                    vis_now = engine.get_visual_data()
                    for i, sr in enumerate(strip_rects):
                        if sr.collidepoint(m_pos):
                            selected_param_idx = i
                            cfg = next(s for s in SCENES if s["id"] == engine.scene_id)
                            key = cfg["params"][i]["key"]
                            cur_v = vis_now["params"][key]
                            if key == "openness":
                                engine.update_openness(cur_v + event.y * 0.05)
                            else:
                                engine.set_params({key: cur_v + event.y * 0.05})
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
            screen.blit(small_font.render("Audio Engine Test UI", True, COLOR_TEXT_SECONDARY), (36, 36))

            # Idle Button (shown on Funky Stem tabs)
            if vis["scene_id"] >= 4:
                is_idle_on = vis["stem_states"][vis["scene_id"] - 4] == "idle"
                i_hov = btn_idle.collidepoint(m_pos)
                pygame.draw.rect(screen, (52, 42, 18) if is_idle_on else ((32, 40, 58) if i_hov else COLOR_PANEL_INNER), btn_idle, border_radius=6)
                pygame.draw.rect(screen, COLOR_GOLD if is_idle_on else COLOR_BORDER, btn_idle, width=2 if is_idle_on else 1, border_radius=6)
                i_txt = small_font.render("Idle: ON" if is_idle_on else "Idle (I)", True, COLOR_GOLD if is_idle_on else (COLOR_TEXT_PRIMARY if i_hov else COLOR_TEXT_SECONDARY))
                screen.blit(i_txt, (btn_idle.centerx - i_txt.get_width() // 2, btn_idle.centery - i_txt.get_height() // 2))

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
                # --- Minimal Left Sidebar: ACTIVE (Funky Stems) + ARCHIVE ---
                pygame.draw.rect(screen, COLOR_PANEL, (sidebar_x, sidebar_y, sidebar_w, sidebar_h), border_radius=8)
                pygame.draw.rect(screen, COLOR_BORDER, (sidebar_x, sidebar_y, sidebar_w, sidebar_h), width=1, border_radius=8)

                screen.blit(mini_font.render("ACTIVE", True, COLOR_GREEN), (sidebar_x + 16, sidebar_y + 16))
                pygame.draw.line(screen, COLOR_BORDER, (sidebar_x + 14, legacy_header_y - 4), (sidebar_x + sidebar_w - 14, legacy_header_y - 4), 1)
                screen.blit(mini_font.render("ARCHIVE", True, COLOR_TEXT_MUTED), (sidebar_x + 16, legacy_header_y + 6))

                for sc_cfg, sr, is_active_demo in sidebar_items:
                    is_sel = (vis["scene_id"] == sc_cfg["id"])
                    is_hov = sr.collidepoint(m_pos)
                    sel_col = COLOR_GREEN if is_active_demo else COLOR_CYAN
                    sel_bg = (20, 52, 44) if is_active_demo else (20, 44, 64)
                    idle_bg = COLOR_PANEL_INNER if is_active_demo else (15, 19, 30)
                    pygame.draw.rect(screen, sel_bg if is_sel else ((26, 34, 50) if is_hov else idle_bg), sr, border_radius=6)
                    if is_sel:
                        pygame.draw.rect(screen, sel_col, sr, width=1, border_radius=6)
                    dot_col = sel_col if is_sel else (COLOR_GREEN if is_active_demo else (55, 65, 85))
                    pygame.draw.circle(screen, dot_col, (sr.x + 14, sr.centery), 3)
                    title_col = sel_col if is_sel else (COLOR_TEXT_PRIMARY if is_active_demo else COLOR_TEXT_SECONDARY)
                    lbl = card_font.render(sc_cfg["name"], True, title_col)
                    screen.blit(lbl, (sr.x + 26, sr.centery - lbl.get_height() // 2))

                # Mini live spectrum at bottom of sidebar
                sp_x, sp_y, sp_w, sp_h = sidebar_x + 14, sidebar_y + sidebar_h - 106, sidebar_w - 28, 92
                pygame.draw.rect(screen, COLOR_PANEL_INNER, (sp_x, sp_y, sp_w, sp_h), border_radius=6)
                pygame.draw.rect(screen, COLOR_BORDER, (sp_x, sp_y, sp_w, sp_h), width=1, border_radius=6)
                nb = len(smooth_bands)
                bw = (sp_w - 10) / float(nb)
                spec_col = COLOR_GREEN if "stem_index" in next(s for s in SCENES if s["id"] == vis["scene_id"]) else COLOR_CYAN
                for bi in range(nb):
                    bh = int(math.sqrt(min(1.0, smooth_bands[bi] / 0.008)) * (sp_h - 10))
                    if bh > 1:
                        bx = int(sp_x + 5 + bi * bw)
                        pygame.draw.rect(screen, spec_col, (bx, sp_y + sp_h - 5 - bh, max(2, int(bw) - 1), bh), border_radius=1)

                # --- Right Main Area: Clean Header + 4 Vertical Faders ---
                active_cfg = next(s for s in SCENES if s["id"] == vis["scene_id"])
                main_x = sidebar_x + sidebar_w + 16
                main_w = width - main_x - 20
                main_y = sidebar_y
                main_h = sidebar_h

                sel_idx = max(0, min(len(active_cfg["params"]) - 1, selected_param_idx))
                sel_param = active_cfg["params"][sel_idx]
                banner_h = 64
                pygame.draw.rect(screen, COLOR_PANEL, (main_x, main_y, main_w, banner_h), border_radius=8)
                pygame.draw.rect(screen, COLOR_BORDER, (main_x, main_y, main_w, banner_h), width=1, border_radius=8)
                screen.blit(title_font.render(active_cfg["name"], True, COLOR_TEXT_PRIMARY), (main_x + 18, main_y + 10))
                spec_str = _format_param_specs(sel_param["key"], vis)
                screen.blit(mini_font.render(spec_str, True, sel_param["color"]), (main_x + 18, main_y + 38))

                # 4 Fader Channel Strips
                f_area_y = main_y + banner_h + 14
                f_area_h = main_h - banner_h - 14
                gap = 14
                sw = (main_w - gap * 3) // 4

                for i, p_cfg in enumerate(active_cfg["params"]):
                    sx = main_x + i * (sw + gap)
                    sr = pygame.Rect(sx, f_area_y, sw, f_area_h)
                    fr = pygame.Rect(sx + sw // 2 - 13, f_area_y + 54, 26, f_area_h - 116)
                    strip_rects.append(sr)
                    fader_rects.append(fr)

                    key = p_cfg["key"]
                    accent = p_cfg["color"]
                    val = vis["params"][key]

                    pygame.draw.rect(screen, COLOR_PANEL, sr, border_radius=10)
                    is_selected_box = (active_drag_idx == i) or (sel_idx == i)
                    pygame.draw.rect(screen, accent if is_selected_box else COLOR_BORDER, sr, width=2 if is_selected_box else 1, border_radius=10)

                    lbl_s = card_font.render(p_cfg["label"], True, accent)
                    screen.blit(lbl_s, (sr.centerx - lbl_s.get_width() // 2, sr.y + 18))

                    # Track
                    track = pygame.Rect(fr.centerx - 4, fr.top, 8, fr.height)
                    pygame.draw.rect(screen, COLOR_PANEL_INNER, track, border_radius=4)
                    pygame.draw.rect(screen, COLOR_BORDER, track, width=1, border_radius=4)
                    for frac in (0.0, 0.25, 0.5, 0.75, 1.0):
                        ty = fr.bottom - int(frac * fr.height)
                        pygame.draw.line(screen, COLOR_BORDER, (fr.left - 12, ty), (fr.left - 3, ty), 1)
                        pygame.draw.line(screen, COLOR_BORDER, (fr.right + 3, ty), (fr.right + 12, ty), 1)

                    # Fill (from center for bipolar params, from bottom for unipolar)
                    is_bipolar = key in ("pan", "varispeed", "pitch", "speed", "openness")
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

            # Footer
            foot_txt = "Drag faders or scroll wheel  |  Click box for specs  |  I: Idle  |  R: Reset  |  Esc: Quit"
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

        # Scenes 4-6: Funky Stems 1-3 (volume, res_lowpass, pingpong, Box-to-Big-Room openness)
        for ws_id in (4, 5, 6):
            eng.set_scene(ws_id)
            eng._playhead = eng.total_frames // 2
            eng.set_params({"volume": 0.9, "res_lowpass": 0.6, "pingpong": 0.5})
            eng.update_openness(0.0)
            for _ in range(15):
                eng._audio_callback(out, frames, None, None)
            assert not np.isnan(out).any() and float(np.max(np.abs(out))) > 0.001
            eng.update_openness(1.0)
            for _ in range(15):
                eng._audio_callback(out, frames, None, None)
            assert not np.isnan(out).any() and float(np.max(np.abs(out))) > 0.001
            print(f"  Scene {ws_id} (Funky Stem {ws_id - 3}: volume, res_lowpass, pingpong, Box->Big Room) -> OK")

        # Multiple People: 3 synced Funky Stems with independent 4-effect strips
        eng.set_top_mode("multiple")
        eng._stems_playhead = eng.stems_total_frames // 2
        eng.set_stem_params(0, {"volume": 1.0, "res_lowpass": 0.4, "pingpong": 0.5, "openness": 0.1})
        eng.set_stem_params(1, {"volume": 0.8, "res_lowpass": 0.8, "pingpong": 0.0, "openness": 0.5})
        eng.set_stem_params(2, {"volume": 0.7, "res_lowpass": 1.0, "pingpong": 0.6, "openness": 0.95})
        for _ in range(15):
            eng._audio_callback(out, frames, None, None)
        assert not np.isnan(out).any() and float(np.max(np.abs(out))) > 0.005
        print("  Multiple People (3 synced Funky Stems x 4 independent FX strips) -> OK")

        print("[Verification PASSED] All Single & Multiple People demo modes verified cleanly!")
        return

    run_demo_ui()


if __name__ == "__main__":
    main()
