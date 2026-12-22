"""
Sound Mapper: Movement -> Sound Parameter Configuration
=======================================================

This is the ONLY file you need to edit to change which body movement
controls which sound parameter, or to tweak ranges, gates, and curves.

Data Contract
-------------
- Tracking side passes normalized floats in [0.0, 1.0]:
    * Single person: a dict of movement features, e.g.:
        {
            "norm_x":        0.5,  # left (0.0) -> right (1.0)
            "distance":      0.3,  # close (0.0) -> far (1.0)
            "body_height":   0.5,  # crouched (0.0) -> standing/jumping high (1.0)
            "hand_distance": 0.4,  # hands together (0.0) -> wide apart (1.0)
            "wrist_height":  0.5,  # hands low (0.0) -> hands high (1.0)
            "arm_span":      0.5,  # arms closed (0.0) -> arms wide open (1.0)
            "speed":         0.0,  # still (0.0) -> fast movement (1.0)
            "sharpness":     0.0,  # smooth (0.0) -> sharp/percussive burst (1.0)
            "hip_bounce":    0.0,  # steady (0.0) -> strong vertical bounce (1.0)
        }
    * Multiple people: a list of per-person dicts (up to 3 people), each with
      at least {"wrist_height": 0.0..1.0}.

- Audio side (`audio_engine.DemoSoundEngine`) receives normalized floats in [0.0, 1.0]:
    * ACTIVE DEMO — Funky Stems (3 synced stems: index 0, 1, 2):
        - Per-stem 4 effects via `engine.set_stem_params(stem_idx, {...})`:
            1. `volume`      : 0.0 (mute) -> 1.0 (full)
            2. `res_lowpass` : 0.0 (80 Hz) -> 1.0 (8 kHz open; bold Q=7.0 resonance below 99%)
            3. `pingpong`    : 0.0 (OFF) -> 1.0 (fixed 240 ms double-time @ 125 BPM; fader = feedback 0.00-0.78)
            4. `openness`    : 0.0 (Small Box / Mono / Boxy EQ) <-> 0.50 (Neutral untouched) <-> 1.0 (Big Hall / Wide)
        - Per-stem presence state via `engine.set_stem_state(stem_idx, state)`:
            * `"active"` : stem follows its 4 live parameters above
            * `"idle"` / `"empty"` : audio_engine smoothly blends into soft breathing glow (260-370 Hz, ~24% vol)
        - New-player arrival event via `engine.trigger_stem_welcome(stem_idx)`:
            * Clean ~0.9s Welcome Volume Swell on that stem (+ subtle 22% spotlight duck on the other 2 stems)

    * ARCHIVE (Legacy Single-Person Scenes 1-3 via `engine.set_params({...})`):
        - Scene 1 (DreamyDrone):   lowpass, flutter, pan, sh_speed
        - Scene 2 (DarkCinematic): lowpass, flutter, pan, varispeed
        - Scene 3 (Techno):        lowpass, reverb, pitch, speed
"""

import time
from typing import Any, Dict, List, Optional, Sequence, Union


# ==============================================================================
# EDITABLE MAPPING CONFIGURATION
# ==============================================================================
#
# Each entry maps a sound parameter key to a rule dict:
#   "source":  name of the tracking feature (string)
#   "in_min":  input value that maps to 0.0 (default 0.0)
#   "in_max":  input value that maps to 1.0 (default 1.0)
#   "gate":    optional threshold; inputs below this output 0.0 (default None)
#   "invert":  flip output to (1.0 - value) if True (default False)
#   "curve":   power curve exponent (1.0 = linear, >1 = softer start, <1 = faster start)
#   "default": fallback sound value if the tracking feature is missing
#
# Available movement sources:
#   "norm_x", "distance", "body_height", "hand_distance", "wrist_height",
#   "arm_span", "arm_raise", "leg_raise", "speed", "sharpness", "hip_bounce"

SCENE_ID_TO_NAME: Dict[int, str] = {
    1: "DreamyDrone",
    2: "DarkCinematic",
    3: "Techno",
}

SINGLE_MAPPINGS: Dict[str, Dict[str, Dict[str, Any]]] = {
    "DreamyDrone": {
        # Arms tucked in -> muffled; arms stretched out or up -> wide open
        "lowpass": {
            "source": "arm_span",
            "in_min": 0.15,
            "in_max": 0.80,
            "out_min": 0.30,
            "default": 1.0,
        },
        # Still -> smooth drone (0.0); faster movement -> pulsing flutter (1.0)
        "flutter": {
            "source": "speed",
            "in_min": 0.05,
            "in_max": 0.85,
            "default": 0.0,
        },
        # Horizontal position in frame -> stereo pan L <-> R
        "pan": {
            "source": "norm_x",
            "default": 0.5,
        },
        # Lift a leg -> beeps (higher leg = faster)
        "sh_speed": {
            "source": "leg_raise",
            "gate": 0.25,
            "default": 0.0,
        },
    },

    "DarkCinematic": {
        # Arms tucked in -> muffled; arms stretched out or up -> wide open
        "lowpass": {
            "source": "arm_span",
            "in_min": 0.15,
            "in_max": 0.80,
            "out_min": 0.30,
            "default": 1.0,
        },
        # Lift a leg -> pulsing flutter
        "flutter": {
            "source": "leg_raise",
            "default": 0.0,
        },
        # Horizontal position in frame -> stereo pan L <-> R
        "pan": {
            "source": "norm_x",
            "default": 0.5,
        },
        # Idle-relative wrist height -> linked pitch & speed (idle = 0.5 normal)
        "varispeed": {
            "source": "wrist_height_rel",
            "default": 0.5,
        },
    },

    "Techno": {
        # Arms closed -> muffled (0.0); arms wide -> open (1.0)
        "lowpass": {
            "source": "arm_span",
            "default": 1.0,
        },
        # Lift a leg -> big reverb
        "reverb": {
            "source": "leg_raise",
            "default": 0.0,
        },
        # Belly/90-deg-elbow relative wrist height -> pitch only (0.5 = original)
        "pitch": {
            "source": "wrist_height_rel",
            "default": 0.5,
        },
        # Belly/90-deg-elbow relative wrist height -> speed only (belly = 0.5 = 1.0x, lower = slower, higher = faster)
        "speed": {
            "source": "wrist_height_rel",
            "default": 0.5,
        },
    },
}

# ==============================================================================
# ACTIVE DEMO — FUNKY STEMS (3 Synced Stems x 4 Effects + Idle & Welcome States)
# ==============================================================================
# Ready-to-wire layout of all audio parts exposed by `audio_engine.py`.
# Replace `"source"` with whichever pose_tracker.py feature you choose for each effect!
#
# Audio engine hooks to call per stem (stem_idx = 0, 1, 2):
#   - engine.set_stem_params(stem_idx, {"volume", "res_lowpass", "pingpong", "openness"})
#   - engine.set_stem_state(stem_idx, "active" | "idle")
#   - engine.trigger_stem_welcome(stem_idx)   # when a new person enters that zone

FUNKY_STEM_AUDIO_PARTS: Dict[str, Any] = {
    "num_stems": 3,
    "zone_mode": "FIXED",        # "FIXED" or "DYNAMIC" (tethered multi-person zones)
    # Idle state ("idle" vs "active") is supplied by tracking -> engine.set_stem_state(stem_idx, state)
    "per_stem_params": {
        # Raise either arm -> louder
        "volume":      {"source": "arm_raise",   "out_min": 0.35, "default": 0.6},
        # Spread arms -> brighter
        "res_lowpass": {"source": "arm_span",    "in_min": 0.15, "in_max": 0.80,
                        "out_min": 0.40, "default": 1.0},
        # Lift a leg -> echo
        "pingpong":    {"source": "leg_raise",   "out_max": 0.85, "default": 0.0},
        # Crouch -> small boxy room; jump / rise -> big hall
        "openness":    {"source": "body_height", "default": 0.5},
    },
}

# Legacy Multiple People Mode (simple volume-only fallback currently used by gesture_of_sound.py):
MULTIPLE_MAPPING: Dict[str, Any] = {
    "num_stems": 3,
    "source": "wrist_height",
    "in_min": 0.10,
    "in_max": 0.90,
    "absent_value": 0.0,  # mute stem when that person is not detected
}


PRESENCE_HOLD_S = 1.0  # ride out short tracking dropouts
ZONE_MARGIN = 0.04     # how far past a zone line you step before switching


# ==============================================================================
# MAPPING ENGINE
# ==============================================================================

def _clamp01(value: float) -> float:
    return max(0.0, min(1.0, float(value)))


def _shape_value(raw: float, rule: Dict[str, Any]) -> float:
    """Apply gate, range remap, inversion, and curve to a single normalized input."""
    val = _clamp01(raw)

    gate = rule.get("gate")
    if gate is not None:
        gate_f = float(gate)
        if val < gate_f:
            return 0.0
        in_min = gate_f
    else:
        in_min = float(rule.get("in_min", 0.0))

    in_max = float(rule.get("in_max", 1.0))
    if in_max > in_min:
        val = (val - in_min) / (in_max - in_min)
    val = _clamp01(val)

    if rule.get("invert", False):
        val = 1.0 - val

    curve = float(rule.get("curve", 1.0))
    if curve != 1.0:
        val = val ** curve

    out_min = float(rule.get("out_min", 0.0))
    out_max = float(rule.get("out_max", 1.0))
    if out_min != 0.0 or out_max != 1.0:
        val = out_min + val * (out_max - out_min)

    return _clamp01(val)


class SoundMapper:
    """Translates normalized tracking features into DemoSoundEngine parameters."""

    def __init__(
        self,
        single_mappings: Optional[Dict[str, Dict[str, Dict[str, Any]]]] = None,
        multiple_mapping: Optional[Dict[str, Any]] = None,
    ):
        self.single_mappings = single_mappings if single_mappings is not None else SINGLE_MAPPINGS
        self.multiple_mapping = multiple_mapping if multiple_mapping is not None else MULTIPLE_MAPPING
        self._last_seen: List[Optional[float]] = [None, None, None]
        self._prev_zones: List[Any] = []  # (x, zone) of each person last frame

    def _resolve_scene_name(self, scene: Union[int, str]) -> str:
        if isinstance(scene, int):
            if scene not in SCENE_ID_TO_NAME:
                raise KeyError(f"Unknown scene id: {scene}")
            return SCENE_ID_TO_NAME[scene]
        if scene not in self.single_mappings:
            raise KeyError(f"Unknown scene name: {scene}")
        return scene

    def map_single(
        self,
        scene: Union[int, str],
        features: Optional[Dict[str, float]],
    ) -> Dict[str, float]:
        """Map one person's movement features to the 4 sound params of `scene`."""
        scene_name = self._resolve_scene_name(scene)
        rules = self.single_mappings[scene_name]
        out: Dict[str, float] = {}

        for param_key, rule in rules.items():
            default_val = float(rule.get("default", 0.5))
            if not rule.get("enabled", True):
                out[param_key] = default_val
            elif not features or rule["source"] not in features or features[rule["source"]] is None:
                out[param_key] = default_val
            else:
                out[param_key] = _shape_value(features[rule["source"]], rule)

        return out

    def map_multiple(
        self,
        people_features: Optional[Sequence[Optional[Dict[str, float]]]],
    ) -> Dict[str, float]:
        """Map up to N people's wrist heights to stem_1..stem_N volume levels."""
        cfg = self.multiple_mapping
        num_stems = int(cfg.get("num_stems", 3))
        source = cfg["source"]
        absent = float(cfg.get("absent_value", 0.0))
        people = list(people_features) if people_features is not None else []

        out: Dict[str, float] = {}
        for i in range(num_stems):
            key = f"stem_{i + 1}"
            if i < len(people) and people[i] and source in people[i] and people[i][source] is not None:
                out[key] = _shape_value(people[i][source], cfg)
            else:
                out[key] = absent
        return out

    def _assign_zones(self, people: List[Dict[str, float]]) -> List[List[Dict[str, float]]]:
        """Group people by screen third. Sets feats["stem"] to 0, 1 or 2."""
        zones: List[List[Dict[str, float]]] = [[], [], []]
        current = []
        for i, feats in enumerate(people[:3]):
            x = feats.get("zone_x", (i + 0.5) / 3)
            zone = min(2, max(0, int(x * 3)))
            if self._prev_zones:
                px, pz = min(self._prev_zones, key=lambda p: abs(p[0] - x))
                # Stay in the old zone while hovering near its edge
                if abs(px - x) < 0.15 and pz / 3 - ZONE_MARGIN <= x <= (pz + 1) / 3 + ZONE_MARGIN:
                    zone = pz
            feats["stem"] = zone
            zones[zone].append(feats)
            current.append((x, zone))
        self._prev_zones = current
        return zones

    def apply_stems(
        self,
        engine: Any,
        people_features: Optional[Sequence[Optional[Dict[str, float]]]],
    ) -> Dict[str, float]:
        """Each screen zone plays one stem, controlled by whoever stands in it."""
        zones = self._assign_zones([p for p in (people_features or []) if p])
        rules = FUNKY_STEM_AUDIO_PARTS["per_stem_params"]
        now = time.monotonic()
        volumes: Dict[str, float] = {}
        for i in range(3):
            seen = self._last_seen[i]
            recently = seen is not None and now - seen < PRESENCE_HOLD_S
            volumes[f"stem_{i + 1}"] = 0.0
            if zones[i]:
                each = [
                    {key: _shape_value(f[r["source"]], r) if r["source"] in f else r["default"]
                     for key, r in rules.items()}
                    for f in zones[i]
                ]
                # Sharing a zone: the strongest movement wins for each effect
                params = {key: max(p[key] for p in each) for key in rules}
                params["openness"] = max((p["openness"] for p in each), key=lambda v: abs(v - 0.5))
                if not recently:
                    engine.trigger_stem_welcome(i)
                self._last_seen[i] = now
                engine.set_stem_state(i, "active")
                engine.set_stem_params(i, params)
                volumes[f"stem_{i + 1}"] = params["volume"]
            elif not recently:
                engine.set_stem_state(i, "idle")
        return volumes

    def apply_to_engine(
        self,
        engine: Any,
        features: Optional[Dict[str, float]] = None,
        people_features: Optional[Sequence[Optional[Dict[str, float]]]] = None,
    ) -> Dict[str, float]:
        """Compute mapped parameters for the engine's current mode and apply them."""
        if getattr(engine, "top_mode", "single") == "multiple":
            return self.apply_stems(engine, people_features)
        else:
            scene_id = getattr(engine, "scene_id", 1)
            mapped = self.map_single(scene_id, features)
        engine.set_params(mapped)
        return mapped


# ==============================================================================
# SELF-TEST (run `python mapper.py` to verify all mappings without a camera)
# ==============================================================================

if __name__ == "__main__":
    mapper = SoundMapper()

    # 1. DreamyDrone: relaxed stance (hand_distance=0.40, smooth sharpness=0.20)
    dd_relaxed = mapper.map_single("DreamyDrone", {
        "arm_span": 0.90, "speed": 0.0, "norm_x": 0.5, "sharpness": 0.20,
    })
    assert dd_relaxed["lowpass"] == 1.0, f"Expected open lowpass, got {dd_relaxed}"
    assert dd_relaxed["sh_speed"] == 0.0, f"Expected gated S&H=0, got {dd_relaxed}"

    # DreamyDrone: hands close together + sharp burst
    dd_active = mapper.map_single(1, {
        "arm_span": 0.15, "speed": 0.85, "norm_x": 0.2, "sharpness": 0.85,
    })
    assert abs(dd_active["lowpass"] - 0.3) < 1e-6
    assert dd_active["flutter"] == 1.0
    assert dd_active["sh_speed"] == 0.0

    # 2. DarkCinematic
    dc = mapper.map_single(2, {
        "arm_span": 0.475, "speed": 0.45, "norm_x": 0.8, "wrist_height_rel": 0.25,
    })
    assert 0.6 < dc["lowpass"] < 0.7
    assert dc["varispeed"] == 0.25

    # 3. Techno (belly wrist_height_rel=0.5 -> 0.5 neutral pitch & 1.0x speed)
    tech_idle = mapper.map_single(3, {
        "arm_span": 0.7, "leg_raise": 0.6, "wrist_height_rel": 0.5,
    })
    assert tech_idle == {"lowpass": 0.7, "reverb": 0.6, "pitch": 0.5, "speed": 0.5}
    tech = mapper.map_single(3, {
        "arm_span": 0.7, "leg_raise": 0.6, "wrist_height_rel": 0.8,
    })
    assert tech == {"lowpass": 0.7, "reverb": 0.6, "pitch": 0.8, "speed": 0.8}

    # 4. Multiple People (2 people detected, 3rd absent -> stem_3 muted)
    multi = mapper.map_multiple([
        {"wrist_height": 0.90},
        {"wrist_height": 0.50},
    ])
    assert multi["stem_1"] == 1.0
    assert abs(multi["stem_2"] - 0.5) < 1e-6
    assert multi["stem_3"] == 0.0

    print("mapper.py self-test PASSED:")
    print("  DreamyDrone (relaxed):", dd_relaxed)
    print("  DreamyDrone (active): ", dd_active)
    print("  DarkCinematic:        ", dc)
    print("  Techno:               ", tech)
    print("  Multiple People:      ", multi)