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

- Audio side (`DemoSoundEngine.set_params`) receives normalized floats in [0.0, 1.0]:
    * Scene 1 (DreamyDrone):   lowpass, flutter, pan, sh_speed
    * Scene 2 (DarkCinematic): lowpass, flutter, pan, varispeed
    * Scene 3 (Techno):        lowpass, reverb, pitch, speed
    * Multiple People:         stem_1, stem_2, stem_3
"""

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
#   "arm_span", "speed", "sharpness", "hip_bounce"

SCENE_ID_TO_NAME: Dict[int, str] = {
    1: "DreamyDrone",
    2: "DarkCinematic",
    3: "Techno",
}

SINGLE_MAPPINGS: Dict[str, Dict[str, Dict[str, Any]]] = {
    "DreamyDrone": {
        # Hands close together -> muffled (0.0); normal relaxed distance -> wide open (1.0)
        "lowpass": {
            "source": "hand_distance",
            "in_min": 0.05,
            "in_max": 0.35,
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
        # Sharp bursts only: currently disabled (set "enabled": True to re-enable)
        "sh_speed": {
            "source": "sharpness",
            "gate": 0.45,
            "in_max": 1.0,
            "default": 0.0,
            "enabled": False,
        },
    },

    "DarkCinematic": {
        # Hands close together -> muffled (0.0); normal relaxed distance -> wide open (1.0)
        "lowpass": {
            "source": "hand_distance",
            "in_min": 0.05,
            "in_max": 0.35,
            "default": 1.0,
        },
        # Still -> smooth (0.0); faster movement -> pulsing flutter (1.0)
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
        # Close to camera -> dry (0.0); far back -> big reverb (1.0)
        "reverb": {
            "source": "distance",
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

# Multiple People Mode (Stems_WaterSigns):
# Person 1, 2, 3 each act as a direct volume fader via wrist height (down = 0.0, up = 1.0).
MULTIPLE_MAPPING: Dict[str, Any] = {
    "num_stems": 3,
    "source": "wrist_height",
    "in_min": 0.10,
    "in_max": 0.90,
    "absent_value": 0.0,  # mute stem when that person is not detected
}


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

    def apply_to_engine(
        self,
        engine: Any,
        features: Optional[Dict[str, float]] = None,
        people_features: Optional[Sequence[Optional[Dict[str, float]]]] = None,
    ) -> Dict[str, float]:
        """Compute mapped parameters for the engine's current mode and apply them."""
        if getattr(engine, "top_mode", "single") == "multiple":
            mapped = self.map_multiple(people_features)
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
        "hand_distance": 0.40, "speed": 0.0, "norm_x": 0.5, "sharpness": 0.20,
    })
    assert dd_relaxed["lowpass"] == 1.0, f"Expected open lowpass, got {dd_relaxed}"
    assert dd_relaxed["sh_speed"] == 0.0, f"Expected gated S&H=0, got {dd_relaxed}"

    # DreamyDrone: hands close together + sharp burst
    dd_active = mapper.map_single(1, {
        "hand_distance": 0.05, "speed": 0.85, "norm_x": 0.2, "sharpness": 0.85,
    })
    assert dd_active["lowpass"] == 0.0
    assert dd_active["flutter"] == 1.0
    assert dd_active["sh_speed"] == 0.0

    # 2. DarkCinematic
    dc = mapper.map_single(2, {
        "hand_distance": 0.20, "speed": 0.45, "norm_x": 0.8, "wrist_height_rel": 0.25,
    })
    assert 0.4 < dc["lowpass"] < 0.6
    assert dc["varispeed"] == 0.25

    # 3. Techno (belly wrist_height_rel=0.5 -> 0.5 neutral pitch & 1.0x speed)
    tech_idle = mapper.map_single(3, {
        "arm_span": 0.7, "distance": 0.6, "wrist_height_rel": 0.5,
    })
    assert tech_idle == {"lowpass": 0.7, "reverb": 0.6, "pitch": 0.5, "speed": 0.5}
    tech = mapper.map_single(3, {
        "arm_span": 0.7, "distance": 0.6, "wrist_height_rel": 0.8,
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
