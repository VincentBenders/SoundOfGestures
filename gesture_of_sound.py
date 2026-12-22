"""
Gesture of Sound — Camera-Controlled Soundscape
===============================================

Connects the three decoupled layers:
  1. pose_tracker.py             -> Webcam + MediaPipe Pose -> 9 normalized features (up to 3 people)
  2. bridge.py                   -> Editable movement -> sound rules (ONLY file to edit for mappings)
  3. audio_engine.py             -> DemoSoundEngine (Single-Person scenes + Multiple People 3 stems)

Keys:
  [1-3] pick scene   [4] multiple people   [M] next   [V] mute
  [S] skeleton       [Q]/Esc quit
"""

import argparse
from typing import Any, Dict, Optional, Sequence

import cv2
import numpy as np

from bridge import SCENE_ID_TO_NAME, SoundMapper
from pose_tracker import (
    MIN_VISIBILITY,
    POSE_CONNECTIONS,
    MultiPersonTracker,
    PoseFeatureExtractor,
    _make_synthetic_pose,
)
from audio_engine import DemoSoundEngine


SCENE_CONTROLS = {
    1: ("DreamyDrone", "arms: lowpass  leg: beeps  speed: flutter"),
    2: ("DarkCinematic", "arms: lowpass  leg: flutter  hands: varispeed"),
    3: ("Techno", "arms: lowpass  leg: reverb  hands: pitch/speed"),
}


# ==============================================================================
# DRAWING (Original gesture_of_sound.py UI style)
# ==============================================================================

def _text(frame, msg, pos, scale, color, thick=2):
    cv2.putText(frame, msg, pos, cv2.FONT_HERSHEY_SIMPLEX, scale, color, thick)


def draw_skeleton(frame, landmarks) -> None:
    if landmarks is None:
        return
    h, w = frame.shape[:2]
    pts = {
        i: (int((1.0 - lm.x) * w), int(lm.y * h))
        for i, lm in enumerate(landmarks)
        if i >= 11 and (lm.visibility is None or lm.visibility >= MIN_VISIBILITY)
    }
    for c in POSE_CONNECTIONS:
        if c.start in pts and c.end in pts:
            cv2.line(frame, pts[c.start], pts[c.end], (0, 255, 0), 3)
    for p in pts.values():
        cv2.circle(frame, p, 5, (0, 255, 255), -1)


def draw_meters(frame, features, x: int, y: int) -> None:
    """Small live bars so you can see which movement is registering."""
    for row, (label, key) in enumerate((("arm up", "arm_raise"), ("arms out", "arm_span"),
                                        ("leg up", "leg_raise"), ("speed", "speed"))):
        yy = y + row * 18
        _text(frame, label, (x, yy), 0.45, (255, 255, 255), 1)
        cv2.rectangle(frame, (x + 75, yy - 9), (x + 175, yy), (90, 90, 90), 1)
        cv2.rectangle(frame, (x + 75, yy - 9), (x + 75 + int(100 * features[key]), yy), (0, 255, 255), -1)


def draw_overlay(
    frame: np.ndarray,
    engine: DemoSoundEngine,
    people: Sequence[Dict[str, Any]],
    primary: Optional[Dict[str, Any]],
    muted: bool,
) -> None:
    h, w = frame.shape[:2]
    is_multi = engine.top_mode == "multiple"

    if is_multi:
        for z in range(3):
            if z:
                cv2.line(frame, (z * w // 3, 70), (z * w // 3, h - 140), (255, 220, 0), 2)
            _text(frame, f"STEM {z + 1}", (z * w // 3 + 10, 90), 0.6, (255, 220, 0))
        if not people:
            _text(frame, "No person detected (stems idle)", (10, 30), 0.6, (0, 0, 255))
        else:
            for i, person in enumerate(people[:3]):
                x0, y0 = person["rect"][:2]
                px, py = int(x0 * w), int(y0 * h)
                _text(frame, f"stem {person['features'].get('stem', i) + 1}", (px, max(15, py - 8)), 0.55, (0, 255, 0))
                draw_meters(frame, person["features"], 10 + i * 200, h - 120)
            _text(frame, f"Detected: {len(people)}/3 people", (10, 30), 0.7, (0, 255, 0))
        _text(frame, "Mode 4: Multiple People  (arm up: louder  arms out: bright  leg: echo)", (10, 60), 0.65, (255, 220, 0))
    else:
        if primary is None:
            _text(frame, "No person detected (holding last value)", (10, 30), 0.6, (0, 0, 255))
        else:
            draw_meters(frame, primary["features"], 10, h - 120)

        name, controls = SCENE_CONTROLS[engine.scene_id]
        _text(frame, f"Scene {engine.scene_id}: {name}  ({controls})", (10, 60), 0.6, (255, 220, 0))

    if muted:
        _text(frame, "MUTED", (w - 110, 30), 0.8, (0, 0, 255))

    _text(frame, "[1-3] scene  [4] multi  [M] next  [V] mute", (10, h - 38), 0.5, (255, 255, 255), 1)
    _text(frame, "[C] lock idle  [S] skeleton  [Q] quit", (10, h - 15), 0.5, (255, 255, 255), 1)


# ==============================================================================
# AUTOMATED END-TO-END TEST (No webcam needed)
# ==============================================================================

def run_integration_test() -> None:
    print("[Testing gesture_of_sound.py: PoseFeatureExtractor -> SoundMapper -> DemoSoundEngine]")
    engine = DemoSoundEngine()
    mapper = SoundMapper()
    extractor = PoseFeatureExtractor()
    frames = engine.block_size
    out = np.zeros((frames, 2), dtype=np.float32)

    t = 0.0
    feats = None
    for _ in range(15):
        t += 1.0 / 30.0
        _, feats = extractor.update(_make_synthetic_pose(wrist_dx=0.14, wrist_y=0.56), t)
    assert feats is not None

    for scene_id, scene_name in SCENE_ID_TO_NAME.items():
        engine.set_scene(scene_id)
        mapped = mapper.apply_to_engine(engine, features=feats)
        for _ in range(10):
            engine._audio_callback(out, frames, None, None)
        assert not np.isnan(out).any() and float(np.max(np.abs(out))) > 0.002
        print(f"  Scene {scene_id} ({scene_name}) -> { {k: round(v, 3) for k, v in mapped.items()} } -> OK")

    engine.set_top_mode("multiple")
    engine._stems_playhead = engine.stems_total_frames // 2
    ext1, ext2 = PoseFeatureExtractor(), PoseFeatureExtractor()
    f1 = f2 = None
    for k in range(10):
        tk = (k + 1) / 30.0
        _, f1 = ext1.update(_make_synthetic_pose(cx=0.25, wrist_y=0.15), tk)
        _, f2 = ext2.update(_make_synthetic_pose(cx=0.75, wrist_y=0.55), tk)
    assert f1 is not None and f2 is not None
    mapped_multi = mapper.apply_to_engine(engine, people_features=[f1, f2])
    assert mapped_multi["stem_1"] > 0.8 and mapped_multi["stem_3"] == 0.0
    for _ in range(10):
        engine._audio_callback(out, frames, None, None)
    assert not np.isnan(out).any() and float(np.max(np.abs(out))) > 0.002
    print(f"  Multiple People -> { {k: round(v, 3) for k, v in mapped_multi.items()} } -> OK")
    print("[Verification PASSED]")


# ==============================================================================
# MAIN
# ==============================================================================

def _cycle_next(engine: DemoSoundEngine) -> None:
    """Cycle Scene 1 -> Scene 2 -> Scene 3 -> Multiple People -> Scene 1."""
    if engine.top_mode == "multiple":
        engine.set_scene(1)
    elif engine.scene_id < 3:
        engine.set_scene(engine.scene_id + 1)
    else:
        engine.set_top_mode("multiple")


def main() -> None:
    parser = argparse.ArgumentParser(description="Gesture of Sound — Camera-controlled soundscape")
    parser.add_argument("--mode", choices=("single", "multiple"), default="single",
                        help="Initial mode: single or multiple (default: single)")
    parser.add_argument("--scene", type=int, choices=(1, 2, 3), default=1,
                        help="Initial scene in single mode: 1=DreamyDrone, 2=DarkCinematic, 3=Techno")
    parser.add_argument("--camera", type=int, default=0, help="Camera index (default: 0)")
    parser.add_argument("--test", action="store_true", help="Run headless verification without camera")
    args = parser.parse_args()

    if args.test:
        run_integration_test()
        return

    engine = DemoSoundEngine()
    mapper = SoundMapper()
    if args.mode == "multiple":
        engine.set_top_mode("multiple")
    else:
        engine.set_scene(args.scene)
    engine.start()

    tracker: Optional[MultiPersonTracker] = None
    muted = False
    show_skeleton = True

    try:
        tracker = MultiPersonTracker(camera_index=args.camera, max_poses=3)
        while True:
            frame, people = tracker.read()
            if frame is None:
                print("Camera frame failed, stopping.")
                break

            primary = tracker.pick_primary_person(people)
            if engine.top_mode == "multiple":
                for p in people:
                    p["features"]["zone_x"] = (p["rect"][0] + p["rect"][2]) / 2
                mapper.apply_to_engine(engine, people_features=[p["features"] for p in people])
            elif primary is not None:
                mapper.apply_to_engine(engine, features=primary["features"])

            if show_skeleton:
                if engine.top_mode == "multiple":
                    for person in people[:3]:
                        draw_skeleton(frame, person["landmarks"])
                elif primary is not None:
                    draw_skeleton(frame, primary["landmarks"])

            draw_overlay(frame, engine, people, primary, muted)
            cv2.imshow("Gesture of Sound", frame)

            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), ord("Q"), 27):
                break
            elif key == ord("1"):
                engine.set_scene(1)
            elif key == ord("2"):
                engine.set_scene(2)
            elif key == ord("3"):
                engine.set_scene(3)
            elif key == ord("4"):
                engine.set_top_mode("multiple")
            elif key in (ord("m"), ord("M")):
                _cycle_next(engine)
            elif key in (ord("v"), ord("V")):
                muted = not muted
                if muted:
                    engine.stop()
                else:
                    engine.start()
            elif key in (ord("c"), ord("C")):
                tracker.recalibrate()
            elif key in (ord("s"), ord("S")):
                show_skeleton = not show_skeleton
    finally:
        if tracker is not None:
            tracker.close()
        engine.stop()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()