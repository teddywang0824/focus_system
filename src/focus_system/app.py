from __future__ import annotations

import argparse
import json
import signal
import sys
import time
import os
import subprocess
import threading
from typing import Iterable

import cv2

from .calibration import CalibrationBuffer
from .config import FocusConfig
from .models import AttentionEvent, AttentionState, AttentionZone, HeadPose, EyeState
from .pose import HeadPoseEstimator
from .state_machine import AttentionStateMachine


def main(argv: Iterable[str] | None = None) -> int:
    args = _parse_args(argv)
    config = FocusConfig(
        camera_index=args.camera_index,
        frame_width=args.width,
        frame_height=args.height,
        calibration_seconds=args.calibration_seconds,
        absence_threshold_seconds=args.absence_threshold_seconds,
        fps_limit=args.fps_limit,
        face_landmarker_model_path=args.face_landmarker_model,
    )
    return run(config, display=not args.no_display)


def run(config: FocusConfig, display: bool = True) -> int:
    cap = cv2.VideoCapture(config.camera_index)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, config.frame_width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, config.frame_height)
    if not cap.isOpened():
        print(f"Unable to open camera index {config.camera_index}", file=sys.stderr)
        return 2

    running = True

    def stop(_signum: int, _frame: object) -> None:
        nonlocal running
        running = False

    signal.signal(signal.SIGINT, stop)
    signal.signal(signal.SIGTERM, stop)

    estimator = HeadPoseEstimator(config)
    calibration = CalibrationBuffer.create(config)
    start_time = time.monotonic()
    next_frame_at = start_time
    state_machine: AttentionStateMachine | None = None
    zones: list[AttentionZone] = []

    try:
        while running:
            now = time.monotonic()
            if now < next_frame_at:
                time.sleep(min(0.01, next_frame_at - now))
                continue
            next_frame_at = now + (1.0 / config.fps_limit)

            ok, frame = cap.read()
            if not ok:
                print("Camera frame read failed", file=sys.stderr)
                break

            head_pose, eye_state = estimator.estimate(frame)
            elapsed = now - start_time

            if elapsed < config.calibration_seconds:
                if head_pose is not None:
                    calibration.add(head_pose, eye_state)
                event = AttentionEvent(time.time(), AttentionState.CALIBRATING, head_pose, eye_state=eye_state)
                _emit_event(event)
                _draw_overlay(frame, event, zones, config.calibration_seconds - elapsed)
            else:
                if state_machine is None:
                    zones = calibration.build_zones()
                    state_machine = AttentionStateMachine(config, zones)
                    print(json.dumps({"event": "calibration_complete", "zones": [_zone_to_dict(zone) for zone in zones]}))

                event = state_machine.update(time.time(), head_pose, eye_state)
                
                if getattr(event, 'trigger_alarm', False):
                    audio_path = getattr(config, 'alarm_audio_path', 'audio/不專心---歌詞 [CNZYqVTWaqY].mp3')
                    _play_alarm_audio(audio_path)
                    
                _emit_event(event)
                _draw_overlay(frame, event, zones, 0.0)

            if display:
                cv2.imshow("Focus System", frame)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break
    finally:
        estimator.close()
        cap.release()
        if display:
            cv2.destroyAllWindows()

    return 0


def _play_alarm_audio(audio_path: str) -> None:
    if not os.path.exists(audio_path):
        print(f"Audio file not found: {audio_path}", file=sys.stderr)
        return
        
    def play():
        try:
            if sys.platform == "win32":
                os.startfile(os.path.abspath(audio_path))
            elif sys.platform == "darwin":
                subprocess.run(["afplay", audio_path])
            else:
                try:
                    subprocess.run(["mpg123", audio_path], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
                except FileNotFoundError:
                    subprocess.run(["xdg-open", audio_path], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        except Exception as e:
            print(f"Failed to play audio: {e}", file=sys.stderr)
            
    threading.Thread(target=play, daemon=True).start()


def _emit_event(event: AttentionEvent) -> None:
    payload = {
        "timestamp": event.timestamp,
        "state": event.state.value,
        "matched_zone": event.matched_zone,
        "seconds_outside_zone": round(event.seconds_outside_zone, 2),
        "pose": _pose_to_dict(event.pose),
        "eye_state": _eye_state_to_dict(event.eye_state),
    }
    print(json.dumps(payload, ensure_ascii=False))


def _draw_overlay(frame, event: AttentionEvent, zones: list[AttentionZone], calibration_remaining: float) -> None:
    color = {
        AttentionState.CALIBRATING: (255, 200, 0),
        AttentionState.FOCUSED: (60, 220, 80),
        AttentionState.PENDING_DISTRACTION: (0, 200, 255),
        AttentionState.NO_FACE: (0, 200, 255),
        AttentionState.DISTRACTED: (40, 40, 255),
        AttentionState.FATIGUED: (255, 0, 255),
        AttentionState.INATTENTIVE: (255, 100, 100),
    }[event.state]
    label = event.state.value
    if event.state == AttentionState.CALIBRATING:
        label = f"calibrating {calibration_remaining:0.0f}s"

    cv2.putText(frame, label, (20, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2, cv2.LINE_AA)
    if event.pose is not None:
        pose_text = f"P {event.pose.pitch:0.1f} Y {event.pose.yaw:0.1f} R {event.pose.roll:0.1f}"
        cv2.putText(frame, pose_text, (20, 70), cv2.FONT_HERSHEY_SIMPLEX, 0.65, color, 2, cv2.LINE_AA)
    if event.eye_state is not None:
        eye_text = f"EAR: {event.eye_state.ear:0.2f} | Gaze: ({event.eye_state.gaze_x:0.2f}, {event.eye_state.gaze_y:0.2f})"
        cv2.putText(frame, eye_text, (20, 105), cv2.FONT_HERSHEY_SIMPLEX, 0.65, color, 2, cv2.LINE_AA)
        
        # --- Gaze Visualizer ---
        height, width = frame.shape[:2]
        tracker_size = 100
        tx = width - tracker_size - 20
        ty = 20
        
        # Background
        cv2.rectangle(frame, (tx, ty), (tx + tracker_size, ty + tracker_size), (40, 40, 40), -1)
        cv2.rectangle(frame, (tx, ty), (tx + tracker_size, ty + tracker_size), (200, 200, 200), 1)
        
        # Zones
        for zone in zones:
            zx1 = tx + int(zone.gaze_x_min * tracker_size)
            zx2 = tx + int(zone.gaze_x_max * tracker_size)
            zy1 = ty + int(zone.gaze_y_min * tracker_size)
            zy2 = ty + int(zone.gaze_y_max * tracker_size)
            zx1, zx2 = max(tx, min(tx + tracker_size, zx1)), max(tx, min(tx + tracker_size, zx2))
            zy1, zy2 = max(ty, min(ty + tracker_size, zy1)), max(ty, min(ty + tracker_size, zy2))
            cv2.rectangle(frame, (zx1, zy1), (zx2, zy2), (100, 255, 100), 2)
            
        # Gaze Dot
        gx = tx + int(event.eye_state.gaze_x * tracker_size)
        gy = ty + int(event.eye_state.gaze_y * tracker_size)
        gx, gy = max(tx, min(tx + tracker_size, gx)), max(ty, min(ty + tracker_size, gy))
        
        dot_color = (0, 0, 255) if event.state in (AttentionState.PENDING_DISTRACTION, AttentionState.DISTRACTED) else (0, 255, 0)
        cv2.circle(frame, (gx, gy), 5, dot_color, -1)
        cv2.putText(frame, "Gaze", (tx, ty - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)
        # -----------------------
        
        # Draw Iris boxes/circles on the face
        if event.eye_state.irises:
            for (cx, cy, r) in event.eye_state.irises:
                # Draw a circle around the iris
                cv2.circle(frame, (cx, cy), r + 2, (0, 255, 255), 1, cv2.LINE_AA)
                # Draw a small dot in the center
                cv2.circle(frame, (cx, cy), 1, (0, 255, 255), -1, cv2.LINE_AA)

    if zones:
        y_offset = 140 if event.eye_state is not None else 105
        cv2.putText(frame, f"zones {len(zones)}", (20, y_offset), cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 1, cv2.LINE_AA)
        
        # Draw long-term distraction warning bar
        ratio = getattr(event, 'distraction_ratio', 0.0)
        bar_w = 200
        bar_h = 10
        bar_x = 20
        bar_y = y_offset + 25
        
        cv2.rectangle(frame, (bar_x, bar_y), (bar_x + bar_w, bar_y + bar_h), (40, 40, 40), -1)
        fill_w = int(bar_w * min(1.0, ratio / 0.5)) # Max out bar when reaching threshold (approx 0.5)
        
        fill_color = (0, 255, 0)
        if ratio > 0.25:
            fill_color = (0, 200, 255)
        if ratio > 0.4:
            fill_color = (0, 0, 255)
            
        cv2.rectangle(frame, (bar_x, bar_y), (bar_x + fill_w, bar_y + bar_h), fill_color, -1)
        queue_size = getattr(event, 'queue_size', 0)
        cv2.putText(frame, f"Distraction Rate: {ratio*100:0.1f}% (Q: {queue_size})", (bar_x, bar_y - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (200, 200, 200), 1)


def _pose_to_dict(pose: HeadPose | None) -> dict[str, float] | None:
    if pose is None:
        return None
    return {
        "pitch": round(pose.pitch, 2),
        "yaw": round(pose.yaw, 2),
        "roll": round(pose.roll, 2),
    }


def _eye_state_to_dict(eye_state: EyeState | None) -> dict[str, float | bool] | None:
    if eye_state is None:
        return None
    return {
        "ear": round(eye_state.ear, 3),
        "is_blinking": eye_state.is_blinking,
        "gaze_x": round(eye_state.gaze_x, 3),
        "gaze_y": round(eye_state.gaze_y, 3),
    }


def _zone_to_dict(zone: AttentionZone) -> dict[str, float | str]:
    return {
        "name": zone.name,
        "pitch_min": round(zone.pitch_min, 2),
        "pitch_max": round(zone.pitch_max, 2),
        "yaw_min": round(zone.yaw_min, 2),
        "yaw_max": round(zone.yaw_max, 2),
    }


def _parse_args(argv: Iterable[str] | None) -> argparse.Namespace:
    default_config = FocusConfig()
    parser = argparse.ArgumentParser(description="Dynamic posture calibration attention monitor.")
    parser.add_argument("--camera-index", type=int, default=default_config.camera_index)
    parser.add_argument("--width", type=int, default=default_config.frame_width)
    parser.add_argument("--height", type=int, default=default_config.frame_height)
    parser.add_argument("--calibration-seconds", type=float, default=default_config.calibration_seconds)
    parser.add_argument("--absence-threshold-seconds", type=float, default=default_config.absence_threshold_seconds)
    parser.add_argument("--fps-limit", type=float, default=default_config.fps_limit)
    parser.add_argument("--face-landmarker-model", default=default_config.face_landmarker_model_path)
    parser.add_argument("--no-display", action="store_true")
    return parser.parse_args(argv)


if __name__ == "__main__":
    raise SystemExit(main())
