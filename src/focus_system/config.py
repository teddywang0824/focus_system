from dataclasses import dataclass
from typing import Optional


@dataclass(frozen=True)
class FocusConfig:
    camera_index: int = 0
    frame_width: int = 640
    frame_height: int = 480
    calibration_seconds: float = 10.0
    absence_threshold_seconds: float = 12.0
    fps_limit: float = 15.0
    face_landmarker_model_path: Optional[str] = "models/face_landmarker.task"
    min_samples_for_two_zones: int = 80
    pitch_margin_degrees: float = 7.0
    yaw_margin_degrees: float = 8.0
    min_tracking_confidence: float = 0.5
    min_detection_confidence: float = 0.5
    ear_threshold: float = 0.2
    blink_rate_window_seconds: float = 20.0
    max_blink_rate: float = 25.0
    fatigue_closed_eyes_seconds: float = 1.5
    gaze_margin_x: float = 0.08
    gaze_margin_y: float = 0.08
    turn_focused_iris_ratio: float = 1.30
    long_term_window_frames: int = 300
    long_term_distraction_threshold: int = 150
    # alarm_audio_path: str = "audio/不專心---歌詞 [CNZYqVTWaqY].mp3"
