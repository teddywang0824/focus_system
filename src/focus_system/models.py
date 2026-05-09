from dataclasses import dataclass
from enum import Enum
from typing import Optional


@dataclass(frozen=True)
class HeadPose:
    pitch: float
    yaw: float
    roll: float


@dataclass(frozen=True)
class EyeState:
    ear: float
    is_blinking: bool
    gaze_x: float
    gaze_y: float
    irises: Optional[list[tuple[int, int, int]]] = None
    iris_ratio: float = 1.0


@dataclass(frozen=True)
class AttentionZone:
    name: str
    pitch_min: float
    pitch_max: float
    yaw_min: float
    yaw_max: float
    gaze_x_min: float = 0.0
    gaze_x_max: float = 1.0
    gaze_y_min: float = 0.0
    gaze_y_max: float = 1.0

    def contains(self, pose: HeadPose, eye_state: Optional[EyeState] = None) -> bool:
        pose_ok = (
            self.pitch_min <= pose.pitch <= self.pitch_max
            and self.yaw_min <= pose.yaw <= self.yaw_max
        )
        if eye_state is not None and not eye_state.is_blinking:
            gaze_ok = (
                self.gaze_x_min <= eye_state.gaze_x <= self.gaze_x_max
                and self.gaze_y_min <= eye_state.gaze_y <= self.gaze_y_max
            )
            return gaze_ok
        return pose_ok


class AttentionState(str, Enum):
    CALIBRATING = "calibrating"
    FOCUSED = "focused"
    PENDING_DISTRACTION = "pending_distraction"
    DISTRACTED = "distracted"
    NO_FACE = "no_face"
    FATIGUED = "fatigued"
    INATTENTIVE = "inattentive"


@dataclass(frozen=True)
class AttentionEvent:
    timestamp: float
    state: AttentionState
    pose: Optional[HeadPose]
    eye_state: Optional[EyeState] = None
    matched_zone: Optional[str] = None
    seconds_outside_zone: float = 0.0
    trigger_alarm: bool = False
    distraction_ratio: float = 0.0
    queue_size: int = 0
