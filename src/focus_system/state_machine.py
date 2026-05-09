from __future__ import annotations

from typing import Iterable, Optional
import collections

from .config import FocusConfig
from .models import AttentionEvent, AttentionState, AttentionZone, HeadPose, EyeState


class AttentionStateMachine:
    def __init__(self, config: FocusConfig, zones: Iterable[AttentionZone]) -> None:
        self.config = config
        self.zones = list(zones)
        self.state = AttentionState.FOCUSED
        self._outside_since: Optional[float] = None
        self._blink_history: list[float] = []
        self._is_currently_blinking: bool = False
        self._eyes_closed_since: Optional[float] = None
        self._long_term_queue: collections.deque = collections.deque(maxlen=self.config.long_term_window_frames)

    def update(self, timestamp: float, pose: Optional[HeadPose], eye_state: Optional[EyeState] = None) -> AttentionEvent:
        event = self._calculate_event(timestamp, pose, eye_state)
        
        # Long-term distraction frequency tracking
        is_distracted = 1 if event.state in (AttentionState.DISTRACTED, AttentionState.PENDING_DISTRACTION, AttentionState.NO_FACE) else 0
        self._long_term_queue.append(is_distracted)
        
        distraction_count = sum(self._long_term_queue)
        ratio = distraction_count / self.config.long_term_window_frames
        
        trigger_alarm = False
        if distraction_count >= self.config.long_term_distraction_threshold:
            trigger_alarm = True
            self._long_term_queue.clear()
            
        # Return a new event with the updated tracking fields
        return AttentionEvent(
            timestamp=event.timestamp,
            state=event.state,
            pose=event.pose,
            eye_state=event.eye_state,
            matched_zone=event.matched_zone,
            seconds_outside_zone=event.seconds_outside_zone,
            trigger_alarm=trigger_alarm,
            distraction_ratio=ratio,
            queue_size=len(self._long_term_queue)
        )

    def _calculate_event(self, timestamp: float, pose: Optional[HeadPose], eye_state: Optional[EyeState] = None) -> AttentionEvent:
        if pose is None:
            return self._outside(timestamp=timestamp, pose=None, eye_state=None, state_if_pending=AttentionState.NO_FACE)

        # Handle Eye tracking logic
        if eye_state is not None:
            if eye_state.is_blinking:
                if not self._is_currently_blinking:
                    self._is_currently_blinking = True
                    # Debounce: ignore blinks that are less than 0.2s apart (likely noise or double-blinks)
                    if not self._blink_history or timestamp - self._blink_history[-1] > 0.2:
                        self._blink_history.append(timestamp)
                if self._eyes_closed_since is None:
                    self._eyes_closed_since = timestamp
                elif timestamp - self._eyes_closed_since > self.config.fatigue_closed_eyes_seconds:
                    self.state = AttentionState.FATIGUED
                    return AttentionEvent(timestamp, self.state, pose, eye_state=eye_state)
            else:
                self._is_currently_blinking = False
                self._eyes_closed_since = None

            # Clean old blink history
            window_start = timestamp - self.config.blink_rate_window_seconds
            self._blink_history = [t for t in self._blink_history if t >= window_start]

        matched_zone = self._matched_zone(pose, eye_state)
        if matched_zone is not None:
            self._outside_since = None
            
            self.state = AttentionState.FOCUSED
            return AttentionEvent(timestamp, self.state, pose, eye_state=eye_state, matched_zone=matched_zone.name)

        return self._outside(timestamp=timestamp, pose=pose, eye_state=eye_state, state_if_pending=AttentionState.PENDING_DISTRACTION)

    def _outside(
        self,
        timestamp: float,
        pose: Optional[HeadPose],
        eye_state: Optional[EyeState],
        state_if_pending: AttentionState,
    ) -> AttentionEvent:
        if self._outside_since is None:
            self._outside_since = timestamp

        elapsed = timestamp - self._outside_since
        self.state = (
            AttentionState.DISTRACTED
            if elapsed >= self.config.absence_threshold_seconds
            else state_if_pending
        )
        return AttentionEvent(timestamp, self.state, pose, eye_state=eye_state, seconds_outside_zone=max(0.0, elapsed))

    def _matched_zone(self, pose: HeadPose, eye_state: Optional[EyeState] = None) -> Optional[AttentionZone]:
        # User heuristic: When turning head significantly, if they look at the screen, the closer iris maintains size, the other shrinks.
        if eye_state is not None and eye_state.irises and len(eye_state.irises) == 2:
            r1 = float(eye_state.irises[0][2]) # Person's right eye (viewer left)
            r2 = float(eye_state.irises[1][2]) # Person's left eye (viewer right)
            
            # Yaw > 0: head turned right, person's right eye is closer.
            if pose.yaw > 20.0 and r2 > 0:
                if (r1 / r2) >= self.config.turn_focused_iris_ratio:
                    return self.zones[0] if self.zones else None
            # Yaw < 0: head turned left, person's left eye is closer.
            elif pose.yaw < -20.0 and r1 > 0:
                if (r2 / r1) >= self.config.turn_focused_iris_ratio:
                    return self.zones[0] if self.zones else None
                
        for zone in self.zones:
            if zone.contains(pose, eye_state):
                return zone
        return None
