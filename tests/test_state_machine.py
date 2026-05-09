from focus_system.config import FocusConfig
from focus_system.models import AttentionState, AttentionZone, HeadPose
from focus_system.state_machine import AttentionStateMachine


def test_state_machine_buffers_short_distraction():
    machine = AttentionStateMachine(
        FocusConfig(absence_threshold_seconds=10),
        [AttentionZone("main", -5, 5, -5, 5)],
    )

    first = machine.update(100.0, HeadPose(20.0, 0.0, 0.0))
    second = machine.update(105.0, HeadPose(20.0, 0.0, 0.0))
    recovered = machine.update(106.0, HeadPose(0.0, 0.0, 0.0))

    assert first.state == AttentionState.PENDING_DISTRACTION
    assert second.state == AttentionState.PENDING_DISTRACTION
    assert recovered.state == AttentionState.FOCUSED


def test_state_machine_marks_distracted_after_threshold():
    machine = AttentionStateMachine(
        FocusConfig(absence_threshold_seconds=10),
        [AttentionZone("main", -5, 5, -5, 5)],
    )

    machine.update(100.0, HeadPose(20.0, 0.0, 0.0))
    event = machine.update(111.0, HeadPose(20.0, 0.0, 0.0))

    assert event.state == AttentionState.DISTRACTED
