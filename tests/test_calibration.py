import numpy as np

from focus_system.calibration import CalibrationBuffer
from focus_system.config import FocusConfig
from focus_system.models import HeadPose


def test_calibration_builds_two_pitch_zones_when_postures_are_separated():
    buffer = CalibrationBuffer.create(FocusConfig(min_samples_for_two_zones=20))
    rng = np.random.default_rng(7)

    for pitch in rng.normal(0, 2, 50):
        buffer.add(HeadPose(float(pitch), float(rng.normal(0, 1)), 0.0))
    for pitch in rng.normal(25, 2, 50):
        buffer.add(HeadPose(float(pitch), float(rng.normal(1, 1)), 0.0))

    zones = buffer.build_zones()

    assert len(zones) == 2
    assert zones[0].pitch_max < zones[1].pitch_max


def test_calibration_builds_single_zone_for_one_posture_cluster():
    buffer = CalibrationBuffer.create(FocusConfig(min_samples_for_two_zones=20))
    rng = np.random.default_rng(9)

    for pitch in rng.normal(5, 2, 60):
        buffer.add(HeadPose(float(pitch), float(rng.normal(0, 1)), 0.0))

    zones = buffer.build_zones()

    assert len(zones) == 1
    assert zones[0].contains(HeadPose(5.0, 0.0, 0.0))
