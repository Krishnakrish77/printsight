from __future__ import annotations

import numpy as np

from printsight.modeling.calibration import ProbabilityCalibrator


def test_calibrator_maps_to_unit_interval_and_is_monotonic() -> None:
    probabilities = np.array([0.1, 0.2, 0.8, 0.9])
    y = np.array([0, 0, 1, 1])
    calibrator = ProbabilityCalibrator().fit(probabilities, y)
    calibrated = calibrator.transform(np.array([0.05, 0.2, 0.8, 0.95]))
    assert np.all(calibrated >= 0.0) and np.all(calibrated <= 1.0)
    assert np.all(np.diff(calibrated) >= 0.0)


def test_calibrator_handles_single_class() -> None:
    calibrator = ProbabilityCalibrator().fit(np.array([0.1, 0.4]), np.array([1, 1]))
    calibrated = calibrator.transform(np.array([0.1, 0.9]))
    assert np.allclose(calibrated, 0.999)
