"""核对两套标定（含同源相关结构）对同一对样带造成的差异。

分别在普通标定与带离线标定段的标定下重算同一对样带，比较路径、特征梯度和
按支持权重的模板拟合，保证切换标定后的变化可核对、可归因。普通标定接口保持
不变：不提供标定段时结果与历史口径完全一致。
"""
from __future__ import annotations

from dataclasses import replace

import numpy as np

from .alignment import align
from .calibration import Calibration
from .calibration_segments import CalibrationSegments
from .contracts import Settings, Transect, require
from .template import Example, FitOptions, fit_template


def _gradient_stats(a: np.ndarray | None, b: np.ndarray | None) -> dict:
    if a is None or b is None:
        return {"available": False, "max_abs_delta": None, "rms_delta": None}
    delta = b - a
    return {
        "available": True,
        "max_abs_delta": float(np.max(np.abs(delta))),
        "rms_delta": float(np.sqrt(np.mean(np.square(delta)))),
    }


def compare_alignments(left: Transect, right: Transect,
                       baseline_calibration: Calibration,
                       revised: Calibration | CalibrationSegments,
                       settings: Settings) -> dict:
    """比较两套标定对同一样带对的路径、能量与特征梯度的影响。"""
    baseline_segments = revised if isinstance(revised, CalibrationSegments) else None
    revised_calibration = revised.calibration if isinstance(revised, CalibrationSegments) else revised
    base = align(left, right, baseline_calibration, settings)
    trial = align(left, right, revised_calibration, settings, baseline_segments)
    require(base.status == "aligned" and trial.status == "aligned", "两套标定下都须可达才能比较")
    assert base.path is not None or not settings.viterbi
    path_changed = (base.path is not None and trial.path is not None
                    and base.path != trial.path)
    support = None
    if trial.evidence is not None and float(trial.evidence.visited_mass.sum()) > 0.0:
        support = float(np.average(
            trial.evidence.calibration_support,
            weights=np.maximum(trial.evidence.visited_mass, 0.0)))
    return {
        "status": (base.status, trial.status),
        "energy_before": base.energy,
        "energy_after": trial.energy,
        "energy_delta": None if base.energy is None or trial.energy is None
                        else trial.energy - base.energy,
        "path_changed": bool(path_changed),
        "path_before": base.path,
        "path_after": trial.path,
        "left_gradient": _gradient_stats(base.left_gradient, trial.left_gradient),
        "right_gradient": _gradient_stats(base.right_gradient, trial.right_gradient),
        "mean_calibration_support": support,
    }


def compare_template_fit(anchor: Transect, examples: tuple[Example, ...],
                         baseline_calibration: Calibration,
                         revised: Calibration | CalibrationSegments,
                         settings: Settings, options: FitOptions | None = None) -> dict:
    """比较两套标定下按支持权重的模板拟合差异。"""
    segments = revised if isinstance(revised, CalibrationSegments) else None
    revised_calibration = revised.calibration if isinstance(revised, CalibrationSegments) else revised
    learning = options or FitOptions()
    base_fit = fit_template(anchor, examples, baseline_calibration,
                            replace(settings), learning)
    trial_fit = fit_template(anchor, examples, revised_calibration,
                             replace(settings), learning, segments=segments)
    delta = trial_fit.profile.features - base_fit.profile.features
    movable = base_fit.profile.valid
    column_scale = np.array([
        baseline_calibration.scale[baseline_calibration.channels.index(ch)]
        for ch in anchor.channels
    ])
    normalized = (np.abs(delta) / column_scale)[movable] if movable.any() else np.zeros(0)
    return {
        "stop_before": base_fit.stop,
        "stop_after": trial_fit.stop,
        "examples_before": list(base_fit.examples),
        "examples_after": list(trial_fit.examples),
        "excluded_before": base_fit.excluded,
        "excluded_after": trial_fit.excluded,
        "max_scaled_change": float(normalized.max()) if normalized.size else 0.0,
        "rms_scaled_change": float(np.sqrt(np.mean(normalized**2))) if normalized.size else 0.0,
        "frozen_coordinates_unchanged": bool(np.array_equal(
            base_fit.profile.features[~anchor.valid],
            trial_fit.profile.features[~anchor.valid])),
    }


def calibration_report(left: Transect, right: Transect,
                       baseline_calibration: Calibration,
                       revised: Calibration | CalibrationSegments,
                       settings: Settings,
                       template_examples: tuple[Example, ...] | None = None,
                       options: FitOptions | None = None) -> dict:
    """一次性核对新标定对路径、特征梯度和按支持权重模板拟合的影响。"""
    report = {
        "alignment": compare_alignments(left, right, baseline_calibration, revised, settings),
    }
    if template_examples is not None:
        report["template"] = compare_template_fit(
            left, template_examples, baseline_calibration, revised, settings, options)
    return report
