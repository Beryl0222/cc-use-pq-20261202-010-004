"""局部代价及其对观测特征的导数。

默认口径按共同有效波段上权重归一的伪 Huber 残差累加，与历史行为完全一致。
提供离线标定段模型时，同一匹配格内同设备两期观测的同源校正误差相关性会被
保留：残差只在双方共同有效的波段上按精度矩阵衡量，只有一方出现的波段不参与
该格匹配，也不会通过相关估计间接进入代价。
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .calibration import Prepared
from .calibration_segments import CalibrationSegments, PairModel, fallback_model
from .contracts import Settings, require
from .corridor import Span


@dataclass(frozen=True, slots=True)
class CellRow:
    values: np.ndarray
    coverage: np.ndarray
    derivative: np.ndarray | None
    support: np.ndarray


class LocalCosts:
    def __init__(self, left: Prepared, right: Prepared, settings: Settings,
                 segments: CalibrationSegments | None = None) -> None:
        require(left.calibration is right.calibration, "对齐须使用同一标定对象")
        self.left = left
        self.right = right
        self.settings = settings
        self.calls = 0
        self.examined = 0
        self.model: PairModel | None = None
        if segments is not None:
            require(segments.calibration.channels == left.calibration.channels
                    and np.array_equal(segments.calibration.scale, left.calibration.scale)
                    and np.array_equal(segments.calibration.weight, left.calibration.weight),
                    "标定段与对齐标定不一致")
            model = segments.model_for(left.source.instrument, right.source.instrument)
            if model is None:
                # 该仪器对没有离线样段：退回纯独立模型，支持计数为零，相关保持未知。
                model = fallback_model(left.calibration,
                                       precision=settings.precision,
                                       min_support=settings.min_support)
            self.model = model

    @property
    def channels(self) -> int:
        return len(self.left.calibration.channels)

    def _independent_row(self, span: Span, valid: np.ndarray,
                         weighted: np.ndarray, coverage: np.ndarray, bound: np.ndarray,
                         difference: np.ndarray, derivative: bool
                         ) -> tuple[np.ndarray, np.ndarray | None, np.ndarray]:
        """历史口径：逐波段伪 Huber，按共同有效权重归一。"""
        p = self.settings
        denom = np.hypot(1.0, difference / p.robust_scale)
        robust = difference * (difference / (denom + 1))
        divisor = np.where(bound, coverage, 1.0)
        appearance = (weighted * robust).sum(axis=1) / divisor
        slope = None
        if derivative:
            slope = weighted * (difference / denom) / divisor[:, None]
            slope[~bound] = 0.0
        return appearance, slope, np.zeros(span.width)

    def _correlated_row(self, span: Span, valid: np.ndarray,
                        coverage: np.ndarray, bound: np.ndarray, difference: np.ndarray,
                        derivative: bool
                        ) -> tuple[np.ndarray, np.ndarray | None, np.ndarray]:
        """相关口径：每个允许格在共同有效波段上按精度矩阵衡量二次残差。"""
        p = self.settings
        model = self.model
        assert model is not None
        width = span.width
        appearance = np.zeros(width)
        slope = np.zeros((width, self.channels)) if derivative else None
        support = np.zeros(width)
        for k in range(width):
            active = valid[k]
            if not bound[k]:
                continue
            support[k] = model.support_score(active)
            score, grad = model.quadratic(difference[k], active)
            # 与独立口径一致的伪 Huber 鲁棒化，作用在合并后的二次代价上。
            norm = np.sqrt(max(score, 0.0))
            huber = p.robust_scale**2 * (np.hypot(1.0, norm / p.robust_scale) - 1.0)
            appearance[k] = huber / coverage[k]
            if derivative:
                # d(huber)/d(norm)=norm/hypot；d(norm)/d(z)=grad/norm。
                factor = (1.0 / np.hypot(1.0, norm / p.robust_scale)) / coverage[k]
                slope[k] = factor * grad
        if derivative:
            slope[~bound] = 0.0
        return appearance, slope, support

    def row(self, span: Span, *, derivative: bool = False) -> CellRow:
        self.calls += 1
        self.examined += span.width
        p = self.settings
        i = span.row
        j = span.columns
        weights = self.left.calibration.weight
        valid = self.right.valid[j] & self.left.valid[i]
        weighted = weights * valid
        coverage = np.minimum(weighted.sum(axis=1), 1.0)
        bound = (coverage >= p.min_weight - 1e-14) & (coverage > 0)
        difference = self.left.values[i] - self.right.values[j]
        if self.model is None:
            appearance, slope, support = self._independent_row(
                span, valid, weighted, coverage, bound, difference, derivative)
        else:
            appearance, slope, support = self._correlated_row(
                span, valid, coverage, bound, difference, derivative)
        offset = (self.right.source.metres[j] - self.left.source.metres[i] - p.shift) / p.radius
        values = appearance + p.missing_cost * (1.0 - coverage) + p.position_cost * np.square(offset)
        values[~bound] = np.inf
        return CellRow(values, coverage, slope, support)


class FeatureAdjoint:
    def __init__(self, costs: LocalCosts) -> None:
        self.costs = costs
        self.left = np.zeros_like(costs.left.values)
        self.right = np.zeros_like(costs.right.values)

    def add(self, span: Span, probabilities: np.ndarray, derivative: np.ndarray) -> None:
        require(probabilities.shape == (span.width,), "概率行与廊道区间不匹配")
        contribution = probabilities[:, None] * derivative
        self.left[span.row] += contribution.sum(axis=0)
        self.right[span.columns] -= contribution

    def finish(self) -> tuple[np.ndarray, np.ndarray]:
        return self.costs.left.scatter(self.left), self.costs.right.scatter(self.right)
