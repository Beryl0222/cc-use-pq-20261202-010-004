"""离线标定样段：区分独立误差与同设备同源校正误差。

标定样段是同一段冰缘在同一仪器下的重复（或可配对）采样。同设备两期观测
可能共享一部分校正误差，不同设备之间则不假设共享。本模块只记录有实际样段
支持的相关结构：某两列若从未在同一样段内同时出现，其同源相关保持未知，
不会被填入零或其他看似可靠的值。
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

import numpy as np

from .calibration import Calibration, prepare
from .contracts import (
    Transect, as_numeric, exact_keys, immutable, real, require, tuple_of_names,
)

# 近共线矩阵的截断下限：低于该值的奇异方向按独立误差处理，避免伪逆放大噪声。
_RIDGE = 1e-10


@dataclass(frozen=True, slots=True, eq=False)
class CalibrationSegment:
    """同一仪器下可逐样点配对的一组离线标定采样。"""
    label: str
    instrument: str
    scans: tuple[Transect, ...]

    def __post_init__(self) -> None:
        from .contracts import name
        label = name(self.label, "标定段编号")
        instrument = name(self.instrument, "标定段仪器")
        scans = tuple(self.scans)
        require(2 <= len(scans) <= 64, "标定段须含 2 至 64 个采样")
        stations = [scan.station for scan in scans]
        require(len(set(stations)) == len(stations), "标定段内采样编号重复")
        reference = scans[0]
        for scan in scans:
            require(scan.instrument in ("", instrument),
                    f"标定段 {label} 的采样 {scan.station} 仪器不一致")
            require(scan.channels == reference.channels, "标定段内波段顺序须一致")
            require(scan.count == reference.count, "标定段内采样长度须一致")
            require(np.allclose(scan.metres, reference.metres, atol=1e-8, rtol=0),
                    "标定段内采样位置须可逐样点配对")
        object.__setattr__(self, "label", label)
        object.__setattr__(self, "instrument", instrument)
        object.__setattr__(self, "scans", scans)

    @classmethod
    def from_json(cls, raw: object) -> CalibrationSegment:
        data = exact_keys(raw, {"label", "instrument", "scans"})
        scans = tuple(Transect.from_json(item) for item in data["scans"])
        return cls(data["label"], data["instrument"], scans)

    def to_json(self) -> dict:
        return {"label": self.label, "instrument": self.instrument,
                "scans": [scan.to_json() for scan in self.scans]}


class _PairAccumulator:
    """按波段对累计同设备差值的二阶矩，仅记录共同有效样点。

    每个波段对独立维护 Welford 在线均值与 M2，因此两列即使只在部分批次共同
    出现，累计结果仍与一次性直接计算一致。
    """

    def __init__(self, channels: int) -> None:
        self.mean_a = np.zeros((channels, channels))
        self.mean_b = np.zeros((channels, channels))
        self.m2 = np.zeros((channels, channels))
        self.count = np.zeros((channels, channels), dtype=np.int64)

    def merge(self, residual: np.ndarray, common: np.ndarray) -> None:
        for a in range(residual.shape[1]):
            rows_a = common[:, a]
            if not rows_a.any():
                continue
            for b in range(a, residual.shape[1]):
                mask = rows_a & common[:, b]
                n = int(mask.sum())
                if not n:
                    continue
                xa = residual[mask, a]
                xb = residual[mask, b]
                old = int(self.count[a, b])
                full = old + n
                block_mean_a = float(xa.mean())
                block_mean_b = float(xb.mean())
                gap_a = block_mean_a - self.mean_a[a, b]
                gap_b = block_mean_b - self.mean_b[a, b]
                block_m2 = float((xa - block_mean_a) @ (xb - block_mean_b))
                # 跨批次协方差修正项。
                correction = old * n / full * gap_a * gap_b
                self.m2[a, b] += block_m2 + correction
                self.mean_a[a, b] += gap_a * n / full
                self.mean_b[a, b] += gap_b * n / full
                if a != b:
                    self.m2[b, a] = self.m2[a, b]
                    self.mean_a[b, a] = self.mean_b[a, b]
                    self.mean_b[b, a] = self.mean_a[a, b]
                    self.count[b, a] = full
                self.count[a, b] = full


@dataclass(frozen=True, slots=True, eq=False)
class PairModel:
    """一对仪器的误差结构，区分独立项与同设备同源项，并保留支持计数。"""
    channels: tuple[str, ...]
    independent: np.ndarray
    shared: np.ndarray
    support: np.ndarray
    precision: float
    min_support: float

    def __post_init__(self) -> None:
        channels = tuple_of_names(self.channels, "相关模型波段", 32)
        size = len(channels)
        independent = as_numeric(self.independent, "独立误差方差", 1)
        shared = as_numeric(self.shared, "同源误差协方差", 2)
        support = as_numeric(self.support, "相关支持计数", 2)
        require(independent.shape == (size,), "独立方差列数不匹配")
        require(shared.shape == support.shape == (size, size), "相关矩阵尺寸不匹配")
        require(bool(np.isfinite(independent).all() and (independent > 0).all()),
                "独立误差方差须为正的有限值")
        require(bool(np.isfinite(shared).all()), "同源协方差须有限")
        require(bool(np.allclose(shared, shared.T, atol=1e-12)), "同源协方差须对称")
        require(support.dtype.kind in "iu" and bool((support >= 0).all()), "支持计数须为非负整数")
        require(bool(np.array_equal(support, support.T)), "支持计数须对称")
        precision = real(self.precision, "测量精度", 1e-6, 1e6)
        min_support = real(self.min_support, "标定支持下限", 1e-6, 1.0)
        object.__setattr__(self, "channels", channels)
        object.__setattr__(self, "independent", immutable(independent, np.float64))
        object.__setattr__(self, "shared", immutable(shared, np.float64))
        object.__setattr__(self, "support", immutable(support, np.int64))
        object.__setattr__(self, "precision", precision)
        object.__setattr__(self, "min_support", min_support)

    @classmethod
    def independent_only(cls, channels: tuple[str, ...], variance: np.ndarray,
                         precision: float, min_support: float) -> PairModel:
        size = len(channels)
        return cls(channels, variance, np.zeros((size, size)),
                   np.zeros((size, size), dtype=np.int64), precision, min_support)

    @property
    def size(self) -> int:
        return len(self.channels)

    def backed(self) -> np.ndarray:
        """达到标定支持下限的同源相关位置（含对角，须有实际共现样段）。"""
        if self.support.max() == 0:
            return np.zeros(self.support.shape, dtype=bool)
        threshold = max(1, int(np.ceil(self.min_support * int(self.support.max()))))
        return self.support >= threshold

    def active_channels(self, common: np.ndarray) -> np.ndarray:
        """只允许双方共同有效的波段，单方波段不参与该格匹配。"""
        require(common.ndim == 1 and common.shape == (self.size,), "共同有效掩码尺寸不符")
        return np.asarray(common, dtype=bool)

    def precision_matrix(self, active: np.ndarray) -> np.ndarray:
        """构造共同有效波段上的精度矩阵，稳定处理近共线列。

        总协方差 = 独立对角项 + 仅在有可靠共现支持位置上的同源项。
        未知相关（无支持）一律不加入，等价于独立证据，绝不填入假定数值。
        """
        idx = np.flatnonzero(active)
        require(idx.size > 0, "空波段集合不能构造精度矩阵")
        backed = self.backed()
        shared = np.zeros((self.size, self.size))
        shared[backed] = self.shared[backed]
        covariance = np.diag(self.independent) + shared
        block = covariance[np.ix_(idx, idx)]
        # 对称特征分解截断近零（近共线）方向，避免求逆放大。
        eigen, vectors = np.linalg.eigh(block)
        floor = max(_RIDGE, float(eigen[-1]) * _RIDGE)
        kept = np.maximum(eigen, floor)
        inverse = (vectors / kept) @ vectors.T
        return 0.5 * (inverse + inverse.T)

    def support_score(self, active: np.ndarray) -> float:
        """该格共同有效波段中拥有可靠同源支持的比例，供支持加权与核对使用。"""
        idx = np.flatnonzero(active)
        if idx.size == 0:
            return 0.0
        backed = self.backed()
        confirmed = sum(bool(backed[k, k]) for k in idx)
        return confirmed / idx.size

    def evidence(self, active: np.ndarray) -> dict:
        """说明给定共同有效掩码下实际采用了哪些证据。

        返回每个共同有效波段是否有可靠共现支持，以及无支持（相关未知、按独立
        误差处理）的波段，便于在部分列从不同时出现时核对比较依据。
        """
        idx = np.flatnonzero(active)
        backed = self.backed()
        confirmed = [self.channels[k] for k in idx if backed[k, k]]
        unknown = [self.channels[k] for k in idx if not backed[k, k]]
        excluded = [self.channels[k] for k in range(self.size) if not active[k]]
        return {
            "common_channels": [self.channels[k] for k in idx],
            "correlation_backed": confirmed,
            "independent_only": unknown,
            "excluded_one_sided": excluded,
        }

    def quadratic(self, residual: np.ndarray, active: np.ndarray) -> tuple[float, np.ndarray]:
        """返回二次代价及对（标定坐标）残差的梯度，只在共同有效波段上计算。"""
        idx = np.flatnonzero(active)
        precision = self.precision_matrix(active)
        z = residual[idx]
        score = float(self.precision * z @ precision @ z)
        gradient = np.zeros(self.size)
        gradient[idx] = self.precision * precision @ z
        return score, gradient

    def to_json(self) -> dict:
        return {
            "channels": list(self.channels),
            "independent": self.independent.tolist(),
            "shared": self.shared.tolist(),
            "support": self.support.tolist(),
            "precision": self.precision,
            "min_support": self.min_support,
        }

    @classmethod
    def from_json(cls, raw: object) -> PairModel:
        data = exact_keys(raw, {"channels", "independent", "shared", "support",
                                "precision", "min_support"})
        return cls(tuple(data["channels"]), data["independent"], data["shared"],
                   data["support"], data["precision"], data["min_support"])


@dataclass(frozen=True, slots=True, eq=False)
class CalibrationSegments:
    """全部离线标定样段拟合出的、按仪器对区分的误差结构集合。"""
    calibration: Calibration
    instruments: tuple[str, ...]
    models: dict[tuple[str, str], PairModel]
    segments: tuple[CalibrationSegment, ...]

    def __post_init__(self) -> None:
        instruments = tuple_of_names(self.instruments, "仪器清单", 64)
        require(isinstance(self.models, dict) and self.models, "至少须有一个仪器对模型")
        normalized: dict[tuple[str, str], PairModel] = {}
        for key, model in self.models.items():
            require(isinstance(key, tuple) and len(key) == 2, "仪器对键须为两项")
            pair = tuple(sorted(key))
            require(pair[0] in instruments and pair[1] in instruments, "模型引用了未登记仪器")
            require(model.channels == self.calibration.channels, "模型波段与标定不一致")
            normalized[pair] = model
        for segment in self.segments:
            require(segment.instrument in instruments, "标定段引用了未登记仪器")
        object.__setattr__(self, "instruments", instruments)
        object.__setattr__(self, "models", normalized)
        object.__setattr__(self, "segments", tuple(self.segments))

    def model_for(self, left_instrument: str, right_instrument: str) -> PairModel | None:
        key = tuple(sorted((left_instrument, right_instrument)))
        return self.models.get(key)

    def to_json(self) -> dict:
        return {
            "calibration": self.calibration.to_json(),
            "instruments": list(self.instruments),
            "models": [{"pair": list(key), "model": model.to_json()}
                       for key, model in sorted(self.models.items())],
            "segments": [segment.to_json() for segment in self.segments],
        }

    @classmethod
    def from_json(cls, raw: object) -> "CalibrationSegments":
        data = exact_keys(raw, {"calibration", "instruments", "models"}, {"segments"})
        calibration = Calibration.from_json(data["calibration"])
        models = {}
        for entry in data["models"]:
            item = exact_keys(entry, {"pair", "model"})
            pair = item["pair"]
            require(isinstance(pair, list) and len(pair) == 2, "仪器对须为两项")
            models[tuple(pair)] = PairModel.from_json(item["model"])
        segments = tuple(CalibrationSegment.from_json(item)
                         for item in data.get("segments", ()))
        return cls(calibration, tuple(data["instruments"]), models, segments)


def _independent_variance(calibration: Calibration) -> np.ndarray:
    """独立误差方差取标定尺度平方，与原按权重归一的逐波段口径衔接。"""
    return np.square(calibration.scale)


def fit_segments(segments: Iterable[CalibrationSegment], calibration: Calibration, *,
                 precision: float = 1.0, min_support: float = 0.6,
                 extra_instruments: Iterable[str] | None = None) -> CalibrationSegments:
    """从离线标定样段估计按仪器对区分的误差结构。

    同设备样段内两两采样的差值用于估计共享校正误差；不同设备不假设共享，
    其模型只保留独立对角项。没有任何共现样段支持的波段对保持零协方差与零
    支持计数，调用方可据此区分“可靠独立”与“未知相关”。

    ``extra_instruments`` 登记没有自有标定段、但会在观测中出现的仪器：它们与
    其它仪器的配对按纯独立模型预置，相关支持保持未知，而不是在对齐时静默回退。
    """
    bundle = tuple(segments)
    require(1 <= len(bundle) <= 256, "须提供 1 至 256 个标定段")
    channels = calibration.channels
    size = len(channels)
    precision = real(precision, "测量精度", 1e-6, 1e6)
    floor = real(min_support, "标定支持下限", 1e-6, 1.0)
    named = tuple(dict.fromkeys((*[segment.instrument for segment in bundle],
                                 *(extra_instruments or ()))))
    instruments = tuple_of_names(named, "仪器清单", 64)
    segment_instruments = tuple(dict.fromkeys(segment.instrument for segment in bundle))
    accumulators: dict[str, _PairAccumulator] = {
        instrument: _PairAccumulator(size) for instrument in segment_instruments
    }
    for segment in bundle:
        prepared = [prepare(scan, calibration) for scan in segment.scans]
        accumulator = accumulators[segment.instrument]
        for first in range(len(prepared)):
            for second in range(first + 1, len(prepared)):
                left, right = prepared[first], prepared[second]
                common = left.valid & right.valid
                residual = left.values - right.values
                accumulator.merge(residual, common)
    variance = _independent_variance(calibration)
    models: dict[tuple[str, str], PairModel] = {}
    # 同设备模型：差值协方差 = 两个独立项 + 两个同源项，同源项取可支持的部分。
    for instrument in instruments:
        if instrument not in accumulators:
            # 没有自有标定段的仪器：只能按独立误差处理，相关支持保持未知。
            models[(instrument, instrument)] = PairModel.independent_only(
                channels, variance, precision, floor)
            continue
        accumulator = accumulators[instrument]
        shared = np.zeros((size, size))
        support = accumulator.count.copy()
        # 差值方差的一半作为同源协方差的原始估计，再按支持下限筛选。
        raw = accumulator.m2 / 2.0
        threshold = max(2, int(np.ceil(floor * max(2, accumulator.count.max()))))
        backed = accumulator.count >= threshold
        shared[backed] = raw[backed]
        # 独立项保持标定尺度口径；同源项只承载有共现支持的共享变化。
        independent = variance.copy()
        # 对称化并在近共线时收缩到对角主导。
        shared = 0.5 * (shared + shared.T)
        eigen, vectors = np.linalg.eigh(shared)
        ridge = max(_RIDGE, abs(float(eigen[-1])) * _RIDGE)
        eigen = np.where(eigen < ridge, 0.0, eigen)
        shared = (vectors * eigen) @ vectors.T
        shared[~backed] = 0.0
        shared = 0.5 * (shared + shared.T)
        models[(instrument, instrument)] = PairModel(
            channels, independent, shared, support, precision, floor)
    # 不同设备之间不假设共享校正误差，一律纯独立模型。
    for index, left_name in enumerate(instruments):
        for right_name in instruments[index + 1:]:
            models[(left_name, right_name)] = PairModel.independent_only(
                channels, variance, precision, floor)
    return CalibrationSegments(calibration, instruments, models, bundle)


def fallback_model(calibration: Calibration, *, precision: float = 1.0,
                   min_support: float = 0.6) -> PairModel:
    """没有可用标定段时的纯独立模型，相关支持全部为零（未知而非零相关）。"""
    return PairModel.independent_only(
        calibration.channels, _independent_variance(calibration), precision, min_support)
