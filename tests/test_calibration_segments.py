import unittest
from dataclasses import replace

import numpy as np

from lakewarp import (
    Calibration, CalibrationSegment, Settings, Transect, align, fit_segments, fallback_model,
)
from lakewarp.artifacts import Job, load, replay, save
from lakewarp.calibration_compare import calibration_report
from lakewarp.calibration_segments import CalibrationSegments, PairModel
from lakewarp.contracts import InvalidInput
from lakewarp.template import Example, FitOptions, fit_template


CHANNELS = ("反射", "偏振", "纹理")


def scan(label, instrument, distances, features, valid=None):
    data = np.asarray(features, dtype=float)
    mask = np.ones(data.shape, dtype=bool) if valid is None else np.asarray(valid, dtype=bool)
    return Transect(label, CHANNELS, np.asarray(distances, dtype=float), data, mask, instrument)


def paired_segment(rng, label, instrument, n=12, shared=(0.0, 0.0, 0.0)):
    metres = np.linspace(0, 50, n)
    base = np.column_stack([np.sin(metres / 10) + .5, np.cos(metres / 12) + .5, metres / 50])
    noise = rng.normal(0, .01, (n, 3))
    a = scan(f"{label}a", instrument, metres, base + noise + np.array(shared))
    b = scan(f"{label}b", instrument, metres, base + rng.normal(0, .01, (n, 3)) + np.array(shared))
    return CalibrationSegment(label, instrument, (a, b))


class SegmentFitTest(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(7)
        self.cal = Calibration.identity(CHANNELS)
        self.segments = []
        for k in range(5):
            shared = (self.rng.normal(0, .06), self.rng.normal(0, .06), 0.0)
            self.segments.append(paired_segment(self.rng, f"段{k}", "仪A", shared=shared))

    def test_same_instrument_keeps_correlation_other_instrument_independent(self):
        fitted = fit_segments(self.segments, self.cal, min_support=0.6,
                              extra_instruments=("备机",))
        same = fitted.model_for("仪A", "仪A")
        self.assertTrue(np.all(same.backed().diagonal()))
        self.assertGreater(np.count_nonzero(same.shared), 0)
        cross = fitted.model_for("仪A", "备机")
        self.assertIsNotNone(cross)
        self.assertEqual(np.count_nonzero(cross.shared), 0)
        self.assertEqual(cross.support.max(), 0)
        # 未登记的仪器对仍返回 None，由对齐层显式回退而非假定相关。
        self.assertIsNone(fitted.model_for("仪A", "幽灵机"))

    def test_never_co_occurring_pair_keeps_unknown_not_assumed_correlation(self):
        # 段内第三列从不与其它列同时有效，相关支持须保持零。
        stripped = []
        for seg in self.segments:
            scans = []
            for source in seg.scans:
                valid = source.valid.copy()
                valid[:, 2] = False
                scans.append(scan(source.station, "仪A", source.metres, source.features, valid))
            stripped.append(CalibrationSegment(seg.label, "仪A", tuple(scans)))
        fitted = fit_segments(stripped, self.cal, min_support=0.6)
        model = fitted.model_for("仪A", "仪A")
        self.assertFalse(model.backed()[2, 2])
        self.assertEqual(model.support[2, :].max(), 0)
        # 未知相关不进入精度矩阵的非对角项。
        precision = model.precision_matrix(np.ones(3, bool))
        self.assertTrue(np.isfinite(precision).all())

    def test_segment_rejects_mismatched_instrument_and_length(self):
        good = self.segments[0]
        alien = scan("外来", "仪B", good.scans[0].metres, good.scans[0].features)
        with self.assertRaises(InvalidInput):
            CalibrationSegment("坏段", "仪A", (good.scans[0], alien))
        short = scan("短", "仪A", good.scans[0].metres[:-1], good.scans[0].features[:-1])
        with self.assertRaises(InvalidInput):
            CalibrationSegment("坏段", "仪A", (good.scans[0], short))

    def test_json_round_trip_preserves_support(self):
        fitted = fit_segments(self.segments, self.cal)
        restored = CalibrationSegments.from_json(fitted.to_json())
        before = fitted.models[("仪A", "仪A")]
        after = restored.models[("仪A", "仪A")]
        np.testing.assert_array_equal(before.support, after.support)
        np.testing.assert_allclose(before.shared, after.shared, atol=1e-15)
        self.assertEqual(restored.instruments, fitted.instruments)


class CorrelatedCostTest(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(11)
        self.cal = Calibration.identity(CHANNELS)
        segments = [paired_segment(rng, f"段{k}", "仪A",
                                   shared=(rng.normal(0, .05), rng.normal(0, .05), 0))
                    for k in range(5)]
        self.segments = fit_segments(segments, self.cal)
        metres = np.linspace(0, 40, 10)
        base = np.column_stack([np.sin(metres / 10), np.cos(metres / 12), metres / 40])
        self.left = scan("左", "仪A", metres, base + rng.normal(0, .02, (10, 3)))
        self.right = scan("右", "仪A", metres, base + rng.normal(0, .02, (10, 3)))
        self.cfg = Settings(radius=60, gradient=True, viterbi=True, posterior=True)

    def test_independent_path_matches_legacy_without_segments(self):
        legacy = align(self.left, self.right, self.cal, self.cfg)
        again = align(self.left, self.right, self.cal, replace(self.cfg, precision=2.0))
        np.testing.assert_array_equal(legacy.posterior, again.posterior)
        np.testing.assert_array_equal(legacy.left_gradient, again.left_gradient)

    def test_gradient_matches_finite_difference_with_masks(self):
        valid_l = np.ones((10, 3), bool); valid_l[3:5, 2] = False
        valid_r = np.ones((10, 3), bool); valid_r[2:4, 1] = False
        left = scan("左", "仪A", self.left.metres, self.left.features, valid_l)
        right = scan("右", "仪A", self.right.metres, self.right.features, valid_r)
        result = align(left, right, self.cal, self.cfg, self.segments)
        h = 1e-6
        worst = 0.0
        for side, source in (("left", left), ("right", right)):
            for i in range(source.count):
                for j in range(3):
                    if not source.valid[i, j]:
                        continue
                    def energy(sign):
                        feats = source.features.copy()
                        feats[i, j] += sign * h
                        moved = scan(source.station, "仪A", source.metres, feats, source.valid)
                        pair = (moved, right) if side == "left" else (left, moved)
                        return align(*pair, self.cal,
                                     replace(self.cfg, gradient=False), self.segments).energy
                    numeric = (energy(1) - energy(-1)) / (2 * h)
                    analytic = (result.left_gradient if side == "left"
                                else result.right_gradient)[i, j]
                    worst = max(worst, abs(numeric - analytic))
        self.assertLess(worst, 1e-5)

    def test_one_sided_channel_does_not_participate(self):
        valid_r = np.ones((10, 3), bool); valid_r[:, 2] = False
        right = scan("右", "仪A", self.right.metres, self.right.features, valid_r)
        result = align(self.left, right, self.cal, self.cfg, self.segments)
        # 右侧缺失列的梯度恒为零，且该格支持只统计共同有效列。
        self.assertTrue(np.all(result.right_gradient[:, 2] == 0))
        self.assertTrue(np.isfinite(result.evidence.calibration_support).all())

    def test_different_instrument_falls_back_to_independent_support(self):
        right = scan("右", "备机", self.right.metres, self.right.features)
        result = align(self.left, right, self.cal, self.cfg, self.segments)
        self.assertEqual(result.status, "aligned")
        self.assertEqual(float(result.evidence.calibration_support.max()), 0.0)

    def test_near_collinear_precision_is_stable(self):
        vec = np.array([1.0, 0.99999999, 0.0])
        shared = np.outer(vec, vec) + np.eye(3) * 1e-15
        model = PairModel(CHANNELS, np.ones(3), shared, np.full((3, 3), 10), 1.0, 0.6)
        precision = model.precision_matrix(np.ones(3, bool))
        self.assertTrue(np.isfinite(precision).all())
        self.assertLess(np.linalg.cond(precision), 1e6)


class TemplateAndReportTest(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(3)
        self.cal = Calibration.identity(CHANNELS)
        full = [paired_segment(rng, f"段{k}", "仪A",
                               shared=(rng.normal(0, .05), rng.normal(0, .05), 0))
                for k in range(4)]
        self.segments = fit_segments(full, self.cal)
        metres = np.linspace(0, 60, 14)
        base = np.column_stack([np.sin(metres / 10), np.cos(metres / 12), metres / 60])
        self.anchor = scan("锚", "仪A", metres, base + rng.normal(0, .02, (14, 3)))
        self.examples = (
            Example(scan("例1", "仪A", metres, base + rng.normal(0, .02, (14, 3)))),
            Example(scan("例2", "备机", metres, base + rng.normal(0, .02, (14, 3)))),
        )
        self.cfg = Settings(radius=80, gradient=True, viterbi=True)
        self.options = FitOptions(iterations=4)

    def test_unsupported_exclusive_channel_is_frozen_in_template(self):
        stripped = []
        for seg in self.segments.segments:
            scans = []
            for source in seg.scans:
                valid = source.valid.copy()
                valid[:, 2] = False
                scans.append(scan(source.station, "仪A", source.metres, source.features, valid))
            stripped.append(CalibrationSegment(seg.label, "仪A", tuple(scans)))
        only_same = (Example(self.examples[0].scan),)
        fitted = fit_template(self.anchor, only_same, self.cal, self.cfg, self.options,
                              segments=fit_segments(stripped, self.cal))
        delta = np.abs(fitted.profile.features - self.anchor.features)
        self.assertEqual(float(delta[:, 2].max()), 0.0)
        self.assertGreater(float(delta[:, 0].max()), 0.0)

    def test_report_covers_path_gradient_and_weighted_fit(self):
        report = calibration_report(self.anchor, self.examples[0].scan, self.cal,
                                    self.segments, self.cfg, self.examples, self.options)
        self.assertIn("alignment", report)
        self.assertIn("template", report)
        self.assertIsNotNone(report["alignment"]["energy_delta"])
        self.assertTrue(report["alignment"]["left_gradient"]["available"])
        self.assertTrue(report["template"]["frozen_coordinates_unchanged"])

    def test_artifact_round_trip_replays_correlated_run(self):
        import tempfile
        from pathlib import Path
        job = Job(self.anchor, self.examples[0].scan, self.cal, self.cfg, self.segments)
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "run.npz"
            save(path, job, job.run())
            artifact = load(path)
            self.assertIn("calibration_support", artifact.matrices)
            self.assertTrue(replay(artifact)["consistent"])


class TransectInstrumentTest(unittest.TestCase):
    def test_instrument_defaults_empty_and_round_trips(self):
        plain = scan("无仪器", "", [0, 1], [[0.1, 0.2, 0.3], [0.4, 0.5, 0.6]])
        self.assertEqual(plain.instrument, "")
        self.assertNotIn("instrument", plain.to_json())
        tagged = scan("有仪器", "仪A", [0, 1], [[0.1, 0.2, 0.3], [0.4, 0.5, 0.6]])
        self.assertEqual(Transect.from_json(tagged.to_json()).instrument, "仪A")

    def test_fallback_model_has_no_correlation_support(self):
        model = fallback_model(Calibration.identity(CHANNELS))
        self.assertEqual(model.support.max(), 0)
        self.assertEqual(np.count_nonzero(model.shared), 0)


if __name__ == "__main__":
    unittest.main()
