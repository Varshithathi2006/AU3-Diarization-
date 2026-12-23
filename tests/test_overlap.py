from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from au3.der import diarization_error_rate, overlap_detection_metrics
from au3.overlap import (
    CHANNELS,
    OverlapDetector,
    OverlapRegion,
    load_overlap_detector,
    probabilities_to_regions,
    speaker_count_labels,
)
from au3.types import Segment


def random_weights(seed: int = 3) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)
    weights = {
        "w0": rng.normal(0, 0.02, (CHANNELS, 40, 5)).astype(np.float32),
        "b0": np.zeros(CHANNELS, dtype=np.float32),
        "head_w": rng.normal(0, 0.02, (4, CHANNELS, 1)).astype(np.float32),
        "head_b": np.zeros(4, dtype=np.float32),
    }
    for index in (1, 2, 3):
        weights[f"w{index}"] = rng.normal(
            0, 0.02, (CHANNELS, CHANNELS, 5)
        ).astype(np.float32)
        weights[f"b{index}"] = np.zeros(CHANNELS, dtype=np.float32)
    return weights


class TestOverlapFrameModel(unittest.TestCase):
    def test_frame_labels_distinguish_single_two_and_three_speakers(self):
        labels = speaker_count_labels(
            60,
            [
                Segment("A", 0.0, 0.45),
                Segment("A", 0.2, 0.5),
                Segment("B", 0.1, 0.35),
                Segment("C", 0.15, 0.25),
            ],
        )

        self.assertEqual(labels[5], 1)
        self.assertEqual(labels[15], 3)
        self.assertEqual(labels[30], 2)
        self.assertEqual(labels[55], 0)

    def test_empty_annotations_and_frames(self):
        self.assertEqual(len(speaker_count_labels(0, [])), 0)
        np.testing.assert_array_equal(
            speaker_count_labels(20, []), np.zeros(20, dtype=np.uint8)
        )

    def test_two_and_three_speaker_regions_have_timestamps_and_counts(self):
        probabilities = np.zeros((80, 4), dtype=np.float32)
        probabilities[:, 0] = 1.0
        probabilities[10:30] = [0.0, 0.0, 1.0, 0.0]
        probabilities[45:70] = [0.0, 0.0, 0.0, 1.0]

        regions = probabilities_to_regions(
            probabilities, 0.8, threshold=0.5, min_duration_s=0.08, min_gap_s=0
        )

        self.assertEqual(len(regions), 2)
        self.assertEqual(regions[0], OverlapRegion(0.1, 0.3, 2))
        self.assertAlmostEqual(regions[1].start, 0.45)
        self.assertAlmostEqual(regions[1].end, 0.7)
        self.assertEqual(regions[1].speaker_count, 3)

    def test_short_regions_are_dropped_and_small_gaps_can_merge(self):
        probabilities = np.zeros((60, 4), dtype=np.float32)
        probabilities[:, 0] = 1.0
        probabilities[10:12] = [0.0, 0.0, 1.0, 0.0]
        probabilities[20:30] = [0.0, 0.0, 1.0, 0.0]
        probabilities[32:42] = [0.0, 0.0, 0.0, 1.0]

        regions = probabilities_to_regions(
            probabilities, 0.6, threshold=0.5, min_duration_s=0.08
        )

        self.assertEqual(len(regions), 1)
        self.assertAlmostEqual(regions[0].start, 0.2)
        self.assertAlmostEqual(regions[0].end, 0.42)

    def test_empty_audio_and_silence_have_no_overlap(self):
        detector = OverlapDetector(random_weights(), {})
        self.assertEqual(detector.probabilities(np.empty(0), 16000).shape, (0, 4))
        silence = np.zeros(16000, dtype=np.float32)
        self.assertEqual(detector.regions(silence, 16000), [])

    def test_model_probabilities_are_finite_and_sum_to_one(self):
        detector = OverlapDetector(random_weights(), {})
        audio = np.random.default_rng(2).normal(0, 0.1, 32000).astype(np.float32)

        probabilities = detector.probabilities(audio, 16000)

        self.assertEqual(probabilities.shape, (198, 4))
        self.assertTrue(np.all(np.isfinite(probabilities)))
        np.testing.assert_allclose(probabilities.sum(axis=1), 1.0, atol=1e-6)

    def test_model_checkpoint_round_trip(self):
        metadata = {"version": "test-overlap", "threshold": 0.42}
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "overlap.npz"
            np.savez_compressed(
                path,
                **random_weights(),
                metadata=np.array(json.dumps(metadata)),
            )

            loaded = load_overlap_detector(path)

        self.assertEqual(loaded.version, "test-overlap")
        self.assertAlmostEqual(loaded.threshold, 0.42)

    def test_invalid_overlap_region_is_rejected(self):
        with self.assertRaises(ValueError):
            OverlapRegion(2.0, 1.0)
        with self.assertRaises(ValueError):
            OverlapRegion(0.0, 1.0, 1)


class TestOverlapEvaluation(unittest.TestCase):
    def test_overlap_only_der_scores_only_reference_overlap(self):
        reference = [
            Segment("A", 0.0, 3.0),
            Segment("B", 1.0, 2.0),
        ]
        hypothesis = [Segment("X", 0.0, 3.0)]

        result = diarization_error_rate(
            reference, hypothesis, collar=0, overlap_only=True
        )

        self.assertEqual(result.total_ref_s, 2.0)
        self.assertEqual(result.missed_s, 1.0)
        self.assertEqual(result.der, 0.5)

    def test_detection_precision_recall_f1_use_time_and_shared_collar(self):
        reference = [
            Segment("A", 0.0, 3.0),
            Segment("B", 1.0, 2.0),
        ]
        prediction = [Segment("overlap", 1.0, 2.0)]

        metrics = overlap_detection_metrics(reference, prediction, collar=0)

        self.assertEqual(metrics["precision"], 1.0)
        self.assertEqual(metrics["recall"], 1.0)
        self.assertEqual(metrics["f1"], 1.0)
        self.assertEqual(metrics["true_positive_s"], 1.0)

    def test_overlap_detection_false_alarm_and_miss(self):
        reference = [
            Segment("A", 0.0, 3.0),
            Segment("B", 1.0, 2.0),
        ]
        prediction = [Segment("overlap", 0.0, 1.0)]

        metrics = overlap_detection_metrics(reference, prediction, collar=0)

        self.assertEqual(metrics["precision"], 0.0)
        self.assertEqual(metrics["recall"], 0.0)
        self.assertEqual(metrics["false_positive_s"], 1.0)
        self.assertEqual(metrics["false_negative_s"], 1.0)

    def test_reference_overlap_episodes_merge_consecutive_active_sets(self):
        from scripts.evaluate_overlap_diarization import (
            _reference_overlap_regions,
            clip_reference,
        )

        regions = _reference_overlap_regions(
            [
                Segment("A", 0.0, 3.0),
                Segment("B", 1.0, 2.0),
                Segment("C", 2.0, 2.5),
            ]
        )

        self.assertEqual(regions, [Segment("overlap", 1.0, 2.5)])
        self.assertEqual(
            clip_reference(
                [Segment("A", 0.0, 3.0), Segment("B", 2.0, 5.0)],
                2.5,
            ),
            [Segment("A", 0.0, 2.5), Segment("B", 2.0, 2.5)],
        )


if __name__ == "__main__":
    unittest.main()
