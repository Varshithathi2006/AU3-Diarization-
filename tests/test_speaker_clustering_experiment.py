import unittest

from scripts.compare_speaker_clustering import (
    _error_components_by_overlap,
    _filter_short_regions,
    _reference_overlap_regions,
)
from au3.types import Segment


class TestSpeakerClusteringExperiment(unittest.TestCase):
    def test_overlap_missed_time_is_separate_from_binary_speech_activity(self):
        reference = [
            Segment("A", 0.0, 3.0),
            Segment("B", 1.0, 4.0),
        ]
        hypothesis = [Segment("SPEAKER_00", 0.0, 4.0)]

        diagnostics = _error_components_by_overlap(reference, hypothesis)

        self.assertAlmostEqual(
            diagnostics["missed_speaker_time_overlap_s"], 1.5
        )
        self.assertAlmostEqual(
            diagnostics["missed_speaker_time_non_overlap_s"], 0.0
        )
        self.assertAlmostEqual(
            diagnostics["speaker_confusion_non_overlap_s"], 0.5
        )
        self.assertAlmostEqual(
            diagnostics["speaker_confusion_overlap_s"], 0.0
        )

    def test_overlap_regions_require_two_distinct_reference_speakers(self):
        reference = [
            Segment("A", 0.0, 2.0),
            Segment("A", 0.5, 1.5),
            Segment("B", 1.0, 3.0),
        ]

        self.assertEqual(_reference_overlap_regions(reference), [(1.0, 2.0)])

    def test_minimum_region_filter_drops_only_short_regions(self):
        regions = [
            Segment("speech", 0.0, 0.4),
            Segment("speech", 1.0, 1.5),
            Segment("speech", 2.0, 3.0),
        ]

        kept, discarded_duration_s = _filter_short_regions(regions, 0.5)

        self.assertEqual(kept, regions[1:])
        self.assertAlmostEqual(discarded_duration_s, 0.4)


if __name__ == "__main__":
    unittest.main()
