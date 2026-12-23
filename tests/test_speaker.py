import unittest

import numpy as np

from au3.speaker import (
    SpeakerWindow,
    cluster_embeddings,
    cluster_embeddings_many,
    diarize,
    make_windows,
    windows_to_segments,
)
from au3.overlap import OverlapRegion
from au3.types import Segment


class DirectionEmbedder:
    def embed(self, audio):
        if float(np.mean(audio)) < 0:
            return np.array([0.0, 1.0], dtype=np.float32)
        return np.array([1.0, 0.0], dtype=np.float32)


class BatchDirectionEmbedder(DirectionEmbedder):
    def __init__(self):
        self.batch_sizes = []

    def embed_batch(self, audios):
        self.batch_sizes.append(len(audios))
        return np.stack([self.embed(audio) for audio in audios])


class ThreeSpeakerEmbedder:
    def embed(self, audio):
        mean = float(np.mean(audio))
        if mean < 0:
            return np.array([0.0, 1.0, 0.0], dtype=np.float32)
        if mean < 0.5:
            return np.array([0.0, 0.0, 1.0], dtype=np.float32)
        return np.array([1.0, 0.0, 0.0], dtype=np.float32)


class TestSpeakerClustering(unittest.TestCase):
    def test_estimates_two_distinct_clusters(self):
        embeddings = np.array(
            [[1.0, 0.0], [0.99, 0.01], [0.0, 1.0], [0.01, 0.99]]
        )
        labels = cluster_embeddings(embeddings, distance_threshold=0.2)
        self.assertEqual(len(set(labels)), 2)
        self.assertEqual(labels[0], labels[1])
        self.assertEqual(labels[2], labels[3])
        self.assertNotEqual(labels[0], labels[2])

    def test_estimates_speaker_count_from_embeddings_without_count_input(self):
        embeddings = np.array(
            [
                [1.0, 0.0, 0.0],
                [0.99, 0.01, 0.0],
                [0.0, 1.0, 0.0],
                [0.01, 0.99, 0.0],
                [0.0, 0.0, 1.0],
                [0.0, 0.01, 0.99],
            ]
        )
        labels = cluster_embeddings(embeddings, distance_threshold=0.2)
        self.assertEqual(len(set(labels)), 3)

    def test_supported_linkage_methods_are_deterministic(self):
        embeddings = np.array(
            [
                [1.0, 0.0],
                [0.99, 0.01],
                [0.0, 1.0],
                [0.01, 0.99],
                [-1.0, 0.0],
                [-0.99, 0.01],
            ]
        )
        for method in ("average", "complete"):
            first = cluster_embeddings(
                embeddings, 0.2, linkage_method=method
            )
            second = cluster_embeddings(
                embeddings, 0.2, linkage_method=method
            )
            np.testing.assert_array_equal(first, second)
            self.assertEqual(len(set(first)), 3)

    def test_unsupported_linkage_method_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "linkage_method"):
            cluster_embeddings(
                np.array([[1.0, 0.0], [0.0, 1.0]]),
                0.2,
                linkage_method="ward",
            )

    def test_rejects_bad_embeddings_and_threshold(self):
        with self.assertRaises(ValueError):
            cluster_embeddings(np.zeros((2, 3)), 0.4)
        with self.assertRaises(ValueError):
            cluster_embeddings(np.ones((2, 3)), 0.0)

    def test_multiple_threshold_cuts_match_individual_clustering(self):
        embeddings = np.array(
            [[1.0, 0.0], [0.99, 0.01], [0.0, 1.0], [0.01, 0.99]]
        )
        thresholds = (0.1, 0.4, 0.8)
        many = cluster_embeddings_many(embeddings, thresholds)
        for threshold in thresholds:
            np.testing.assert_array_equal(
                many[threshold], cluster_embeddings(embeddings, threshold)
            )

    def test_diarize_assigns_speakers_and_clips_to_speech(self):
        sample_rate = 16000
        waveform = np.concatenate(
            [
                np.ones(sample_rate * 2, dtype=np.float32),
                np.zeros(sample_rate // 2, dtype=np.float32),
                -np.ones(sample_rate * 2, dtype=np.float32),
            ]
        )
        regions = [
            Segment("speech", 0.0, 2.0),
            Segment("speech", 2.5, 4.5),
        ]
        segments = diarize(
            waveform,
            sample_rate,
            regions,
            embedder=DirectionEmbedder(),
            window_s=1.0,
            hop_s=1.0,
            distance_threshold=0.2,
        )
        self.assertEqual({segment.speaker for segment in segments},
                         {"SPEAKER_00", "SPEAKER_01"})
        self.assertAlmostEqual(segments[0].start, 0.0)
        self.assertAlmostEqual(segments[0].end, 2.0)
        self.assertAlmostEqual(segments[-1].start, 2.5)
        self.assertAlmostEqual(segments[-1].end, 4.5)

    def test_empty_speech_returns_no_segments(self):
        self.assertEqual(
            diarize(np.zeros(16000), 16000, [], embedder=DirectionEmbedder()),
            [],
        )

    def test_short_speech_region_is_embedded_as_is(self):
        windows = make_windows(
            np.ones(1600, dtype=np.float32),
            16000,
            [Segment("speech", 0.0, 0.1)],
            DirectionEmbedder(),
            window_s=2.0,
            hop_s=2.0,
        )
        self.assertEqual(len(windows), 1)
        self.assertAlmostEqual(windows[0].end - windows[0].start, 0.1)

    def test_overlap_windows_are_not_used_as_clean_speaker_embeddings(self):
        windows = make_windows(
            np.ones(4 * 16000, dtype=np.float32),
            16000,
            [Segment("speech", 0.0, 4.0)],
            DirectionEmbedder(),
            window_s=0.5,
            hop_s=0.5,
            excluded_regions=[OverlapRegion(1.0, 2.0)],
        )

        self.assertTrue(
            all(window.end <= 1.0 or window.start >= 2.0 for window in windows)
        )

    def test_overlapping_windows_project_to_non_overlapping_speaker_turns(self):
        segments = windows_to_segments(
            [
                SpeakerWindow(0.0, 1.0, np.array([1.0, 0.0])),
                SpeakerWindow(0.5, 1.5, np.array([0.0, 1.0])),
            ],
            [Segment("speech", 0.0, 1.5)],
            distance_threshold=0.2,
        )
        self.assertEqual(len(segments), 2)
        self.assertAlmostEqual(segments[0].end, segments[1].start)
        self.assertLessEqual(
            max(left.end for left in segments[:-1]),
            min(right.start for right in segments[1:]),
        )

    def test_embedding_batches_are_bounded(self):
        embedder = BatchDirectionEmbedder()
        diarize(
            np.ones(16000 * 20, dtype=np.float32),
            16000,
            [Segment("speech", 0.0, 20.0)],
            embedder=embedder,
            window_s=0.25,
            hop_s=0.25,
            distance_threshold=0.2,
        )
        self.assertEqual(embedder.batch_sizes, [64, 16])

    def test_overlap_keeps_two_clean_speaker_identities_simultaneous(self):
        sample_rate = 16000
        waveform = np.concatenate(
            [
                np.ones(sample_rate, dtype=np.float32),
                np.zeros(sample_rate, dtype=np.float32),
                -np.ones(sample_rate, dtype=np.float32),
            ]
        )
        segments = diarize(
            waveform,
            sample_rate,
            [Segment("speech", 0.0, 3.0)],
            embedder=DirectionEmbedder(),
            window_s=0.5,
            hop_s=0.5,
            distance_threshold=0.2,
            overlap_regions=[OverlapRegion(1.0, 2.0, 2)],
        )

        active_at_overlap = {
            segment.speaker
            for segment in segments
            if segment.start <= 1.5 < segment.end
        }
        self.assertEqual(active_at_overlap, {"SPEAKER_00", "SPEAKER_01"})
        self.assertTrue(
            all(
                segment.end > segment.start
                and segment.start >= 0
                for segment in segments
            )
        )

    def test_overlap_without_enough_distinct_clean_speakers_is_not_fabricated(self):
        segments = diarize(
            np.ones(16000 * 2, dtype=np.float32),
            16000,
            [Segment("speech", 0.0, 2.0)],
            embedder=DirectionEmbedder(),
            window_s=0.5,
            hop_s=0.5,
            distance_threshold=0.2,
            overlap_regions=[OverlapRegion(0.5, 1.5, 2)],
        )

        active_at_overlap = {
            segment.speaker
            for segment in segments
            if segment.start <= 1.0 < segment.end
        }
        self.assertEqual(len(active_at_overlap), 1)

    def test_three_clean_speaker_identities_can_overlap_simultaneously(self):
        sample_rate = 16000
        waveform = np.concatenate(
            [
                np.ones(sample_rate // 2, dtype=np.float32),
                -np.ones(sample_rate // 2, dtype=np.float32),
                np.zeros(sample_rate, dtype=np.float32),
                np.full(sample_rate // 2, 0.3, dtype=np.float32),
                np.ones(sample_rate // 2, dtype=np.float32),
            ]
        )
        segments = diarize(
            waveform,
            sample_rate,
            [Segment("speech", 0.0, 3.0)],
            embedder=ThreeSpeakerEmbedder(),
            window_s=0.5,
            hop_s=0.5,
            distance_threshold=0.2,
            overlap_regions=[OverlapRegion(1.0, 2.0, 3)],
        )

        active_at_overlap = {
            segment.speaker
            for segment in segments
            if segment.start <= 1.5 < segment.end
        }
        self.assertEqual(
            active_at_overlap,
            {"SPEAKER_00", "SPEAKER_01", "SPEAKER_02"},
        )


if __name__ == "__main__":
    unittest.main()
