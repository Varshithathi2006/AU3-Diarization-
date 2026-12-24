import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from au3 import speaker as speaker_module
from scripts import evaluate_diarization
from au3.types import Segment


class TestOracleSpeechRegions(unittest.TestCase):
    def test_merges_overlapping_adjacent_and_keeps_separated_regions(self):
        reference = [
            Segment("A", 1.0, 4.0),
            Segment("B", 3.0, 6.0),
            Segment("A", 6.0, 7.0),
            Segment("B", 8.0, 10.0),
        ]

        regions = evaluate_diarization.oracle_speech_regions(reference)

        self.assertEqual(
            regions,
            [
                Segment("ORACLE_SPEECH", 1.0, 7.0),
                Segment("ORACLE_SPEECH", 8.0, 10.0),
            ],
        )
        self.assertFalse(
            {region.speaker for region in regions}
            & {segment.speaker for segment in reference}
        )

    def test_oracle_regions_ignore_speaker_ids(self):
        reference = [
            Segment("speaker-A", 0.0, 1.0),
            Segment("speaker-B", 1.0, 3.0),
        ]
        relabelled = [
            Segment("same-anonymous-label", 0.0, 1.0),
            Segment("same-anonymous-label", 1.0, 3.0),
        ]

        self.assertEqual(
            evaluate_diarization.oracle_speech_regions(reference),
            evaluate_diarization.oracle_speech_regions(relabelled),
        )

    def test_raw_union_overlap_durations_reconcile(self):
        reference = [
            Segment("A", 0.0, 4.0),
            Segment("B", 2.0, 6.0),
        ]

        metrics = evaluate_diarization.reference_duration_metrics(
            reference, collar_s=0.0
        )

        self.assertLessEqual(
            metrics["union_speech_duration_s"],
            metrics["raw_annotated_speaker_time_s"],
        )
        self.assertGreaterEqual(metrics["overlapping_speaker_time_s"], 0.0)
        self.assertAlmostEqual(metrics["raw_annotated_speaker_time_s"], 8.0)
        self.assertAlmostEqual(metrics["union_speech_duration_s"], 6.0)
        self.assertAlmostEqual(metrics["overlapping_speaker_time_s"], 2.0)
        self.assertAlmostEqual(
            metrics["raw_annotated_speaker_time_s"],
            metrics["union_speech_duration_s"]
            + metrics["overlapping_speaker_time_s"],
        )

    def test_independent_binary_coverage_is_exact_and_error_free(self):
        reference = [
            Segment("A", 1.0, 4.0),
            Segment("B", 3.0, 6.0),
            Segment("A", 8.0, 10.0),
        ]
        oracle = evaluate_diarization.oracle_speech_regions(reference)

        activity = evaluate_diarization.binary_activity_metrics(
            reference, oracle
        )

        self.assertEqual(activity["reference_speech_duration_s"], 7.0)
        self.assertEqual(activity["oracle_speech_duration_s"], 7.0)
        self.assertEqual(activity["oracle_speech_coverage_s"], 7.0)
        self.assertEqual(activity["speech_activity_missed_s"], 0.0)
        self.assertEqual(activity["speech_activity_false_alarm_s"], 0.0)

    def test_independent_binary_comparison_detects_activity_errors(self):
        reference = [Segment("A", 0.0, 2.0)]
        shifted_oracle = [Segment("ORACLE_SPEECH", 0.5, 2.5)]

        activity = evaluate_diarization.binary_activity_metrics(
            reference, shifted_oracle
        )

        self.assertEqual(activity["oracle_speech_coverage_s"], 1.5)
        self.assertEqual(activity["speech_activity_missed_s"], 0.5)
        self.assertEqual(activity["speech_activity_false_alarm_s"], 0.5)

    def test_perfect_binary_coverage_has_no_activity_false_alarm(self):
        reference = [
            Segment("A", 1.0, 4.0),
            Segment("B", 3.0, 6.0),
            Segment("A", 8.0, 10.0),
        ]
        regions = evaluate_diarization.oracle_speech_regions(reference)

        diagnostics = evaluate_diarization.oracle_diagnostics(
            reference, regions, [], collar_s=0.0
        )

        self.assertEqual(diagnostics["reference_speech_duration_s"], 7.0)
        self.assertEqual(diagnostics["oracle_speech_coverage_s"], 7.0)
        self.assertEqual(diagnostics["oracle_speech_coverage_rate"], 1.0)
        self.assertEqual(diagnostics["oracle_speech_region_count"], 2)
        self.assertEqual(diagnostics["speech_activity_false_alarm_s"], 0.0)

    def test_single_hypothesis_speaker_still_misses_overlap_speaker_time(self):
        reference = [
            Segment("A", 0.0, 2.0),
            Segment("B", 1.0, 3.0),
        ]
        regions = evaluate_diarization.oracle_speech_regions(reference)
        hypothesis = [Segment("SPEAKER_00", 0.0, 3.0)]

        diagnostics = evaluate_diarization.oracle_diagnostics(
            reference, regions, hypothesis, collar_s=0.0
        )

        self.assertEqual(diagnostics["missed_speaker_time_non_overlap_s"], 0.0)
        self.assertEqual(diagnostics["missed_speaker_time_overlap_s"], 1.0)
        self.assertEqual(diagnostics["missed_speaker_time_total_s"], 1.0)
        self.assertEqual(diagnostics["der_missed_s"], 1.0)
        self.assertEqual(diagnostics["speech_activity_missed_s"], 0.0)
        self.assertEqual(diagnostics["speech_activity_false_alarm_s"], 0.0)

    def test_missed_diagnostics_match_der_with_boundary_collar(self):
        reference = [
            Segment("A", 1.0, 4.0),
            Segment("B", 3.0, 6.0),
            Segment("A", 8.0, 10.0),
        ]
        regions = evaluate_diarization.oracle_speech_regions(reference)
        hypothesis = [
            Segment("X", 0.8, 4.5),
            Segment("Y", 5.0, 5.5),
        ]

        diagnostics = evaluate_diarization.oracle_diagnostics(
            reference, regions, hypothesis
        )
        official = evaluate_diarization.diarization_error_rate(
            reference, hypothesis, collar=evaluate_diarization.DER_COLLAR_S
        )

        self.assertAlmostEqual(
            diagnostics["missed_speaker_time_total_s"], official.missed_s
        )

    def test_collar_adjusted_denominator_is_reported_separately(self):
        reference = [
            Segment("A", 0.0, 3.0),
            Segment("B", 2.0, 5.0),
        ]

        metrics = evaluate_diarization.reference_duration_metrics(reference)
        official = evaluate_diarization.diarization_error_rate(
            reference, [], collar=evaluate_diarization.DER_COLLAR_S
        )

        self.assertAlmostEqual(metrics["raw_annotated_speaker_time_s"], 6.0)
        self.assertAlmostEqual(metrics["union_speech_duration_s"], 5.0)
        self.assertAlmostEqual(metrics["overlapping_speaker_time_s"], 1.0)
        self.assertAlmostEqual(metrics["collar_adjusted_total_ref_s"], 4.0)
        self.assertAlmostEqual(
            metrics["collar_adjusted_total_ref_s"], official.total_ref_s
        )
        self.assertNotEqual(
            metrics["collar_adjusted_total_ref_s"],
            metrics["union_speech_duration_s"],
        )

    def test_evaluate_passes_only_oracle_regions_with_frozen_settings(self):
        reference_row = {
            "timestamps_start": [0.0, 1.0],
            "timestamps_end": [2.0, 3.0],
            "speakers": ["A", "B"],
            "audio": {"path": "meeting.wav", "bytes": b"audio"},
        }

        class FakeVad:
            def segments(self, _waveform, _sample_rate):
                return [Segment("speech", 0.0, 3.0)]

        embedder = object()
        with (
            patch.object(evaluate_diarization, "load_trained_vad", return_value=FakeVad()),
            patch.object(evaluate_diarization, "ECAPAEmbedder", return_value=embedder),
            patch.object(
                evaluate_diarization,
                "iter_meetings",
                return_value=iter(
                    [("meeting-1", "meeting.wav", reference_row)]
                ),
            ),
            patch.object(
                evaluate_diarization,
                "decode_wav_bytes",
                return_value=(np.zeros(48_000, dtype=np.float32), 16_000),
            ),
            patch.object(
                evaluate_diarization,
                "diarize",
                return_value=[Segment("SPEAKER_00", 0.0, 3.0)],
            ) as diarize,
        ):
            evaluate_diarization.evaluate(
                Path("unused.parquet"),
                [],
                1.5,
                0.75,
                0.9,
                include_oracle=True,
                first_n=1,
            )

        self.assertEqual(diarize.call_count, 2)
        oracle_call = diarize.call_args_list[1]
        self.assertEqual(
            oracle_call.args[2],
            [Segment("ORACLE_SPEECH", 0.0, 3.0)],
        )
        self.assertEqual(
            oracle_call.kwargs,
            {
                "embedder": embedder,
                "window_s": 1.5,
                "hop_s": 0.75,
                "distance_threshold": 0.9,
                "overlap_regions": [],
            },
        )

    def test_oracle_uses_the_same_window_embedding_cluster_and_score_path(self):
        reference_row = {
            "timestamps_start": [0.0, 1.0],
            "timestamps_end": [1.0, 3.0],
            "speakers": ["A", "B"],
            "audio": {"path": "meeting.wav", "bytes": b"audio"},
        }

        class FakeVad:
            def segments(self, _waveform, _sample_rate):
                return [Segment("speech", 0.0, 1.0)]

        class RecordingEmbedder:
            def __init__(self):
                self.crop_lengths = []

            def embed_batch(self, audios):
                self.crop_lengths.append([audio.size for audio in audios])
                return np.tile(
                    np.array([[1.0, 0.0]], dtype=np.float32),
                    (len(audios), 1),
                )

        embedder = RecordingEmbedder()
        waveform = np.zeros(48_000, dtype=np.float32)
        with (
            patch.object(
                evaluate_diarization, "load_trained_vad", return_value=FakeVad()
            ),
            patch.object(
                evaluate_diarization, "ECAPAEmbedder", return_value=embedder
            ),
            patch.object(
                evaluate_diarization,
                "iter_meetings",
                return_value=iter(
                    [("meeting-1", "meeting.wav", reference_row)]
                ),
            ),
            patch.object(
                evaluate_diarization,
                "decode_wav_bytes",
                return_value=(waveform, 16_000),
            ),
            patch.object(
                evaluate_diarization,
                "diarize",
                wraps=evaluate_diarization.diarize,
            ) as diarize,
            patch.object(
                speaker_module,
                "make_windows",
                wraps=speaker_module.make_windows,
            ) as make_windows,
            patch.object(
                speaker_module,
                "cluster_embeddings",
                wraps=speaker_module.cluster_embeddings,
            ) as cluster_embeddings,
            patch.object(
                evaluate_diarization,
                "diarization_error_rate",
                wraps=evaluate_diarization.diarization_error_rate,
            ) as der,
        ):
            result = evaluate_diarization.evaluate(
                Path("unused.parquet"),
                [],
                2.0,
                2.0,
                0.9,
                include_oracle=True,
                first_n=1,
            )

        self.assertEqual(diarize.call_count, 2)
        full_call, oracle_call = diarize.call_args_list
        self.assertEqual(full_call.args[2], [Segment("speech", 0.0, 1.0)])
        self.assertEqual(
            oracle_call.args[2],
            [Segment("ORACLE_SPEECH", 0.0, 3.0)],
        )
        self.assertIs(full_call.kwargs["embedder"], embedder)
        self.assertIs(oracle_call.kwargs["embedder"], embedder)
        self.assertEqual(
            [
                (
                    call.kwargs["window_s"],
                    call.kwargs["hop_s"],
                    call.kwargs["distance_threshold"],
                )
                for call in (full_call, oracle_call)
            ],
            [(2.0, 2.0, 0.9), (2.0, 2.0, 0.9)],
        )

        self.assertEqual(make_windows.call_count, 2)
        self.assertEqual(
            make_windows.call_args_list[0].args[2],
            [Segment("speech", 0.0, 1.0)],
        )
        self.assertEqual(
            make_windows.call_args_list[1].args[2],
            [Segment("ORACLE_SPEECH", 0.0, 3.0)],
        )
        self.assertEqual(embedder.crop_lengths, [[16_000], [32_000, 32_000]])

        self.assertEqual(cluster_embeddings.call_count, 2)
        self.assertTrue(
            all(
                len(call.args) == 2 and not call.kwargs
                for call in cluster_embeddings.call_args_list
            )
        )
        self.assertEqual(der.call_count, 3)
        self.assertTrue(
            all(
                call.kwargs
                == {"collar": 0.25, "score_overlap": True}
                for call in der.call_args_list
            )
        )
        self.assertEqual(
            result["scoring"], {"collar_s": 0.25, "score_overlap": True}
        )
        self.assertEqual(
            result["meetings"]["meeting-1"]["perfect_speech_boundaries"][
                "speaker_count_estimate"
            ],
            1,
        )


if __name__ == "__main__":
    unittest.main()
