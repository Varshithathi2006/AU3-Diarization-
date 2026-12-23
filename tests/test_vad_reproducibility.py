"""Reproducibility checks for VAD split, checkpoint, and scoring."""

from __future__ import annotations

import importlib.util
import json
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import evaluate_energy_baseline  # noqa: E402
import train_vad  # noqa: E402
from au3.der import speech_activity_error_rate  # noqa: E402
from au3.features import FeatureConfig  # noqa: E402
from au3.trained_vad import load_trained_vad  # noqa: E402
from au3.types import Segment  # noqa: E402
from au3.vad import VadConfig  # noqa: E402


class TestVadReproducibility(unittest.TestCase):
    def test_meeting_splits_exclude_tune_and_held_out_test_meetings(self) -> None:
        metrics_path = ROOT / "models" / "vad_tcn_metrics.json"
        metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
        train = set(train_vad.TRAIN_MEETINGS)
        tune = set(train_vad.TUNE_MEETINGS)
        test_results = json.loads(
            (ROOT / "results" / "test.json").read_text(encoding="utf-8")
        )
        test = {
            Path(entry["audio_path"]).name.split(".", 1)[0]
            for entry in test_results["meetings"].values()
        }

        self.assertTrue(train)
        self.assertTrue(tune)
        self.assertTrue(train.isdisjoint(tune))
        self.assertTrue(train.isdisjoint(test))
        self.assertTrue(tune.isdisjoint(test))
        self.assertEqual(set(metrics["split"]["train"]), train)
        self.assertEqual(set(metrics["split"]["tune"]), tune)

    @unittest.skipUnless(
        (ROOT / "data" / "ami" / "sdm" / "validation" / "0000.parquet").is_file()
        and importlib.util.find_spec("pyarrow"),
        "validation parquet and pyarrow are required for speaker-code verification",
    )
    def test_speaker_codes_are_disjoint_in_validation_annotations(self) -> None:
        import pyarrow.parquet as pq

        parquet = ROOT / "data" / "ami" / "sdm" / "validation" / "0000.parquet"
        rows = pq.read_table(
            parquet, columns=["audio.path", "speakers"]
        ).to_pylist()
        speakers_by_meeting = {
            row["path"].split(".", 1)[0]: set(row["speakers"])
            for row in rows
        }
        train_speakers = set().union(
            *(speakers_by_meeting[name] for name in train_vad.TRAIN_MEETINGS)
        )
        tune_speakers = set().union(
            *(speakers_by_meeting[name] for name in train_vad.TUNE_MEETINGS)
        )

        self.assertTrue(train_speakers)
        self.assertTrue(tune_speakers)
        self.assertTrue(train_speakers.isdisjoint(tune_speakers))

    def test_training_checkpoint_loads_with_recorded_selection(self) -> None:
        checkpoint = ROOT / "models" / "vad_tcn.npz"
        metrics = json.loads(
            (ROOT / "models" / "vad_tcn_metrics.json").read_text(encoding="utf-8")
        )
        vad = load_trained_vad(checkpoint)

        self.assertEqual(vad.version, metrics["model"])
        self.assertEqual(vad.threshold, metrics["chosen_config"]["threshold"])
        self.assertEqual(vad.metadata["trained_on"], list(train_vad.TRAIN_MEETINGS))
        self.assertEqual(vad.metadata["tuned_on"], list(train_vad.TUNE_MEETINGS))
        self.assertEqual(metrics["weights_file"], checkpoint.name)
        self.assertEqual(metrics["weights_bytes"], checkpoint.stat().st_size)
        self.assertEqual(metrics["best_epoch"], vad.metadata["best_epoch"])
        self.assertLess(metrics["numpy_vs_torch_max_logit_diff"], 1e-4)

    def test_energy_baseline_default_matches_reported_validation_offset(self) -> None:
        args = evaluate_energy_baseline.build_parser().parse_args([])
        baseline = json.loads(
            (ROOT / "models" / "energy_baseline_validation.json").read_text(
                encoding="utf-8"
            )
        )

        self.assertEqual(args.offset_db, [5.0])
        self.assertEqual(evaluate_energy_baseline.DEFAULT_OFFSET_DB, 5.0)
        self.assertEqual(
            baseline["configuration"]["offset_db"], [args.offset_db[0]]
        )
        scored_meetings = {
            Path(path).name.split(".", 1)[0]
            for path in baseline["per_meeting"]["5.0"]
        }
        self.assertEqual(scored_meetings, set(train_vad.TUNE_MEETINGS))
        self.assertEqual(baseline["configuration"]["noise_percentile"], 10.0)
        self.assertEqual(baseline["configuration"]["hop_ms"], VadConfig.hop_ms)
        self.assertEqual(FeatureConfig().hop_ms, VadConfig.hop_ms)
        self.assertEqual(
            baseline["pooled"]["5.0"]["0.25"]["vad_error_rate"], 0.237
        )

    def test_activity_evaluators_share_collar_and_error_calculation(self) -> None:
        reference = [Segment("speech", 0.0, 1.0)]
        meeting = {
            "duration_s": 1.0,
            "ref_starts": np.array([0.0]),
            "ref_ends": np.array([1.0]),
        }
        trained = train_vad.score_probabilities(
            {"tune": meeting},
            {"tune": np.zeros(100, dtype=np.float32)},
            threshold=0.5,
            post=VadConfig(),
        )["per_meeting"]["tune"]
        baseline = speech_activity_error_rate(reference, [])

        self.assertEqual(baseline.collar_s, 0.25)
        self.assertTrue(baseline.score_overlap)
        self.assertEqual(trained["missed_rate"], round(baseline.missed_rate, 4))
        self.assertEqual(
            trained["false_alarm_rate"], round(baseline.false_alarm_rate, 4)
        )
        self.assertEqual(trained["vad_error_rate"], round(baseline.der, 4))

    def test_training_and_baseline_refuse_test_parquet_paths(self) -> None:
        test_path = "data/ami/sdm/test/0000.parquet"
        with patch.object(sys, "argv", ["train_vad.py", "--parquet", test_path]):
            with self.assertRaises(SystemExit):
                train_vad.main()
        with patch.object(
            sys,
            "argv",
            ["evaluate_energy_baseline.py", "--parquet", test_path],
        ):
            with self.assertRaises(SystemExit):
                evaluate_energy_baseline.main()


if __name__ == "__main__":
    unittest.main()
