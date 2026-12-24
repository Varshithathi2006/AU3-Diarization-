import unittest
from unittest.mock import patch

import numpy as np

from au3.model_service import JobStore
from au3.overlap import OverlapRegion, restrict_overlaps
from au3.trained_vad import load_trained_vad
from au3.types import Segment


class UploadPolicy(unittest.TestCase):
    def test_overlap_cannot_create_speech_in_silence(self):
        self.assertEqual(restrict_overlaps([OverlapRegion(0, 1)], []), [])

    def test_count_preserved_across_activity_gap(self):
        speech = [Segment("speech", 0, 1), Segment("speech", 2, 3)]
        self.assertEqual(restrict_overlaps([OverlapRegion(.5, 2.5, 3)], speech),
                         [OverlapRegion(.5, 1, 3), OverlapRegion(2, 2.5, 3)])

    def test_upload_threshold_and_explicit_override(self):
        vad = load_trained_vad()
        with patch.object(type(vad), "probabilities", return_value=np.full(100, .8)):
            x = np.zeros(16000)
            self.assertFalse(vad.segments(x, 16000))
            self.assertTrue(vad.segments(x, 16000, threshold=.6))

    def test_busy_slot_released_after_error(self):
        store = JobStore()
        job = store.create()
        self.assertIsNone(store.create())
        job.status = "error"
        self.assertIsNotNone(store.create())

    def test_expired_results_pruned_on_access(self):
        store = JobStore()
        job = store.create()
        job.status = "done"
        job.finished_at = 100
        with patch("au3.model_service.time.monotonic", return_value=3701):
            self.assertIsNone(store.get(job.job_id))


class SpeakerSplit(unittest.TestCase):
    def test_evaluated_speakers_excluded_from_training_and_tuning(self):
        from pathlib import Path
        import json
        import pyarrow.parquet as parquet

        root = Path(__file__).resolve().parents[1]
        folder = root / "data/ami/sdm"
        validation = folder / "validation/0000.parquet"
        test = folder / "test/0000.parquet"
        if not (test.is_file() and validation.is_file()):
            self.skipTest("both AMI parquet files required")
        split = json.loads((root / "models/vad_tcn_metrics.json").read_text())["split"]
        columns = ["audio.path", "speakers"]
        rows = parquet.read_table(validation, columns=columns).to_pylist()
        by_name = {r["path"].split(".")[0]: set(r["speakers"]) for r in rows}
        held_out = parquet.read_table(test, columns=columns).slice(0, 3).to_pylist()
        self.assertEqual(len(held_out), 3)
        codes = set().union(*(r["speakers"] for r in held_out))
        self.assertTrue(codes)
        for meeting in split["train"] + split["tune"]:
            self.assertTrue(codes.isdisjoint(by_name[meeting]), meeting)
