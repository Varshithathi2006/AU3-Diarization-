"""Tests for log-mel features and the trained VAD numpy forward pass."""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from au3.features import (  # noqa: E402
    FeatureConfig,
    labels_for_frames,
    log_mel,
    mel_filterbank,
)
from au3.trained_vad import (  # noqa: E402
    CHANNELS,
    TrainedVad,
    _conv1d_same,
    load_trained_vad,
    parameter_count,
    probabilities_to_segments,
)
from au3.vad import VadConfig  # noqa: E402


def _random_weights(seed: int = 0) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)
    weights = {
        "w0": rng.normal(0, 0.05, (CHANNELS, 40, 5)).astype(np.float32),
        "b0": np.zeros(CHANNELS, dtype=np.float32),
        "head_w": rng.normal(0, 0.05, (1, CHANNELS, 1)).astype(np.float32),
        "head_b": np.zeros(1, dtype=np.float32),
    }
    for i in (1, 2, 3):
        weights[f"w{i}"] = rng.normal(
            0, 0.05, (CHANNELS, CHANNELS, 5)
        ).astype(np.float32)
        weights[f"b{i}"] = np.zeros(CHANNELS, dtype=np.float32)
    return weights


class TestFeatures(unittest.TestCase):
    def test_shape_and_hop(self) -> None:
        sr = 16000
        x = np.random.default_rng(1).normal(0, 0.1, sr).astype(np.float32)
        feats = log_mel(x, sr)
        # 1 s, 25 ms window, 10 ms hop -> 1 + (16000-400)//160 = 98 frames.
        self.assertEqual(feats.shape, (98, 40))
        self.assertTrue(np.all(np.isfinite(feats)))

    def test_empty_and_short(self) -> None:
        self.assertEqual(log_mel(np.empty(0), 16000).shape, (0, 40))
        self.assertEqual(log_mel(np.zeros(100), 16000).shape, (1, 40))

    def test_wrong_sample_rate_raises(self) -> None:
        with self.assertRaises(ValueError):
            log_mel(np.zeros(16000), 8000)

    def test_filterbank_rows_nonnegative(self) -> None:
        bank = mel_filterbank(FeatureConfig())
        self.assertEqual(bank.shape, (40, 257))
        self.assertTrue(np.all(bank >= 0))
        self.assertTrue(np.all(bank.sum(axis=1) > 0))

    def test_tone_peaks_in_expected_band(self) -> None:
        sr = 16000
        t = np.arange(sr) / sr
        x = (0.5 * np.sin(2 * np.pi * 1000 * t)).astype(np.float32)
        feats = log_mel(x, sr, normalise=False)
        peak_band = int(np.argmax(feats.mean(axis=0)))
        # 1 kHz should land in a low-middle mel band, not at an edge.
        self.assertTrue(5 <= peak_band <= 25, peak_band)

    def test_labels_overlap_is_speech(self) -> None:
        labels = labels_for_frames(100, [(0.10, 0.30), (0.20, 0.40)])
        self.assertEqual(labels[5], 0.0)   # centre 0.0625 s
        self.assertEqual(labels[25], 1.0)  # centre 0.2625 s, both speakers
        self.assertEqual(labels[60], 0.0)


class TestTrainedVad(unittest.TestCase):
    def test_parameter_count_small(self) -> None:
        self.assertLess(parameter_count(), 60_000)

    def test_conv1d_same_matches_hand_computation(self) -> None:
        x = np.array([[1.0, 2.0, 3.0, 4.0]], dtype=np.float32)  # (1, 4)
        weight = np.array([[[1.0, 0.0, -1.0]]], dtype=np.float32)
        bias = np.array([0.5], dtype=np.float32)
        out = _conv1d_same(x, weight, bias, dilation=1)
        # padded [0,1,2,3,4,0]; out[i] = padded[i] - padded[i+2] + 0.5
        np.testing.assert_allclose(out, [[-1.5, -1.5, -1.5, 3.5]], rtol=1e-6)

    def test_forward_shape_and_probability_range(self) -> None:
        vad = TrainedVad(weights=_random_weights(), metadata={"threshold": 0.5})
        sr = 16000
        x = np.random.default_rng(2).normal(0, 0.1, sr * 2).astype(np.float32)
        probs = vad.probabilities(x, sr)
        self.assertEqual(len(probs), 198)
        self.assertTrue(np.all((probs >= 0) & (probs <= 1)))

    def test_silence_and_empty(self) -> None:
        vad = TrainedVad(weights=_random_weights(), metadata={})
        self.assertEqual(vad.segments(np.empty(0), 16000), [])
        probs = vad.probabilities(np.zeros(16000, dtype=np.float32), 16000)
        self.assertTrue(np.all(np.isfinite(probs)))

    def test_exported_model_rejects_digital_silence(self) -> None:
        weights_path = Path(__file__).resolve().parents[1] / "models" / "vad_tcn.npz"
        vad = load_trained_vad(weights_path)
        silence = np.zeros(3 * 16000, dtype=np.float32)
        self.assertTrue(np.all(vad.probabilities(silence, 16000) == 0.0))
        self.assertEqual(vad.segments(silence, 16000), [])

    def test_resamples_other_rates(self) -> None:
        vad = TrainedVad(weights=_random_weights(), metadata={})
        x = np.random.default_rng(3).normal(0, 0.1, 44100).astype(np.float32)
        probs = vad.probabilities(x, 44100)
        self.assertTrue(90 <= len(probs) <= 110)

    def test_probabilities_to_segments_merges_and_drops(self) -> None:
        probs = np.zeros(200, dtype=np.float32)
        probs[10:40] = 0.9    # 0.10-0.40 s
        probs[50:90] = 0.9    # gap 0.1 s -> merged with min_silence 0.3
        probs[150:155] = 0.9  # 0.05 s blip -> dropped
        segments = probabilities_to_segments(
            probs, 2.0, threshold=0.5,
            post=VadConfig(min_speech_s=0.2, min_silence_s=0.3, pad_s=0.0),
        )
        self.assertEqual(len(segments), 1)
        self.assertAlmostEqual(segments[0].start, 0.10, places=2)
        self.assertAlmostEqual(segments[0].end, 0.915, places=2)

    def test_load_round_trip(self) -> None:
        weights = _random_weights()
        metadata = {"version": "test-v0", "threshold": 0.42,
                    "post_processing": {"min_silence_s": 0.2,
                                        "min_speech_s": 0.1, "pad_s": 0.0}}
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "vad_tcn.npz"
            np.savez_compressed(
                path, **weights, metadata=np.array(json.dumps(metadata))
            )
            vad = load_trained_vad(path)
        self.assertEqual(vad.version, "test-v0")
        self.assertAlmostEqual(vad.threshold, 0.42)


if __name__ == "__main__":
    unittest.main()
