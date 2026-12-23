"""Trained speech detector: small dilated TCN, numpy inference.

Training happens in PyTorch (``scripts/train_vad.py``), but the product
does not ship PyTorch: the trained weights are exported to a small
``.npz`` file and the forward pass below is plain numpy. That keeps the
Docker image at "python + numpy" instead of adding the several-hundred
MB CPU PyTorch build, and the model is small enough that numpy matrix
multiplication is easily fast enough on a laptop CPU. A unit test
checks this forward pass against a hand-computed convolution, and the
training script checks numpy-vs-PyTorch outputs match before export.

Architecture (chosen for ~2 hours of training audio from 4 meetings --
a bigger model would mostly memorise those speakers/rooms):

    log-mel (40 bands, 10 ms hop, per-recording CMVN)
      -> Conv1d 40->48, kernel 5, dilation 1, ReLU
      -> 3 residual blocks Conv1d 48->48, kernel 5, dilations 2/4/8, ReLU
      -> Conv1d 48->1, kernel 1  (speech logit per 10 ms frame)

Receptive field is 61 frames (~0.61 s of context), enough to tell a
quiet word from a door slam using its surroundings. Parameter count is
about 44k (~180 KB in float32), so inference is a handful of small
matrix multiplications per frame.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .features import FeatureConfig, log_mel
from .types import Segment
from .vad import VadConfig, post_process_segments

# Architecture constants; the training script imports these so the
# exported weights and this forward pass cannot drift apart.
CHANNELS = 48
KERNEL = 5
DILATIONS = (1, 2, 4, 8)
MODEL_NAME = "vad-tcn-v1"


def parameter_count(n_mels: int = 40) -> int:
    total = CHANNELS * n_mels * KERNEL + CHANNELS  # first conv + bias
    total += (len(DILATIONS) - 1) * (CHANNELS * CHANNELS * KERNEL + CHANNELS)
    total += CHANNELS + 1  # head conv 48->1, kernel 1, + bias
    return total


def _conv1d_same(x: np.ndarray, weight: np.ndarray, bias: np.ndarray,
                 dilation: int) -> np.ndarray:
    """x: (in_ch, T); weight: (out_ch, in_ch, K); returns (out_ch, T)."""
    kernel = weight.shape[2]
    pad = (kernel // 2) * dilation
    padded = np.pad(x, ((0, 0), (pad, pad)))
    out = np.tile(bias[:, None], (1, x.shape[1]))
    for k in range(kernel):
        out += weight[:, :, k] @ padded[:, k * dilation: k * dilation + x.shape[1]]
    return out


@dataclass
class TrainedVad:
    weights: dict[str, np.ndarray]
    metadata: dict
    feature_config: FeatureConfig = FeatureConfig()

    @property
    def threshold(self) -> float:
        return float(self.metadata.get("threshold", 0.5))

    @property
    def version(self) -> str:
        return str(self.metadata.get("version", MODEL_NAME))

    def logits_from_features(self, features: np.ndarray) -> np.ndarray:
        """features: (T, n_mels) normalised log-mel -> logits (T,)."""
        if features.size == 0:
            return np.empty(0, dtype=np.float32)
        x = features.T.astype(np.float32)  # (40, T)
        # Chunk long recordings with a halo wider than the receptive
        # field (61 frames) so chunk boundaries are exact.
        chunk, halo = 20000, 64
        if x.shape[1] <= chunk:
            return self._forward(x)
        pieces = []
        for first in range(0, x.shape[1], chunk):
            last = min(x.shape[1], first + chunk)
            lo, hi = max(0, first - halo), min(x.shape[1], last + halo)
            logits = self._forward(x[:, lo:hi])
            pieces.append(logits[first - lo: first - lo + (last - first)])
        return np.concatenate(pieces)

    def _forward(self, x: np.ndarray) -> np.ndarray:
        w = self.weights
        h = np.maximum(_conv1d_same(x, w["w0"], w["b0"], DILATIONS[0]), 0.0)
        for i, dilation in enumerate(DILATIONS[1:], start=1):
            residual = h
            h = np.maximum(
                _conv1d_same(h, w[f"w{i}"], w[f"b{i}"], dilation), 0.0
            )
            h = h + residual
        logits = _conv1d_same(h, w["head_w"], w["head_b"], 1)
        return logits[0].astype(np.float32)

    def probabilities(self, waveform: np.ndarray, sample_rate: int) -> np.ndarray:
        """Speech probability per 10 ms frame for a waveform."""
        x = _resample_to_16k(waveform, sample_rate)
        if x.size == 0:
            return np.empty(0, dtype=np.float32)
        if not np.any(x):
            frame_count = max(
                1,
                1 + (x.size - self.feature_config.window_samples)
                // self.feature_config.hop_samples,
            )
            return np.zeros(frame_count, dtype=np.float32)
        features = log_mel(x, self.feature_config.sample_rate, self.feature_config)
        logits = self.logits_from_features(features)
        return (1.0 / (1.0 + np.exp(-logits))).astype(np.float32)

    def segments(
        self,
        waveform: np.ndarray,
        sample_rate: int,
        *,
        threshold: float | None = None,
        post: VadConfig | None = None,
    ) -> list[Segment]:
        x = _resample_to_16k(waveform, sample_rate)
        if x.size == 0:
            return []
        probs = self.probabilities(x, self.feature_config.sample_rate)
        duration_s = x.size / self.feature_config.sample_rate
        return probabilities_to_segments(
            probs,
            duration_s,
            threshold=self.threshold if threshold is None else threshold,
            post=post or self._post_config(),
        )

    def _post_config(self) -> VadConfig:
        saved = self.metadata.get("post_processing", {})
        return VadConfig(
            min_speech_s=float(saved.get("min_speech_s", 0.20)),
            min_silence_s=float(saved.get("min_silence_s", 0.30)),
            pad_s=float(saved.get("pad_s", 0.05)),
        )


def probabilities_to_segments(
    probabilities: np.ndarray,
    duration_s: float,
    *,
    threshold: float = 0.5,
    hop_s: float = 0.01,
    frame_s: float = 0.025,
    post: VadConfig | None = None,
) -> list[Segment]:
    """Threshold frame probabilities into post-processed speech segments.

    Uses the same pad/merge/drop-short post-processing as the energy
    baseline, so the comparison between detectors is about the frame
    decisions, not different segment cleanup.
    """
    post = post or VadConfig()
    active = np.asarray(probabilities) >= threshold
    # Vectorised run-finding (a Python loop over 275k frames made
    # threshold sweeps over full meetings slow).
    edges = np.diff(np.concatenate(([0], active.view(np.int8), [0])))
    run_starts = np.flatnonzero(edges == 1)
    run_ends = np.flatnonzero(edges == -1)  # first inactive frame
    raw = [
        (float(start * hop_s), float((end - 1) * hop_s + frame_s))
        for start, end in zip(run_starts, run_ends)
    ]
    return post_process_segments(raw, duration_s, post)


def _resample_to_16k(waveform: np.ndarray, sample_rate: int) -> np.ndarray:
    """Mono float32 at 16 kHz; linear interpolation if resampling.

    Linear interpolation is crude (no anti-alias filter), but uploads
    are usually already 16 kHz and the detector only needs speech vs
    silence. Documented limitation; a proper resampler is future work.
    """
    x = np.asarray(waveform)
    if x.ndim == 2:
        x = x.mean(axis=1)
    if np.issubdtype(x.dtype, np.integer):
        x = x.astype(np.float32) / float(np.iinfo(x.dtype).max)
    else:
        x = x.astype(np.float32, copy=False)
    if sample_rate == 16000 or x.size == 0:
        return x
    n_out = int(round(x.size * 16000 / sample_rate))
    positions = np.linspace(0, x.size - 1, n_out)
    return np.interp(positions, np.arange(x.size), x).astype(np.float32)


def default_weights_path() -> Path | None:
    """Find models/vad_tcn.npz: env override, cwd, then repo layout."""
    env = os.environ.get("AU3_VAD_WEIGHTS")
    candidates = []
    if env:
        candidates.append(Path(env))
    candidates.append(Path.cwd() / "models" / "vad_tcn.npz")
    # src/au3/trained_vad.py -> repo root is three levels up; in Docker
    # the same layout is preserved under /app.
    candidates.append(Path(__file__).resolve().parents[2] / "models" / "vad_tcn.npz")
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    return None


def load_trained_vad(path: Path | str | None = None) -> TrainedVad:
    resolved = Path(path) if path else default_weights_path()
    if resolved is None or not resolved.is_file():
        raise FileNotFoundError(
            "trained VAD weights not found (expected models/vad_tcn.npz; "
            "run scripts/train_vad.py or set AU3_VAD_WEIGHTS)"
        )
    with np.load(resolved, allow_pickle=False) as data:
        weights = {k: data[k].astype(np.float32) for k in data.files if k != "metadata"}
        metadata = json.loads(str(data["metadata"])) if "metadata" in data.files else {}
    expected = {"w0", "b0", "w1", "b1", "w2", "b2", "w3", "b3", "head_w", "head_b"}
    missing = expected - weights.keys()
    if missing:
        raise ValueError(f"weights file {resolved} is missing {sorted(missing)}")
    return TrainedVad(weights=weights, metadata=metadata)
