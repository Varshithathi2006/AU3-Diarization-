#!/usr/bin/env python3
"""Train and export the compact AMI overlap detector.

The model is trained on the validation split's four speaker-disjoint
training meetings, and its probability threshold is selected on the two
speaker-disjoint tuning meetings. The held-out test parquet is refused.
Inference uses the exported NumPy weights and does not load PyTorch.
"""

from __future__ import annotations

import argparse
import gc
import json
import random
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import numpy as np

from au3.features import FeatureConfig, frame_centre_times, log_mel
from au3.overlap import (
    CHANNELS,
    CLASS_COUNT,
    DILATIONS,
    KERNEL,
    MODEL_NAME,
    speaker_count_labels,
)
from au3.types import Segment

TRAIN_MEETINGS = ("IB4010", "IB4011", "IS1008a", "IB4001")
TUNE_MEETINGS = ("TS3004d", "ES2011c")
COLLAR_S = 0.25


def extract_cache(parquet: Path, cache_dir: Path) -> dict[str, Path]:
    """Extract log-mel features and active-speaker-count labels per meeting."""
    import pyarrow.parquet as pq

    from au3.audio import decode_wav_bytes

    if "test" in {part.casefold() for part in parquet.parts}:
        raise SystemExit("refusing to train or tune on the held-out test parquet")
    cache_dir.mkdir(parents=True, exist_ok=True)
    wanted = TRAIN_MEETINGS + TUNE_MEETINGS
    paths: dict[str, Path] = {}
    parquet_file = pq.ParquetFile(parquet, memory_map=True, pre_buffer=False)
    for batch in parquet_file.iter_batches(batch_size=1):
        row = batch.to_pylist()[0]
        del batch
        name = next((meeting for meeting in wanted if meeting in row["audio"]["path"]), None)
        if name is None:
            del row
            continue
        output = cache_dir / f"{name}.npz"
        paths[name] = output
        if output.is_file():
            print(f"cache hit {name}", flush=True)
            del row
            continue

        waveform, sample_rate = decode_wav_bytes(
            row["audio"]["bytes"], max_duration_s=4 * 3600
        )
        reference = [
            Segment(str(speaker), float(start), float(end))
            for start, end, speaker in zip(
                row["timestamps_start"], row["timestamps_end"], row["speakers"]
            )
        ]
        del row
        features = log_mel(waveform, sample_rate)
        labels = speaker_count_labels(len(features), reference)
        reference_starts = np.asarray(
            [segment.start for segment in reference], dtype=np.float64
        )
        reference_ends = np.asarray(
            [segment.end for segment in reference], dtype=np.float64
        )
        np.savez_compressed(
            output,
            features=features.astype(np.float16),
            labels=labels,
            starts=reference_starts,
            ends=reference_ends,
        )
        frame_counts = np.bincount(labels, minlength=CLASS_COUNT)
        print(
            f"extracted {name}: {len(features)} frames, "
            f"speaker-count frames={frame_counts.tolist()}",
            flush=True,
        )
        del waveform, reference, features, labels, reference_starts, reference_ends
        gc.collect()
    missing = [meeting for meeting in wanted if meeting not in paths]
    if missing:
        raise SystemExit(f"meetings not found in {parquet}: {missing}")
    return paths


def load_meeting(path: Path) -> dict[str, np.ndarray]:
    with np.load(path, allow_pickle=False) as data:
        return {key: data[key] for key in data.files}


def build_torch_model(torch):
    nn = torch.nn

    class OverlapTcn(nn.Module):
        def __init__(self, n_mels: int = 40):
            super().__init__()
            self.convs = nn.ModuleList(
                [
                    nn.Conv1d(
                        n_mels,
                        CHANNELS,
                        KERNEL,
                        padding=2 * DILATIONS[0],
                        dilation=DILATIONS[0],
                    )
                ]
                + [
                    nn.Conv1d(
                        CHANNELS,
                        CHANNELS,
                        KERNEL,
                        padding=2 * dilation,
                        dilation=dilation,
                    )
                    for dilation in DILATIONS[1:]
                ]
            )
            self.head = nn.Conv1d(CHANNELS, CLASS_COUNT, 1)

        def forward(self, features):
            hidden = torch.relu(self.convs[0](features))
            for conv in self.convs[1:]:
                hidden = hidden + torch.relu(conv(hidden))
            return self.head(hidden)

    return OverlapTcn()


def _predict(model, torch, features: np.ndarray, device: str) -> np.ndarray:
    model.eval()
    logits = []
    with torch.inference_mode():
        for first in range(0, len(features), 20000):
            last = min(len(features), first + 20000)
            lo = max(0, first - 64)
            hi = min(len(features), last + 64)
            values = torch.from_numpy(features[lo:hi].astype(np.float32).T[None]).to(
                device
            )
            output = model(values)[0].cpu().numpy()
            offset = first - lo
            logits.append(output[:, offset : offset + last - first])
    if not logits:
        return np.empty((CLASS_COUNT, 0), dtype=np.float32)
    scores = np.concatenate(logits, axis=1).T
    scores -= scores.max(axis=1, keepdims=True)
    exponentials = np.exp(scores)
    return exponentials / exponentials.sum(axis=1, keepdims=True)


def _valid_frames(meeting: dict[str, np.ndarray]) -> np.ndarray:
    """Exclude the same 250 ms annotation collars used by diarization scoring."""
    centres = frame_centre_times(len(meeting["labels"]), FeatureConfig())
    valid = np.ones(len(centres), dtype=bool)
    for boundary in np.concatenate(
        (meeting["starts"], meeting["ends"])
    ):
        valid &= np.abs(centres - boundary) >= COLLAR_S
    return valid


def _overlap_metrics(
    labels: np.ndarray, probabilities: np.ndarray, valid: np.ndarray, threshold: float
) -> dict[str, float]:
    reference = labels >= 2
    hypothesis = probabilities[:, 2:].sum(axis=1) >= threshold
    true_positive = int(np.count_nonzero(reference & hypothesis & valid))
    false_positive = int(np.count_nonzero(~reference & hypothesis & valid))
    false_negative = int(np.count_nonzero(reference & ~hypothesis & valid))
    precision = (
        true_positive / (true_positive + false_positive)
        if true_positive + false_positive
        else 0.0
    )
    recall = (
        true_positive / (true_positive + false_negative)
        if true_positive + false_negative
        else 0.0
    )
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "true_positive_frames": float(true_positive),
        "false_positive_frames": float(false_positive),
        "false_negative_frames": float(false_negative),
    }


def _threshold_sweep(
    meetings: dict[str, dict[str, np.ndarray]],
    predictions: dict[str, np.ndarray],
) -> tuple[float, dict[str, float]]:
    thresholds = np.arange(0.15, 0.851, 0.025)
    candidates: list[tuple[float, float, dict[str, float]]] = []
    valid_frames = {
        name: _valid_frames(meeting) for name, meeting in meetings.items()
    }
    for threshold in thresholds:
        true_positive = false_positive = false_negative = 0
        for name, meeting in meetings.items():
            result = _overlap_metrics(
                meeting["labels"],
                predictions[name],
                valid_frames[name],
                float(threshold),
            )
            true_positive += int(result["true_positive_frames"])
            false_positive += int(result["false_positive_frames"])
            false_negative += int(result["false_negative_frames"])
        precision = (
            true_positive / (true_positive + false_positive)
            if true_positive + false_positive
            else 0.0
        )
        recall = (
            true_positive / (true_positive + false_negative)
            if true_positive + false_negative
            else 0.0
        )
        f1 = (
            2 * precision * recall / (precision + recall)
            if precision + recall
            else 0.0
        )
        candidates.append((f1, float(threshold), {
            "precision": precision, "recall": recall, "f1": f1
        }))
    best_f1 = max(candidate[0] for candidate in candidates)
    best = min(
        (candidate for candidate in candidates if candidate[0] == best_f1),
        key=lambda candidate: candidate[1],
    )
    return best[1], best[2]


def train(
    args: argparse.Namespace,
    train_meetings: dict[str, dict[str, np.ndarray]],
    tune_meetings: dict[str, dict[str, np.ndarray]],
) -> tuple[dict[str, np.ndarray], int, float, dict[str, float]]:
    import torch

    torch.set_num_threads(4)
    torch.manual_seed(args.seed)
    random.seed(args.seed)
    np.random.seed(args.seed)
    device = args.device
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"

    features = {
        name: meeting["features"].astype(np.float32)
        for name, meeting in train_meetings.items()
    }
    labels = {
        name: meeting["labels"].astype(np.int64)
        for name, meeting in train_meetings.items()
    }
    class_counts = np.bincount(
        np.concatenate(list(labels.values())), minlength=CLASS_COUNT
    ).astype(np.float64)
    class_weights = np.sqrt(class_counts.sum() / np.maximum(class_counts, 1.0))
    class_weights = np.minimum(class_weights, 8.0)
    class_weights /= class_weights.mean()
    print(
        f"device={device} class_frames={class_counts.astype(int).tolist()} "
        f"class_weights={class_weights.round(3).tolist()}",
        flush=True,
    )

    model = build_torch_model(torch).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    loss_fn = torch.nn.CrossEntropyLoss(
        weight=torch.tensor(class_weights, dtype=torch.float32, device=device)
    )
    rng = np.random.default_rng(args.seed)
    meeting_names = list(features)
    frame_weights = np.asarray([len(labels[name]) for name in meeting_names], dtype=float)
    frame_weights /= frame_weights.sum()
    for epoch in range(args.epochs):
        model.train()
        losses = []
        for _ in range(args.steps_per_epoch):
            batch_features = []
            batch_labels = []
            for _ in range(args.batch_size):
                choice = int(rng.choice(len(meeting_names), p=frame_weights))
                name = meeting_names[choice]
                max_start = max(0, len(labels[name]) - args.crop_frames)
                start = int(rng.integers(max_start + 1))
                end = min(len(labels[name]), start + args.crop_frames)
                batch_features.append(features[name][start:end].T)
                batch_labels.append(labels[name][start:end])
            x = torch.from_numpy(np.stack(batch_features)).to(device)
            y = torch.from_numpy(np.stack(batch_labels)).to(device)
            loss = loss_fn(model(x), y)
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()
            losses.append(float(loss.detach().cpu()))

        print(
            json.dumps(
                {
                    "epoch": epoch + 1,
                    "train_loss": round(float(np.mean(losses)), 4),
                }
            ),
            flush=True,
        )
    epochs_trained = args.epochs
    final_state = {
        key: value.detach().cpu().numpy().copy()
        for key, value in model.state_dict().items()
    }
    final_predictions = {
        name: _predict(
            model, torch, meeting["features"].astype(np.float32), device
        )
        for name, meeting in tune_meetings.items()
    }
    threshold, metrics = _threshold_sweep(tune_meetings, final_predictions)
    exported: dict[str, np.ndarray] = {}
    for index in range(len(DILATIONS)):
        exported[f"w{index}"] = final_state[f"convs.{index}.weight"].astype(
            np.float32
        )
        exported[f"b{index}"] = final_state[f"convs.{index}.bias"].astype(
            np.float32
        )
    exported["head_w"] = final_state["head.weight"].astype(np.float32)
    exported["head_b"] = final_state["head.bias"].astype(np.float32)
    return exported, epochs_trained, threshold, metrics


def main() -> None:
    root = Path(__file__).resolve().parent.parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--parquet",
        type=Path,
        default=root / "data" / "ami" / "sdm" / "validation" / "0000.parquet",
    )
    parser.add_argument(
        "--cache-dir", type=Path, default=root / "data" / "overlap_cache"
    )
    parser.add_argument("--output", type=Path, default=root / "models" / "overlap_tcn.npz")
    parser.add_argument("--epochs", type=int, default=6)
    parser.add_argument("--steps-per-epoch", type=int, default=50)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--crop-frames", type=int, default=500)
    parser.add_argument("--lr", type=float, default=5e-4)
    parser.add_argument("--seed", type=int, default=20261222)
    parser.add_argument("--device", default="auto")
    args = parser.parse_args()
    if "test" in {part.casefold() for part in args.parquet.parts}:
        raise SystemExit("refusing to train or tune on the held-out test parquet")
    if (
        args.epochs <= 0
        or args.steps_per_epoch <= 0
        or args.batch_size <= 0
        or args.crop_frames <= 0
        or args.lr <= 0
    ):
        raise SystemExit(
            "epochs, steps, batch size, crop frames, and learning rate must be positive"
        )

    started = time.time()
    cache = extract_cache(args.parquet, args.cache_dir)
    train_meetings = {name: load_meeting(cache[name]) for name in TRAIN_MEETINGS}
    tune_meetings = {name: load_meeting(cache[name]) for name in TUNE_MEETINGS}
    weights, epochs_trained, threshold, metrics = train(
        args, train_meetings, tune_meetings
    )
    metadata = {
        "version": MODEL_NAME,
        "classes": ["silence", "one_speaker", "two_speakers", "three_or_more"],
        "threshold": threshold,
        "architecture": (
            f"TCN channels={CHANNELS} kernel={KERNEL} "
            f"dilations={list(DILATIONS)} classes={CLASS_COUNT}"
        ),
        "features": "40 log-mel, 25ms window, 10ms hop, per-recording CMVN",
        "trained_on": list(TRAIN_MEETINGS),
        "tuned_on": list(TUNE_MEETINGS),
        "epochs_trained": epochs_trained,
        "tune_overlap_metrics": metrics,
        "seed": args.seed,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        args.output,
        **weights,
        metadata=np.array(json.dumps(metadata)),
    )
    print(
        f"saved {args.output} ({args.output.stat().st_size} bytes); "
        f"epochs={epochs_trained} threshold={threshold:.3f} "
        f"tune_f1={metrics['f1']:.4f} elapsed_s={time.time() - started:.1f}",
        flush=True,
    )


if __name__ == "__main__":
    main()
