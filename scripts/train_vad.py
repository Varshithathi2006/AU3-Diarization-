#!/usr/bin/env python3
"""Train the small PyTorch speech detector (Day 2).

What it does, in order:

1. Extract log-mel features + frame labels for the six validation
   meetings (one at a time, cached as compact .npz under data/cache/,
   which is gitignored). Speaker-disjoint split, fixed from Day 1
   inspection: train IB4010/IB4011/IS1008a/IB4001, tune TS3004d/ES2011c.
   The test parquet is never opened by this script.
2. Train the dilated TCN defined in au3.trained_vad (~44k parameters)
   on random 5-second crops from the train meetings only. Speech is
   ~85% of frames, so the loss uses a positive-class weight of
   n_silence/n_speech; frames within 50 ms of a reference boundary are
   excluded from the loss (their labels are the least reliable, and
   scoring already ignores a 0.25 s collar). Light SpecAugment-style
   masking (a few mel bands / a short time span) is the only
   augmentation: with 4 meetings, more would be hard to justify.
3. After each epoch, score the tune meetings with the shared interval
   scorer after collapsing references to one speech label (0.25 s collar,
   overlap scored -- identical to the energy-baseline evaluation). The
   best epoch is chosen by the lowest tune activity error over a coarse
   threshold sweep (probability
   calibration drifts during training, so error at a fixed 0.5 would
   discard better-ranked later epochs). Then sweep threshold +
   post-processing on tune only. Epoch selection and threshold both
   use the tune meetings -- that is what they are for; the test file
   stays untouched.
4. Export weights to models/vad_tcn.npz (numpy inference in the
   product, no PyTorch in Docker), after checking the numpy forward
   pass matches PyTorch. Write models/vad_tcn_metrics.json and print a
   log that can be committed as-is.

Runs on CPU (this was developed on a 4-core VM) and on Colab GPU
(--device auto picks CUDA when present). On Colab: clone the repo,
download the validation parquet with scripts/download_data.py, pip
install torch pyarrow, then run this script the same way.

Requires: torch, pyarrow, numpy (see requirements-train.txt).
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import random
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import numpy as np  # noqa: E402

from au3.der import speech_activity_error_rate  # noqa: E402
from au3.features import FeatureConfig, labels_for_frames, log_mel  # noqa: E402
from au3.trained_vad import (  # noqa: E402
    CHANNELS,
    DILATIONS,
    KERNEL,
    MODEL_NAME,
    TrainedVad,
    parameter_count,
    probabilities_to_segments,
)
from au3.types import Segment  # noqa: E402
from au3.vad import VadConfig  # noqa: E402

TRAIN_MEETINGS = ("IB4010", "IB4011", "IS1008a", "IB4001")
TUNE_MEETINGS = ("TS3004d", "ES2011c")
BOUNDARY_IGNORE_S = 0.05


# ---------------------------------------------------------------- data
def extract_cache(parquet: Path, cache_dir: Path) -> dict[str, Path]:
    """Extract features/labels per meeting, one meeting at a time."""
    import pyarrow.parquet as pq

    from au3.audio import decode_wav_bytes

    cache_dir.mkdir(parents=True, exist_ok=True)
    wanted = TRAIN_MEETINGS + TUNE_MEETINGS
    paths: dict[str, Path] = {}
    pf = pq.ParquetFile(parquet, memory_map=True, pre_buffer=False)
    for batch in pf.iter_batches(batch_size=1):
        row = batch.to_pylist()[0]
        del batch
        name = next((m for m in wanted if m in row["audio"]["path"]), None)
        if name is None:
            del row
            gc.collect()
            continue
        out = cache_dir / f"{name}.npz"
        paths[name] = out
        if out.is_file():
            print(f"cache hit {name}", flush=True)
            del row
            gc.collect()
            continue
        waveform, sample_rate = decode_wav_bytes(
            row["audio"]["bytes"], max_duration_s=4 * 3600
        )
        starts = np.asarray(row["timestamps_start"], dtype=np.float64)
        ends = np.asarray(row["timestamps_end"], dtype=np.float64)
        del row
        gc.collect()
        features = log_mel(waveform, sample_rate)  # CMVN per meeting
        duration_s = waveform.size / sample_rate
        del waveform
        gc.collect()
        labels = labels_for_frames(
            features.shape[0], list(zip(starts.tolist(), ends.tolist()))
        )
        np.savez_compressed(
            out,
            features=features.astype(np.float16),
            labels=labels.astype(np.uint8),
            ref_starts=starts,
            ref_ends=ends,
            duration_s=np.float64(duration_s),
        )
        print(
            f"extracted {name}: {features.shape[0]} frames, "
            f"{duration_s / 60:.1f} min, speech {labels.mean():.1%}",
            flush=True,
        )
        del features, labels
        gc.collect()
    missing = [m for m in wanted if m not in paths]
    if missing:
        raise SystemExit(f"meetings not found in parquet: {missing}")
    return paths


def load_meeting(path: Path) -> dict:
    with np.load(path) as data:
        return {k: data[k] for k in data.files}


def reference_segments(meeting: dict) -> list[Segment]:
    """Union-speech reference, exactly as the baseline evaluation."""
    return [
        Segment(speaker="speech", start=float(s), end=float(e))
        for s, e in zip(meeting["ref_starts"], meeting["ref_ends"])
    ]


def score_probabilities(meetings: dict[str, dict], probs: dict[str, np.ndarray],
                        threshold: float, post: VadConfig) -> dict:
    """Per-meeting + pooled VAD error with the Day 1 scorer/settings."""
    per_meeting = {}
    missed = false_alarm = total_ref = 0.0
    for name, meeting in meetings.items():
        hypothesis = probabilities_to_segments(
            probs[name], float(meeting["duration_s"]),
            threshold=threshold, post=post,
        )
        result = speech_activity_error_rate(
            reference_segments(meeting), hypothesis, collar=0.25
        )
        per_meeting[name] = {
            "missed_rate": round(result.missed_rate, 4),
            "false_alarm_rate": round(result.false_alarm_rate, 4),
            "vad_error_rate": round(result.der, 4),
            "hypothesis_segments": len(hypothesis),
            "total_ref_s_after_collar": round(result.total_ref_s, 1),
        }
        missed += result.missed_s
        false_alarm += result.false_alarm_s
        total_ref += result.total_ref_s
    pooled = {
        "missed_rate": round(missed / total_ref, 4),
        "false_alarm_rate": round(false_alarm / total_ref, 4),
        "vad_error_rate": round((missed + false_alarm) / total_ref, 4),
        "total_ref_s_after_collar": round(total_ref, 1),
    }
    return {"per_meeting": per_meeting, "pooled": pooled}


# ---------------------------------------------------------------- model
def build_torch_model(torch):
    nn = torch.nn

    class VadTcn(nn.Module):
        def __init__(self, n_mels: int = 40):
            super().__init__()
            self.convs = nn.ModuleList(
                [nn.Conv1d(n_mels, CHANNELS, KERNEL, padding=2 * DILATIONS[0],
                           dilation=DILATIONS[0])]
                + [
                    nn.Conv1d(CHANNELS, CHANNELS, KERNEL, padding=2 * d, dilation=d)
                    for d in DILATIONS[1:]
                ]
            )
            self.drop = nn.Dropout(0.1)
            self.head = nn.Conv1d(CHANNELS, 1, 1)

        def forward(self, x):  # x: (batch, n_mels, T)
            h = torch.relu(self.convs[0](x))
            for conv in self.convs[1:]:
                h = h + self.drop(torch.relu(conv(h)))
            return self.head(h)[:, 0, :]  # (batch, T) logits

    return VadTcn()


def boundary_ignore_mask(meeting: dict, n_frames: int) -> np.ndarray:
    """True where a frame centre is within 50 ms of a reference boundary."""
    config = FeatureConfig()
    centres = np.arange(n_frames) * config.hop_s + config.window_ms / 2000.0
    ignore = np.zeros(n_frames, dtype=bool)
    for boundary in np.concatenate([meeting["ref_starts"], meeting["ref_ends"]]):
        lo = np.searchsorted(centres, boundary - BOUNDARY_IGNORE_S)
        hi = np.searchsorted(centres, boundary + BOUNDARY_IGNORE_S)
        ignore[lo:hi] = True
    return ignore


def train(args, train_meetings, tune_meetings) -> tuple[dict, list[dict]]:
    import torch

    torch.manual_seed(args.seed)
    random.seed(args.seed)
    np.random.seed(args.seed)
    device = args.device
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"device={device} torch={torch.__version__} "
          f"params={parameter_count()}", flush=True)

    features = {n: m["features"].astype(np.float32)
                for n, m in train_meetings.items()}
    labels = {n: m["labels"].astype(np.float32)
              for n, m in train_meetings.items()}
    ignore = {n: boundary_ignore_mask(m, len(labels[n]))
              for n, m in train_meetings.items()}
    n_pos = sum(float((labels[n][~ignore[n]]).sum()) for n in labels)
    n_neg = sum(float((1 - labels[n][~ignore[n]]).sum()) for n in labels)
    pos_weight = n_neg / max(n_pos, 1.0)
    print(f"train frames={sum(len(v) for v in labels.values())} "
          f"speech={n_pos / (n_pos + n_neg):.1%} pos_weight={pos_weight:.3f}",
          flush=True)

    model = build_torch_model(torch).to(device)
    optimiser = torch.optim.AdamW(model.parameters(), lr=args.lr,
                                  weight_decay=1e-4)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimiser, T_max=args.epochs
    )
    loss_fn = torch.nn.BCEWithLogitsLoss(
        pos_weight=torch.tensor(pos_weight, device=device), reduction="none"
    )
    rng = np.random.default_rng(args.seed)
    names = list(train_meetings)
    lengths = np.array([len(labels[n]) for n in names], dtype=np.float64)
    weights = lengths / lengths.sum()

    def predict_tune() -> dict[str, np.ndarray]:
        model.eval()
        probs = {}
        with torch.no_grad():
            for name, meeting in tune_meetings.items():
                feats = meeting["features"].astype(np.float32)
                pieces = []
                for first in range(0, len(feats), 20000):
                    chunk = feats[max(0, first - 64): first + 20000 + 64]
                    x = torch.from_numpy(chunk.T[None]).to(device)
                    logits = model(x)[0].cpu().numpy()
                    start = 64 if first > 0 else 0
                    pieces.append(logits[start: start + min(20000, len(feats) - first)])
                probs[name] = 1.0 / (1.0 + np.exp(-np.concatenate(pieces)))
        model.train()
        return probs

    best = {"error": math.inf, "epoch": -1, "state": None}
    history = []
    for epoch in range(args.epochs):
        started = time.time()
        total_loss = total_frames = 0.0
        for _ in range(args.steps_per_epoch):
            batch_x, batch_y, batch_w = [], [], []
            for _ in range(args.batch_size):
                name = names[rng.choice(len(names), p=weights)]
                start = int(rng.integers(0, len(labels[name]) - args.crop_frames))
                sl = slice(start, start + args.crop_frames)
                crop = features[name][sl].copy()
                # SpecAugment-lite: mask a few mel bands / a short span.
                if rng.random() < 0.5:
                    band = int(rng.integers(0, 37))
                    crop[:, band: band + int(rng.integers(1, 5))] = 0.0
                if rng.random() < 0.5:
                    at = int(rng.integers(0, args.crop_frames - 20))
                    crop[at: at + int(rng.integers(1, 21))] = 0.0
                batch_x.append(crop.T)
                batch_y.append(labels[name][sl])
                batch_w.append((~ignore[name][sl]).astype(np.float32))
            x = torch.from_numpy(np.stack(batch_x)).to(device)
            y = torch.from_numpy(np.stack(batch_y)).to(device)
            w = torch.from_numpy(np.stack(batch_w)).to(device)
            loss = (loss_fn(model(x), y) * w).sum() / w.sum()
            optimiser.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimiser.step()
            total_loss += float(loss) * float(w.sum())
            total_frames += float(w.sum())
        schedule.step()

        tune_probs = predict_tune()
        pooled = score_probabilities(
            tune_meetings, tune_probs, 0.5, VadConfig()
        )["pooled"]
        # Best achievable tune error over thresholds (default
        # post-processing): the epoch-selection criterion.
        swept = [
            (score_probabilities(tune_meetings, tune_probs, float(t),
                                 VadConfig())["pooled"]["vad_error_rate"],
             round(float(t), 2))
            for t in np.arange(0.30, 0.86, 0.05)
        ]
        best_swept_error, best_swept_threshold = min(swept)
        row = {
            "epoch": epoch + 1,
            "train_loss": round(total_loss / total_frames, 4),
            "tune_pooled_vad_error_at_0.5": pooled["vad_error_rate"],
            "tune_missed_at_0.5": pooled["missed_rate"],
            "tune_false_alarm_at_0.5": pooled["false_alarm_rate"],
            "tune_best_swept_error": best_swept_error,
            "tune_best_threshold": best_swept_threshold,
            "seconds": round(time.time() - started, 1),
        }
        history.append(row)
        print(json.dumps(row), flush=True)
        if best_swept_error < best["error"]:
            best = {
                "error": best_swept_error,
                "epoch": epoch + 1,
                "state": {k: v.detach().cpu().clone()
                          for k, v in model.state_dict().items()},
            }
    print(f"best epoch {best['epoch']} tune swept error "
          f"{best['error']:.4f} (default post-processing)", flush=True)
    return best, history


def export_weights(state: dict, metadata: dict, out_path: Path) -> dict:
    """Save torch weights as .npz and verify numpy forward matches."""
    arrays = {}
    for i in range(len(DILATIONS)):
        arrays[f"w{i}"] = state[f"convs.{i}.weight"].numpy().astype(np.float32)
        arrays[f"b{i}"] = state[f"convs.{i}.bias"].numpy().astype(np.float32)
    arrays["head_w"] = state["head.weight"].numpy().astype(np.float32)
    arrays["head_b"] = state["head.bias"].numpy().astype(np.float32)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out_path, **arrays, metadata=np.array(json.dumps(metadata))
    )
    return arrays


def main() -> None:
    root = Path(__file__).resolve().parent.parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--parquet", type=Path,
                        default=root / "data/ami/sdm/validation/0000.parquet")
    parser.add_argument("--cache-dir", type=Path, default=root / "data/cache")
    parser.add_argument("--out-dir", type=Path, default=root / "models")
    parser.add_argument("--epochs", type=int, default=16)
    parser.add_argument("--steps-per-epoch", type=int, default=400)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--crop-frames", type=int, default=500)  # 5 s
    parser.add_argument("--lr", type=float, default=5e-4)
    parser.add_argument("--seed", type=int, default=20261222)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--extract-only", action="store_true")
    args = parser.parse_args()

    if "test" in {part.casefold() for part in args.parquet.parts}:
        raise SystemExit("refusing to train or tune on the held-out test parquet")
    started = time.time()
    cache = extract_cache(args.parquet, args.cache_dir)
    if args.extract_only:
        return
    train_meetings = {n: load_meeting(cache[n]) for n in TRAIN_MEETINGS}
    tune_meetings = {n: load_meeting(cache[n]) for n in TUNE_MEETINGS}

    best, history = train(args, train_meetings, tune_meetings)

    # Tune threshold + post-processing on the tune meetings only.
    import torch

    model = build_torch_model(torch)
    model.load_state_dict(best["state"])
    model.eval()
    tune_probs = {}
    with torch.no_grad():
        for name, meeting in tune_meetings.items():
            feats = meeting["features"].astype(np.float32)
            pieces = []
            for first in range(0, len(feats), 20000):
                chunk = feats[max(0, first - 64): first + 20000 + 64]
                logits = model(torch.from_numpy(chunk.T[None]))[0].numpy()
                start = 64 if first > 0 else 0
                pieces.append(logits[start: start + min(20000, len(feats) - first)])
            tune_probs[name] = 1.0 / (1.0 + np.exp(-np.concatenate(pieces)))

    sweep = []
    best_config = None
    for threshold in np.arange(0.25, 0.86, 0.05):
        for min_silence in (0.10, 0.20, 0.30, 0.50):
            for min_speech in (0.10, 0.20, 0.30):
                for pad in (0.0, 0.05, 0.10):
                    post = VadConfig(min_silence_s=min_silence,
                                     min_speech_s=min_speech, pad_s=pad)
                    scores = score_probabilities(
                        tune_meetings, tune_probs, float(threshold), post
                    )
                    entry = {
                        "threshold": round(float(threshold), 2),
                        "min_silence_s": min_silence,
                        "min_speech_s": min_speech,
                        "pad_s": pad,
                        **scores["pooled"],
                    }
                    sweep.append(entry)
                    if (best_config is None or entry["vad_error_rate"]
                            < best_config["entry"]["vad_error_rate"]):
                        best_config = {"entry": entry, "scores": scores}
    sweep.sort(key=lambda e: e["vad_error_rate"])
    print("top 5 tune configurations:")
    for entry in sweep[:5]:
        print(json.dumps(entry))
    chosen = best_config["entry"]
    print(f"chosen on tune: {json.dumps(chosen)}", flush=True)

    metadata = {
        "version": MODEL_NAME,
        "threshold": chosen["threshold"],
        "post_processing": {
            "min_silence_s": chosen["min_silence_s"],
            "min_speech_s": chosen["min_speech_s"],
            "pad_s": chosen["pad_s"],
        },
        "architecture": f"TCN channels={CHANNELS} kernel={KERNEL} "
                        f"dilations={list(DILATIONS)} params={parameter_count()}",
        "features": "40 log-mel, 25ms window, 10ms hop, per-recording CMVN",
        "trained_on": list(TRAIN_MEETINGS),
        "tuned_on": list(TUNE_MEETINGS),
        "best_epoch": best["epoch"],
        "seed": args.seed,
    }
    weights_path = args.out_dir / "vad_tcn.npz"
    arrays = export_weights(best["state"], metadata, weights_path)

    # Verify numpy inference (what the product runs) matches PyTorch.
    numpy_vad = TrainedVad(weights=arrays, metadata=metadata)
    check_feats = tune_meetings[TUNE_MEETINGS[0]]["features"][:5000].astype(np.float32)
    with torch.no_grad():
        torch_logits = model(torch.from_numpy(check_feats.T[None]))[0].numpy()
    numpy_logits = numpy_vad.logits_from_features(check_feats)
    max_diff = float(np.max(np.abs(torch_logits - numpy_logits)))
    print(f"numpy-vs-torch max logit diff: {max_diff:.2e}", flush=True)
    assert max_diff < 1e-4, "numpy forward pass does not match PyTorch"

    metrics = {
        "model": MODEL_NAME,
        "parameters": parameter_count(),
        "weights_file": weights_path.name,
        "weights_bytes": weights_path.stat().st_size,
        "split": {"train": list(TRAIN_MEETINGS), "tune": list(TUNE_MEETINGS)},
        "hyperparameters": {
            "epochs": args.epochs,
            "steps_per_epoch": args.steps_per_epoch,
            "batch_size": args.batch_size,
            "crop_frames": args.crop_frames,
            "lr": args.lr,
            "seed": args.seed,
            "boundary_ignore_s": BOUNDARY_IGNORE_S,
        },
        "best_epoch": best["epoch"],
        "history": history,
        "chosen_config": chosen,
        "tune_scores_at_chosen_config": best_config["scores"],
        "threshold_sweep_top5": sweep[:5],
        "scoring": "union-speech reference, collar 0.25s, overlap scored",
        "numpy_vs_torch_max_logit_diff": max_diff,
        "wall_seconds": round(time.time() - started, 1),
    }
    metrics_path = args.out_dir / "vad_tcn_metrics.json"
    metrics_path.write_text(json.dumps(metrics, indent=2) + "\n")
    print(f"wrote {weights_path} ({weights_path.stat().st_size} bytes) and "
          f"{metrics_path}", flush=True)


if __name__ == "__main__":
    main()
