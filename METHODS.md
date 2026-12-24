# Historical full-meeting baseline and training notes

These results belong to the single-label system that predates the current upload policy and overlap handling. The archived measurements and graphics remain available for comparison. See [README](README.md) for the current pipeline. Use commit cb71928fd67c24a83b03320eb885840a03ca9701 for the original baseline evaluator.

## Baseline evaluation

Measured on an **HP Victus 15-fa0xxx**, Intel Core i5-12450H, 15.7 GiB RAM,
Windows 11 Home (CPU). The first three rows of the held-out test parquet were
scored once with the frozen validation configuration. DER uses a **0.25 s
collar** and scores overlap.

| Run | Missed speech | False alarm | Speaker confusion | Total error rate |
|---|---:|---:|---:|---:|
| Full system | 15.77% | 2.82% | 13.38% | 31.97% |
| Perfect speech boundaries | 9.52% | 0.00% | 15.80% | 25.32% |

| Test meeting | Run | Missed | False alarm | Confusion | Total DER |
|---|---|---:|---:|---:|---:|
| EN2002b.Array1-01.wav | Full | 25.26% | 1.97% | 11.77% | 39.00% |
| EN2002b.Array1-01.wav | Perfect boundaries | 19.71% | 0.00% | 14.28% | 33.99% |
| TS3003a.Array1-01.wav | Full | 12.72% | 8.65% | 6.23% | 27.59% |
| TS3003a.Array1-01.wav | Perfect boundaries | 1.51% | 0.00% | 11.36% | 12.88% |
| ES2004c.Array1-01.wav | Full | 9.63% | 0.69% | 18.11% | 28.44% |
| ES2004c.Array1-01.wav | Perfect boundaries | 5.21% | 0.00% | 19.15% | 24.36% |

The oracle uses the **union of reference speech intervals**, with every merged
region relabelled `ORACLE_SPEECH`; it does not expose speaker IDs or individual
turn boundaries to embedding or clustering. Across the three meetings this
covered 4,467.65 s of reference speech in 485 regions (100% coverage, 0 s
binary speech missed time, and 0 s false alarms). Its 385.33 s of missed
speaker-time was all during overlapping reference speech; non-overlapping
missed speaker-time was 0 s. The single-label output cannot represent two
simultaneous reference speakers, so perfect binary speech boundaries do not
imply zero missed DER.

### Reference-duration reconciliation

The apparent duration mismatch compares different quantities:
`reference_speech_duration_s` is the raw union of speech intervals, while
DER's `total_ref_s` is speaker-time **after** removing the 0.25 s collars at
reference boundaries. DER uses exact interval boundaries, scores overlap,
and counts each distinct active reference speaker on the uncollared spans;
there is no frame quantization. Raw annotated speaker-time is the sum of
individual segment durations. For these annotations, same-speaker duplicate
overlap is 0 s within 1e-9 s, so:
**raw speaker-time = union speech duration + additional overlapping
speaker-time**.

| Test meeting | Raw annotated speaker-time | Union speech duration | Additional overlapping speaker-time | DER `total_ref_s` after collar |
|---|---:|---:|---:|---:|
| EN2002b.Array1-01.wav | 1,943.440 s | 1,476.830 s | 466.610 s | 1,420.770 s |
| TS3003a.Array1-01.wav | 1,025.964 s | 978.100 s | 47.864 s | 854.394 s |
| ES2004c.Array1-01.wav | 2,244.470 s | 2,012.720 s | 231.750 s | 1,771.760 s |
| Pooled | 5,213.874 s | 4,467.650 s | 746.224 s | 4,046.924 s |

The collars exclude 1,166.950 speaker-seconds from the raw speaker-time.
That makes the collared DER denominator 420.726 s smaller than the raw
speech union; it is not the denominator for the raw union measurement.
Binary coverage was independently checked by an exact event sweep over the
original labels versus the oracle regions: 0 s missed activity and 0 s
false-alarm activity.

<p align="center">
  <img src="results/error_breakdown.svg" alt="Held-out test DER breakdown: full system vs perfect speech boundaries" width="900">
  <br>
  <em>Full system vs. perfect speech boundaries across the three held-out AMI test meetings.</em>
</p>

<p align="center">
  <img src="results/test_timeline.svg" alt="Truth vs. system output for the first 60 seconds of the first test meeting" width="900">
  <br>
  <em>Truth vs. system output — first 60 seconds of test meeting 1.</em>
</p>

## Method and data

A 44,401-parameter PyTorch TCN speech detector was trained on four AMI
validation meetings and compared with an energy-threshold baseline. On the
speaker-disjoint validation tune meetings, pooled speech-only error was
**9.7%** for the TCN versus **23.7%** for the baseline. Training details are
in [models/TRAINING_LOG.md](models/TRAINING_LOG.md).

<p align="center">
  <img src="results/vad_comparison.svg" alt="Validation speech detection error: Energy Baseline vs Trained TCN VAD" width="900">
</p> These are binary
speech-activity errors, not speaker diarization DER: every reference turn is
collapsed to one `speech` label, and the reported rate is
`(missed_s + false_alarm_s) / total_ref_s_after_collar`. The shared interval
scorer removes a 0.25 s collar around reference boundaries; overlap is
therefore measured as the union of speech, and speaker confusion is not part
of this metric.

The training meetings are IB4010, IB4011, IS1008a, and IB4001; tune meetings
are TS3004d and ES2011c. Their speaker codes in the validation annotations are
disjoint (10 train speakers, 8 tune speakers). The held-out test meetings are
not used for training, epoch selection, or VAD configuration selection.

To reproduce the validation scores, first create the ignored feature cache
from the validation parquet, then evaluate the committed checkpoint and
energy baseline:

```bash
python scripts/download_data.py --split validation
python scripts/train_vad.py --extract-only
python scripts/evaluate_trained_vad.py
python scripts/evaluate_energy_baseline.py \
  --meeting TS3004d --meeting ES2011c --max-meetings 2 \
  --offset-db 5.0 --output models/energy_baseline_validation.json
```

The energy evaluator's selected validation offset is **5.0 dB**, and its CLI
default is now also 5.0 dB. It uses a 10th-percentile noise floor, 30 ms
energy frames at a 10 ms hop, and the same 0.25 s scoring collar. The generic
`VadConfig` default remains 6.0 dB for other energy-VAD call sites; the
benchmark command explicitly pins 5.0 dB. The measured per-meeting and pooled
baseline output is saved in
[models/energy_baseline_validation.json](models/energy_baseline_validation.json).

Both detectors produce 10 ms activity decisions (the trained detector uses
25 ms log-mel windows; the energy baseline uses 30 ms frames). There is no
global normalization fitted on validation or test: log-mel CMVN is computed
independently per recording from its audio. This offline, unlabeled
normalization uses the complete recording and is not a train-fitted scaler.

Speaker embeddings come from the pretrained
[SpeechBrain ECAPA model](https://huggingface.co/speechbrain/spkrec-ecapa-voxceleb);
embeddings are L2-normalized for cosine-distance clustering, and average
linkage with a distance cut estimates speaker count without a reference count.
The selected production settings remain window=2 s, hop=2 s, threshold=0.9;
they were chosen on validation only, first minimizing speaker-count error
and then pooled DER. See [models/speaker_config.json](models/speaker_config.json)
and [models/speaker_tuning.json](models/speaker_tuning.json).

The validation-only follow-up compares average vs complete linkage, three
nearby distance cuts, and filtering speech regions shorter than 0.5 s against
no duration filter. It uses the same TS3004d/ES2011c excerpts, 2 s windows,
and DER scorer, with both trained-VAD and union-oracle speech regions. To
reproduce it, run
`python scripts/compare_speaker_clustering.py --parquet data/ami/sdm/validation/0000.parquet`;
the complete configuration-by-meeting results are saved in
[models/speaker_clustering_validation.json](models/speaker_clustering_validation.json).
The full-system pooled results (reference counts: 4/4) are:

| Minimum region | Linkage | Cut | Estimated speakers (TS3004d / ES2011c) | Pooled DER |
|---:|---|---:|---:|---:|
| 0.0 s | Average | 0.850 | 10 / 7 | 27.27% |
| 0.0 s | Average | 0.900 | 5 / 4 | 31.59% |
| 0.0 s | Average | 0.925 | 4 / 3 | 42.11% |
| 0.0 s | Complete | 0.850 | 35 / 16 | 50.08% |
| 0.0 s | Complete | 0.900 | 25 / 13 | 44.06% |
| 0.0 s | Complete | 0.925 | 21 / 12 | 38.33% |
| 0.5 s | Average | 0.850 | 10 / 7 | 27.20% |
| 0.5 s | Average | 0.900 | 5 / 4 | 31.52% |
| 0.5 s | Average | 0.925 | 4 / 3 | 42.04% |
| 0.5 s | Complete | 0.850 | 35 / 16 | 50.01% |
| 0.5 s | Complete | 0.900 | 25 / 13 | 43.99% |
| 0.5 s | Complete | 0.925 | 21 / 12 | 38.26% |

The lowest DER in the follow-up grid was 27.20% at 0.850 with filtering,
but this produced 10 and 7 speaker labels for two four-speaker meetings.
The original selection prioritized speaker-count accuracy before DER.
At the selected 0.900 cut, filtering improved DER by just 0.07 percentage
points and removed 0.355 s of speech. The deployed model keeps short turns.
Lower cuts over-cluster and higher cuts under-cluster; complete linkage
over-clusters throughout this range. This experiment does not change held-out
test scores or the production config.

On these same 360 s-per-meeting samples at the frozen full-system setting,
55.255 speaker-seconds were missed: 41.780 during reference overlap and
13.475 outside overlap. Union-oracle activity removed the non-overlap missed
time but retained 41.780 s during overlap. Of 91.055 speaker-seconds of
confusion, 84.935 occurred outside overlap and 6.120 during overlap, so
incorrect speaker grouping/turn assignment is a larger confusion source than
overlap alone. Post-hoc inspection found 133 of 335 full-system windows
intersected multiple reference speakers (112 intersected simultaneous
reference overlap); these labels were not used during inference. The output
statistics describe the original single-label baseline above, before the
overlap-aware extension.

## Upload calibration

Run `python scripts/check_short_vad.py` after downloading validation. It takes first, middle and last clips at 30, 60 and 180 seconds from TS3004d and ES2011c. The 18 excerpts overlap and are calibration examples, so they cannot establish generalization to other rooms. Each excerpt has independent log-mel normalization. See [sweep](results/short_vad_validation.txt) for the frame probability threshold and optional dB offset above the tenth percentile. The score is binary speech error with a ±250 ms collar.

| Threshold | Energy gate | Missed s | False alarm s | Error |
|---|---|---:|---:|---:|
| 0.60 | Off | 43.275 | 273.675 | 45.61% |
| 0.95 | Off | 86.995 | 133.955 | 31.80% |
| 0.98 | +5 dB | 121.245 | 85.210 | 29.71% |

The 0.95 setting keeps 34.25 more seconds of speech than the lowest-error setting and needs no energy gate. It still misses more speech than the original 0.60 threshold. The service accepts recordings up to 180 seconds. Longer offline inputs retain the checkpoint threshold. An explicit threshold overrides either choice. Weights were unchanged.

## Overlap and evaluation

The count detector predicts silence, one, two or three-plus speakers. Its active regions are intersected with VAD output. The oracle replaces that mask with the union of reference intervals and intersects the same predicted counts with it. No reference identities, speaker counts or individual turn boundaries are supplied to clustering. Excess predicted speakers can still count as false alarms inside true speech.

ECAPA windows with over 15% predicted overlap are excluded from clustering when clean windows exist. The nearest established labels within four seconds supply additional tracks. Fully mixed clips may require mixed embeddings. Quiet voices, rapid changes and a speaker with no clean nearby turn remain difficult.

For training use Python 3.12, CPU Torch and torchaudio 2.5.1, project runtime requirements and PyArrow 15–19. Download validation first. Run `python scripts/train_vad.py` and `python scripts/train_overlap.py` in a separate working copy if retraining, since they replace checkpoints. See [training log](models/TRAINING_LOG.md). For evaluation use the committed weights.
