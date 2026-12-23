<div align="center">
  <h1>AU-3 Speech Project</h1>
  <p><strong>Who spoke when, from one distant microphone</strong></p>
  <p>Upload a meeting recording and explore speaker turns in your browser.</p>
  <p>
    <a href="#quick-start">Quick start</a> ·
    <a href="#evaluation">Evaluation</a> ·
    <a href="#method-and-data">Method &amp; data</a> ·
    <a href="#trade-offs-and-limitations">Limitations</a>
  </p>
</div>

## Quick start

```bash
git clone https://github.com/Varshithathi2006/AU3-Diarization-.git
cd AU3-Diarization-
docker compose up
```

Run these commands from the folder where you want the repository cloned.
Open <http://localhost:8000>. On first build, Docker downloads the pinned
ECAPA model; internet access is required. Inference uses CPU-only PyTorch.
The AMI dataset is not required to run the app.

<p align="center">
  <img src="results/architecture.svg" alt="AU-3 system architecture diagram" width="900">
</p>

### Try the sample

```bash
curl -F file=@samples/synthetic_two_bursts.wav http://localhost:8000/diarize
curl http://localhost:8000/diarize/<job_id>
curl http://localhost:8000/health
```

### API

| Method | Endpoint | Purpose |
|---|---|---|
| `POST` | `/diarize` | Upload a PCM WAV file; returns a job ID |
| `GET` | `/diarize/{job_id}` | Poll progress, then receive speaker/start/end segments |
| `GET` | `/health` | Check readiness and model versions |

Uploads are limited to 3 minutes. Invalid files return a clear error. The
sample is synthetic smoke audio, not a conversational recording.
Each result is a per-speaker interval; two speakers may have segments whose
timestamps overlap.

## Evaluation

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

The metric-only validation winner is average linkage at 0.900 with the 0.5 s
filter, but it improves pooled DER by only 0.07 percentage points over the
unfiltered frozen configuration, while discarding 0.355 s of speech in one
meeting. Keep the current 2 s / 2 s / 0.900 average-linkage production
configuration and do not enable the filter on this small validation sample.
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

### Overlap-aware diarization

A second compact TCN predicts frame-level speaker counts (silence, one, two,
or three-or-more) from the same 40-band log-mel features. It is trained on the
four speaker-disjoint AMI validation training meetings and selects its overlap
threshold on the two validation tuning meetings; the test split is not used.
Its exported NumPy weights run on CPU and are packaged with the app. No
additional pretrained model download or dependency is needed.
The existing `results/test.json` and headline DER table above describe the
single-speaker baseline before this extension; they are not measurements of
the overlap-aware model.

To retrain and score overlap-aware diarization:

```bash
pip install --index-url https://download.pytorch.org/whl/cpu \
  "torch==2.5.1+cpu" "torchaudio==2.5.1+cpu"
pip install -e ".[data]"
python scripts/train_overlap.py
python scripts/evaluate_overlap_diarization.py \
  --parquet data/ami/sdm/test/0000.parquet --first-meetings 1 \
  --max-duration-s 180 --output results/overlap_test.json
```

Overlap-only DER and overlap-detection precision/recall/F1 are reported
alongside non-overlap DER and full DER. The default evaluation duration is a
180-second excerpt per meeting, matching the service input limit; override it
to score longer excerpts.

The diarizer excludes windows with more than 15% predicted overlap from
speaker clustering, then uses nearby clean turns to carry established speaker
IDs through each overlap. Each active speaker remains a separate segment, so
their timestamps may overlap. The speaker count in a region is model-estimated;
three-or-more is supported but less reliable because such training examples
are comparatively rare. This is not source separation: when a clean second
speaker identity cannot be established nearby, the system does not invent a
speaker ID.

Only `sdm/validation/0000.parquet` and `sdm/test/0000.parquet` from
`diarizers-community/ami`, branch `refs/convert/parquet`, are used. Training
meetings (IB4010, IB4011, IS1008a, IB4001) and tune meetings (TS3004d,
ES2011c) have disjoint speakers. Dataset files stay out of Git; use
[scripts/download_data.py](scripts/download_data.py) to fetch them.

## Trade-offs and limitations

> **What to improve first:** perfect boundaries reduce pooled DER by
> 6.65 percentage points (31.97% to 25.32%). However, even with perfect
> binary speech activity, 15.80% speaker confusion and 9.52% overlap-related
> missed speaker-time remain. Speaker grouping/overlap is the larger residual
> bottleneck; improve it first, while continuing to reduce the full system's
> VAD false alarms and missed speech.

**Decision and cost:** the gateway uses Python's standard library to keep
the runtime simple. The trade-off is hand-maintained HTTP/multipart handling
and in-memory jobs that are lost on restart.

Input is PCM WAV only. Overlap detection and identities are estimates from a
single distant microphone; the system cannot recover a quiet participant
whose voice is entirely masked, and local-neighbor attribution can miss an
overlapping participant who has no nearby clean turn. Two-second embedding
windows can also span multiple speaker turns; very short speech regions are
embedded as-is in production. Three test meetings are a small evaluation.
Compose caps the model at
3 GiB and the gateway at 512 MiB. A 180-second repeated synthetic WAV
completed in 26.7 seconds with 2.40 GiB peak model-container memory in a
Docker runtime reporting about 7.6 GiB available. This is a constrained
runtime check, **not a measurement on a physical 8 GB laptop**. To scale for
multiple users, move jobs to a durable queue and result store, then scale
gateways and CPU workers independently.

## Verification and disclosure

`PYTHONPATH=src python -m unittest discover -s tests -v` — **all unit and API integration tests pass**.
Answers to the five scaling questions are in [SCALING_ANSWERS.md](SCALING_ANSWERS.md).
Docker Compose, readiness, sample upload/polling, and invalid-input handling
were also tested. AI assistance was used for implementation, testing, and
documentation; the submitter should be able to explain and modify the work.
No paid services are used. A walkthrough video still needs to be recorded.
