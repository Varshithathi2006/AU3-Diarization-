# Who spoke when, from one distant microphone

Upload a WAV meeting recording (up to 3 minutes) and get timestamped,
speaker-labelled segments. The page shows one coloured row per speaker;
click a segment to play it.

## Run

```bash
docker compose up
```

Open <http://localhost:8000>. The first build needs internet access to
fetch the pinned, free ECAPA model; the AMI dataset is not needed to run
the product. The image installs CPU-only PyTorch. A shareable synthetic
smoke input is [`samples/synthetic_two_bursts.wav`](samples/synthetic_two_bursts.wav).

```bash
curl -F file=@samples/synthetic_two_bursts.wav http://localhost:8000/diarize
curl http://localhost:8000/diarize/<job_id>
curl http://localhost:8000/health
```

`POST /diarize` returns a job ID; `GET /diarize/{job_id}` reports
progress and then `speaker`, `start`, `end` segments. `/health` reports
model versions and readiness. Unsupported, empty, or over-3-minute
uploads return a readable error. Input is PCM WAV only.

## Test results

Measured on an **HP Victus 15-fa0xxx**, Intel Core i5-12450H, 15.7 GiB
RAM, Windows 11 Home (CPU). The test file was used only for this frozen,
final evaluation: the first three parquet rows were selected before
scoring; no test metric was used to change the system. DER uses a
**0.25 s collar** and **scores overlap**.

| Run | Missed speech | False alarm | Speaker confusion | Total error rate |
|---|---:|---:|---:|---:|
| Full system | 15.77% | 2.82% | 13.38% | 31.97% |
| Perfect speech boundaries | 9.52% | 0.00% | 16.20% | 25.72% |

| Test meeting | Full: missed / false alarm / confusion / total | Perfect boundaries: missed / false alarm / confusion / total |
|---|---:|---:|
| EN2002b.Array1-01.wav | 25.26% / 1.97% / 11.77% / 39.00% | 19.70% / 0.00% / 13.85% / 33.56% |
| TS3003a.Array1-01.wav | 12.72% / 8.65% / 6.23% / 27.59% | 1.51% / 0.00% / 11.22% / 12.73% |
| ES2004c.Array1-01.wav | 9.63% / 0.69% / 18.11% / 28.44% | 5.21% / 0.00% / 20.48% / 25.69% |

Truth-vs-output timeline (first 60 seconds of the first test meeting):
[`results/test_timeline.svg`](results/test_timeline.svg). Machine-readable
pooled and per-meeting scores: [`results/test.json`](results/test.json).

## Method, data, and limitations

The small 44,401-parameter PyTorch TCN speech detector was trained on
four AMI `sdm` validation meetings and compared with the energy-threshold
baseline; its weights run through NumPy in the product. On the two
speaker-disjoint validation tune meetings, pooled speech-only error was
**9.7%** for the TCN versus **23.7%** for the energy baseline. Training
details and logs are in [`models/TRAINING_LOG.md`](models/TRAINING_LOG.md).

Speaker count is estimated by average-linkage cosine clustering of
overlapping windows from the pretrained
[`speechbrain/spkrec-ecapa-voxceleb`](https://huggingface.co/speechbrain/spkrec-ecapa-voxceleb)
model (pinned revision recorded in `/health`); it is not read from labels.
Window length and clustering threshold were selected only on two
separated three-minute excerpts from each validation tune meeting. The
selection first minimizes validation excerpt speaker-count error and then
pooled DER, to avoid the lower-DER setting that severely over-split both
meetings. The frozen settings and sweep are in
[`models/speaker_config.json`](models/speaker_config.json) and
[`models/speaker_tuning.json`](models/speaker_tuning.json).

Only `sdm/validation/0000.parquet` and `sdm/test/0000.parquet` from
`diarizers-community/ami`, branch `refs/convert/parquet`, are used.
The validation speaker-disjoint split trains on IB4010, IB4011, IS1008a,
IB4001 and tunes on TS3004d, ES2011c. Dataset files stay under gitignored
`data/`; [`scripts/download_data.py`](scripts/download_data.py) fetches
only these named parquet files.

| Test meeting | Full DER | Perfect-boundary DER |
|---|---:|---:|
| EN2002b.Array1-01.wav | 39.00% | 33.56% |
| TS3003a.Array1-01.wav | 27.59% | 12.73% |
| ES2004c.Array1-01.wav | 28.44% | 25.69% |

**Which half to fix first:**
Replacing the speech detector with perfect reference boundaries reduces
pooled DER by **6.25 percentage points** (31.97% to 25.72%), mainly by
reducing missed speech from 15.77% to 9.52%. Fix speech detection first;
speaker confusion remains substantial (13.38% full-system, 16.20% with
perfect boundaries), so clustering is the next major target. The oracle
holds the speaker embedder and clustering fixed; its increased confusion
also shows that boundary changes can shift speaker clustering errors.

**Decision and cost:** keep the gateway/model API on Python's standard
library to keep the runtime small and easy to explain. The cost is
hand-maintained HTTP/multipart code and process-local jobs; a restart
loses queued results.

**What still fails / scaling:** PCM WAV only; the current window
assignment cannot reliably represent simultaneous speakers; three test
meetings are a small sample, and 8 GB hardware has not been benchmarked.
For multiple users, move jobs to a durable queue and shared result store,
then scale stateless gateways and CPU worker replicas independently.

## Verification and disclosure

Run tests with `PYTHONPATH=src python -m unittest discover -s tests -v`.
Record a short walkthrough showing `docker compose up`, an upload, the
progress display, and clicking a segment; explain the VAD and clustering
limits in your own words.

AI assistance was used for implementation, tests, debugging, and
documentation. The submitter should review and be able to explain and
change every part. No paid services are used.

# AU-3-Speech-Project
