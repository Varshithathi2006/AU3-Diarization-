# AU-3 · Who spoke when?

Upload a PCM or IEEE float WAV (up to three minutes and 64 MiB), click a coloured turn to play it, or download the speaker timeline as JSON.

```sh
git clone https://github.com/Varshithathi2006/AU3-Diarization-.git
cd AU3-Diarization-
docker compose up
```

Open [localhost:8000](http://localhost:8000). The first build downloads CPU PyTorch and pinned [SpeechBrain ECAPA](https://huggingface.co/speechbrain/spkrec-ecapa-voxceleb) weights. No AMI files or GPU are needed to run the app.

```sh
curl http://localhost:8000/health
curl -F file=@samples/synthetic_two_bursts.wav http://localhost:8000/diarize
curl http://localhost:8000/diarize/JOB_ID
```

Replace JOB_ID with the returned ID. The sample contains synthetic tones for checking the upload path. The gateway serves the page and proxies requests. To limit CPU and memory use the model accepts one active job at a time. Concurrent uploads get HTTP 429. In-memory results expire on access after one hour or disappear on restart.

## System architecture

[![AU-3 architecture showing WAV upload, gateway, asynchronous CPU inference, speech and overlap detection, ECAPA clustering and the interactive timeline](results/architecture.svg)](results/architecture.svg)

## Current overlap-aware pipeline

A 44,401-parameter TCN detects speech. A second TCN estimates overlap within speech. ECAPA embeds two-second windows at a two-second hop. Average linkage at cosine distance 0.90 estimates the number of speakers. Nearby clean turns help identify simultaneous speakers.

On 18 validation clips, raising the speech threshold from 0.60 to 0.95 reduced binary speech error from 45.61% to 31.80%. False alarm time fell by 139.72 seconds, but missed time rose by 43.72 seconds. [Calibration and training](METHODS.md) cover the trade-off, energy baseline and speaker-disjoint split.

### Three AMI test meetings · first 180 seconds each

CPU: 12th Gen Intel(R) Core(TM) i5-12450H (12 logical processors) 15.68 GB total physical memory (16 GB). DER uses optimal label matching, excludes ±0.25 seconds around reference boundaries and counts overlapping speakers separately. Pooled rates use summed speaker-seconds. The oracle replaces only the speech mask with reference speech activity.

| Meeting | Run | Missed speech | False alarm | Speaker confusion | Total error rate |
|---|---|---:|---:|---:|---:|
| Pooled | Full system | 21.60% | 12.15% | 6.55% | 40.29% |
| Pooled | Perfect speech boundaries | 3.30% | 2.85% | 8.06% | 14.21% |
| EN2002b | Full system | 25.38% | 25.22% | 13.48% | 64.08% |
| EN2002b | Perfect speech boundaries | 7.36% | 4.89% | 9.83% | 22.08% |
| TS3003a | Full system | 23.77% | 6.84% | 5.56% | 36.16% |
| TS3003a | Perfect speech boundaries | 1.66% | 2.22% | 9.93% | 13.82% |
| ES2004c | Full system | 14.79% | 8.85% | 1.92% | 25.57% |
| ES2004c | Perfect speech boundaries | 2.26% | 2.01% | 3.51% | 7.78% |

Perfect activity reduces DER by 26.09 percentage points. For three-minute uploads I would improve speech detection first. Missed speaker-time drops from 58.51 to 8.94 seconds. Confusion rises slightly because moving boundaries changes the speaker windows. Predicted extra speakers can still cause false alarms during true speech. [Raw results](results/upload.json)

On the [first 60 seconds](results/short_diagnostic.json) of the same meetings, DER was 126.44%. A small denominator makes false alarms costly. The service returned 41.57 false-alarm speaker-seconds against 51.93 scored reference speaker-seconds. Very quiet openings remain difficult.

![Truth and predicted turns for the first minute of EN2002b](results/upload.svg)

The [earlier single-label system](METHODS.md) scored 31.97% DER on three complete meetings and 25.32% with perfect speech activity. These runs have different durations and algorithms. Their difference cannot establish whether overlap handling helped.

## Reproduce

For offline tests use Python 3.12 with `requirements.txt` and `requirements-data.txt`. Use the same CPU Torch wheels as the Dockerfile. Download only the two specified AMI SDM files.

```sh
python scripts/download_data.py --split both
PYTHONPATH=src python -m unittest discover -s tests -v
python scripts/check_short_vad.py
python scripts/evaluate_diarization.py --parquet data/ami/sdm/test/0000.parquet \
  --first-meetings 3 --config models/speaker_config.json --limit-s 180 \
  --output results/upload.json --timeline results/upload.svg
```

Remove `--limit-s 180` for offline full meetings and use different output names. The short-clip issue was noticed in test diagnostics. Threshold selection used validation only. The test excerpts are follow-up measurements.

AI tools assisted implementation, testing and documentation. Codex helped calibrate upload detection, align the oracle and service, fix Docker startup, add regression tests and verify browser and API flows. [Scaling answers](SCALING_ANSWERS.md)
