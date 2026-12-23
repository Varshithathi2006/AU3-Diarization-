# Scaling Questions — AU-3 Diarization

Each answer uses this system's frozen production settings (`window_s = 2.0`, `hop_s = 2.0`, `192`-dim ECAPA embeddings, average-linkage cosine clustering at `0.90`, `44,401`-param TCN VAD, `overlap-tcn-v1`).

## 1. Eight-hour recordings

An 8-hour recording is `8 * 3600 = 28,800 s`. With `window_s = 2.0` and `hop_s = 2.0`, continuous speech produces `28,800 / 2.0 = 14,400` speaker windows (assuming 70% speech activity: `~10,080` windows).

`scipy.spatial.distance.pdist` computes a condensed `float64` vector of `N * (N - 1) / 2` distances:
- At `N = 14,400`: `103,672,800 * 8 B = 829.4 MB` (a full `N x N` matrix is `1.66 GB`).
- At `N = 10,080`: `50,798,160 * 8 B = 406.4 MB` (`812.8 MB` full).

**How to avoid building it:**
1. **Merge adjacent windows first** or cluster in **fixed chunks** (e.g., 10-minute blocks of `<= 300` windows, `~360 KB` distance vector each), compute one L2-normalized centroid per local speaker cluster, then run a second global clustering pass only over those centroids (`~48` blocks * `~5` speakers = `240` centroids, `< 230 KB`).
2. Alternatively, use **online centroid assignment** (cosine similarity against running speaker centroids, creating a new cluster when max similarity `< 1 - 0.90`), which is `O(N * K)` memory (`~11 MB` for `N = 14,400`, `K = 192`).

## 2. Live labels

**Decided at once:**
- Frame-level speech/silence (`vad_tcn.npz`) and overlap (`overlap_tcn.npz`) using a causal or short lookahead buffer (1–2 s).
- Provisional turn boundaries and tentative speaker IDs by comparing each new `2.0 s` ECAPA embedding against running speaker centroids.

**Must be corrected later:**
- **Global speaker identity:** early turns may split one person into two IDs until more speech links them, or merge two similar voices until a clean contrast arrives.
- **Retrospective overlap attribution:** our overlap handler attributes simultaneous speakers from neighboring clean turns (`±4.0 s`), so the second speaker's identity may only become clear *after* the overlap ends.
- **Per-recording CMVN:** currently computed over the full file; streaming requires a running/exponential moving mean and variance.

**UI presentation:**
Render live segments as **provisional** (dashed border or muted badge) and **lock** segments once they age past a stabilization window (e.g., 30 s). When re-clustering merges or relabels earlier segments, update their row/color smoothly and show a subtle `"Labels refined"` indicator rather than jumping the scroll position.

## 3. Forty speakers

**What fails first:**
**Fixed-threshold agglomerative clustering (`distance_threshold = 0.90`) and ECAPA discriminability**, compounded by our `2.0 s` window length.
1. Single-utterance speakers (`1` window) have noisy embeddings and get **absorbed into the nearest large cluster** (under-clustering) or split off only if far from all 39 others; raising or lowering `0.90` trades false merges for false splits across 40 people.
2. With 40 participants in one room, short interjections (`< 2.0 s`) and overlaps mix multiple voices into one window, pulling clusters together.
3. The UI palette currently defines **8 colors** and cycles after 8 speakers.

**How to notice from the output alone (without labels):**
- **Speaker-count collapse or explosion:** `summarySpeakers` stays around 6–12 for a 40-person meeting, or jumps to 60+ with many 1-segment speakers.
- **Implausible turn distribution:** one or two dominant `SPEAKER_XX` rows accumulate most of the duration while many speakers have a single 2 s fragment.
- **High overlap-to-clean ratio** in the overlap track, leaving too few clean windows for clustering.

## 4. The same people every week

**What to store:**
- Do **not** store raw audio. Store only an **enrolled speaker profile**: an L2-normalized `192`-dim `float32` ECAPA centroid (`768 B` per person), a running sample count, an anonymous/display ID, and consent metadata.

**How to match across weeks:**
- After diarizing a weekly meeting, compute each cluster's clean centroid (excluding `>15%` overlap windows) and match against stored enrolled centroids via **Hungarian / linear-sum assignment** on cosine distance, accepting a match only below a strict verification threshold (e.g., cosine distance `< 0.55`, leaving unknown guests as `SPEAKER_XX`). Update matched centroids with a slow moving average only on high-confidence single-speaker turns.

**Privacy risks:**
- **Voiceprints are biometric PII** (GDPR/DPDP): embeddings can re-identify individuals and reconstruct speaker presence/attendance logs even without audio.
- **Embedding inversion risk:** neural embeddings can leak gender, age, health/accent traits, or partially reconstruct voice characteristics.
- **Mitigations:** explicit opt-in consent, encryption at rest, per-workspace retention TTLs, and hard deletion on request.

## 5. Air-gapped site

**What tries to download at startup/build:**
1. **`Dockerfile` build:** `pip install` from PyPI/PyTorch wheels and `EncoderClassifier.from_hparams(source="speechbrain/spkrec-ecapa-voxceleb", ...)` from Hugging Face Hub.
2. **Runtime fallback in `src/au3/speaker.py`:** if `AU3_SPEAKER_MODEL_DIR` is missing `hyperparams.yaml`, `_load()` tries to download `speechbrain/spkrec-ecapa-voxceleb` from Hugging Face.
3. **`scripts/download_data.py`:** fetches AMI Parquet files (training/eval only, not needed at runtime).

**How to package for air-gapped deployment:**
- Pre-build the Docker image on a connected build machine with `AU3_SPEAKER_MODEL_DIR=/opt/speechbrain` baked in (already done in `Dockerfile`), export via `docker save -o au3.tar`, verify checksums, and load on-site with `docker load -i au3.tar`. Set `HF_HUB_OFFLINE=1` so SpeechBrain never attempts outbound DNS/HTTP.

**Investigating wrong-label complaints without hearing audio:**
- Log **non-audio diagnostics per job**: VAD probability histogram, overlap-frame percentage, number of clean vs. excluded windows, pairwise cluster distance distribution, cluster sizes, and segment-length histogram.
- This distinguishes **VAD failure** (0% speech or 100% speech on noise), **overlap saturation**, and **clustering threshold drift** without ever exporting audio.
