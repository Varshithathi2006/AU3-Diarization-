# Scaling answers · AU-3

## 1. Eight-hour recordings

With my 2-second window and 2-second hop, eight hours of continuous speech gives 8 × 3,600 ÷ 2 = 14,400 windows. A full float64 distance table takes 14,400² × 8 = 1.66 GB. SciPy stores 14,400 × 14,399 ÷ 2 = 103,672,800 unique pairs, about 829 MB before linkage overhead. Actual counts vary because short speech regions get a window, tails can overlap and predicted overlap can remove windows.

I would process 48 ten-minute blocks. At 300 windows per block, distances take 300 × 299 ÷ 2 × 8 = 358,800 bytes. Assuming five local clusters per block, the global pass compares 240 centroids, another 229,440 bytes. I would retain a few clean examples per cluster to check uncertain merges. The risk is that an incorrect local merge hides a rare speaker before the global pass.

## 2. Live labels

I can display incoming audio immediately. My current detector normalizes the entire recording and uses future context, so I would switch to running normalization and buffered inference, then recheck validation error. I would show provisional speech activity first and assign a tentative speaker after about two seconds of clean audio plus processing time.

The overlap code looks up to four seconds away for a clean turn. That means an interruption may gain a second label after the next person speaks. I would give each segment a stable ID, mark tentative labels with a dashed border and update the same segment without moving the playback cursor. A 30-second revision buffer holds about 15 continuous windows. I would measure label changes per minute and time to a stable label. A longer buffer allows more corrections but makes users wait longer for certainty.

## 3. Forty speakers

I expect speaker grouping to fail first. Forty speakers create 40 × 39 ÷ 2 = 780 possible voice pairs, compared with six for four speakers. A person who speaks once may have just one noisy embedding, especially if their interjection shares a two-second window with another voice.

I already saw sensitivity on two four-speaker validation excerpts. At a cosine distance cut of 0.85, average linkage returned 10 and 7 labels. At 0.90 it returned 5 and 4. At 0.925 it returned 4 and 3.

From the output I would track the number of labels, the fraction with only one turn, and each label’s share of speaker-time. I would also compare nearby thresholds on validation recordings. Big changes suggest unstable grouping. These are warning signs because a meeting can genuinely have many silent participants. I would preserve uncertain singletons for review, accepting some extra speaker rows.

## 4. The same people every week

With opt-in enrollment, I would keep a pseudonymous ID, model version, consent expiry, clean sample count and a normalized 192-dimensional float32 voice centroid. Forty profiles take 40 × 192 × 4 = 30,720 bytes before metadata. I would keep names separately and discard raw enrollment clips after processing.

I would compare clean meeting clusters with enrolled profiles by cosine distance. I would calibrate an acceptance threshold on separate known and unknown speakers and require a margin over the next candidate. Ambiguous matches stay anonymous. Only confirmed clean turns update a profile, because one wrong update can spread across 52 meetings.

Even small voice profiles can identify people and reveal attendance. I would encrypt them, restrict access by workspace, audit lookups, support deletion and prohibit cross-customer matching. The cost of conservative matching is more requests for confirmation.

## 5. Air-gapped site

The Docker build pulls the Python base image, installs packages and downloads the pinned SpeechBrain ECAPA model. At startup the health check loads ECAPA. If local files are missing, the loader can fall back to Hugging Face. The AMI download script is only for training and evaluation.

I would build and sign the image on a connected machine, include both TCN checkpoints, speaker settings, ECAPA weights and all linked cache files, then transfer it through approved media. I would configure both services to use the imported image, disable builds and pulls, enable offline mode and fail readiness if assets are missing. I would test a cold start with outbound traffic blocked.

For a complaint, an on-site operator could inspect the affected time range, speech probabilities, overlap estimates, clean-window counts, clustering distances and model version. I would compare against an earlier build locally. No audio, embeddings or logs leave the site. Diagnostics can narrow the cause, but confirming identity may still require local human review.
