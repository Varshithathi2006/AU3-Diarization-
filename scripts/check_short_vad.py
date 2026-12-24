"""Compare operating points on fixed validation clips only."""
from pathlib import Path
import numpy as np
from evaluate_diarization import (TUNE_MEETINGS, iter_meetings, decode_wav_bytes,
    load_trained_vad, reference_from_row, clip_segments, Segment, score, pool)
from au3.trained_vad import probabilities_to_segments
from au3.vad import frame_energies_db, VadConfig


def main():
    vad = load_trained_vad()
    results = {}
    for name, _, row in iter_meetings(Path("data/ami/sdm/validation/0000.parquet"), TUNE_MEETINGS):
        x, sr = decode_wav_bytes(row["audio"]["bytes"], max_duration_s=14400)
        for length in (30, 60, 180):
            last = len(x) // sr - length
            for start in (0, last // 2, last):
                clip = x[start * sr:(start + length) * sr]
                ref = [Segment("speech", s.start - start, s.end - start)
                       for s in clip_segments(reference_from_row(row), start, start + length)]
                probs = vad.probabilities(clip, sr)
                _, db = frame_energies_db(clip, sr, VadConfig(frame_ms=25))
                for threshold in (0.6, 0.8, 0.9, 0.95, 0.98):
                    for offset in (0, 5, 8):
                        p = probs.copy()
                        if offset:
                            p[db < np.percentile(db, 10) + offset] = 0
                        hyp = probabilities_to_segments(p, length, threshold=threshold,
                                                        post=vad._post_config())
                        results.setdefault((threshold, offset), {})[name, length, start] = score(ref, hyp)
    for params, scores in results.items():
        total = pool(scores)
        print(params, {k: round(total[k], 5) for k in ("missed_s", "false_alarm_s", "total_ref_s", "der")})


if __name__ == "__main__":
    main()
