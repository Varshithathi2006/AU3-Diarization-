import itertools
import math
import random
import unittest

from au3.der import _hungarian_max, diarization_error_rate
from au3.types import Segment


def seg(speaker, start, end):
    return Segment(speaker=speaker, start=start, end=end)


class TestDer(unittest.TestCase):
    def test_perfect_with_different_labels(self):
        ref = [seg("A", 0, 2), seg("B", 2, 4)]
        hyp = [seg("X", 0, 2), seg("Y", 2, 4)]
        r = diarization_error_rate(ref, hyp, collar=0)
        self.assertEqual(r.der, 0.0)
        self.assertEqual(r.mapping, {"A": "X", "B": "Y"})
        self.assertEqual(r.total_ref_s, 4.0)

    def test_confusion(self):
        # One hypothesis speaker for two reference speakers: the second
        # speaker's 2 s are confusion, not missed speech.
        ref = [seg("A", 0, 2), seg("B", 2, 4)]
        hyp = [seg("X", 0, 4)]
        r = diarization_error_rate(ref, hyp, collar=0)
        self.assertAlmostEqual(r.confusion_s, 2.0)
        self.assertAlmostEqual(r.missed_s, 0.0)
        self.assertAlmostEqual(r.false_alarm_s, 0.0)
        self.assertAlmostEqual(r.der, 0.5)

    def test_missed_and_false_alarm(self):
        ref = [seg("A", 0, 4)]
        hyp = [seg("X", 1, 3), seg("X", 5, 6)]  # 2 s missed, 1 s false alarm
        r = diarization_error_rate(ref, hyp, collar=0)
        self.assertAlmostEqual(r.missed_s, 2.0)
        self.assertAlmostEqual(r.false_alarm_s, 1.0)
        self.assertAlmostEqual(r.confusion_s, 0.0)
        self.assertAlmostEqual(r.der, 3.0 / 4.0)

    def test_overlap_both_speakers_found(self):
        ref = [seg("A", 0, 3), seg("B", 1, 4)]  # overlap 1-3
        hyp = [seg("X", 0, 3), seg("Y", 1, 4)]
        r = diarization_error_rate(ref, hyp, collar=0)
        self.assertEqual(r.der, 0.0)
        self.assertEqual(r.total_ref_s, 6.0)  # speaker-time denominator

    def test_overlap_only_one_speaker_found_is_missed(self):
        ref = [seg("A", 0, 3), seg("B", 1, 4)]
        hyp = [seg("X", 0, 4)]
        r = diarization_error_rate(ref, hyp, collar=0)
        # Mapping X->A (3 s) beats X->B (3 s) either way; the overlapped
        # second speaker contributes 2 s missed, plus 1 s confusion for
        # the non-overlapped tail of the unmapped speaker.
        self.assertAlmostEqual(r.missed_s, 2.0)
        self.assertAlmostEqual(r.confusion_s, 1.0)
        self.assertAlmostEqual(r.der, 0.5)

    def test_extra_speaker_during_speech_is_false_alarm(self):
        ref = [seg("A", 0, 2)]
        hyp = [seg("X", 0, 2), seg("Y", 0, 2)]
        r = diarization_error_rate(ref, hyp, collar=0)
        self.assertAlmostEqual(r.false_alarm_s, 2.0)
        self.assertAlmostEqual(r.confusion_s, 0.0)

    def test_overlap_can_be_excluded(self):
        ref = [seg("A", 0, 3), seg("B", 1, 4)]
        hyp = [seg("X", 0, 4)]
        r = diarization_error_rate(ref, hyp, collar=0, score_overlap=False)
        # Only 0-1 (A) and 3-4 (B) scored; X maps to one of them.
        self.assertAlmostEqual(r.total_ref_s, 2.0)
        self.assertAlmostEqual(r.confusion_s, 1.0)
        self.assertAlmostEqual(r.missed_s, 0.0)

    def test_collar_excludes_boundary_error(self):
        ref = [seg("A", 1.0, 3.0)]
        hyp = [seg("X", 1.2, 3.2)]  # boundaries off by 0.2 s
        with_collar = diarization_error_rate(ref, hyp, collar=0.25)
        self.assertEqual(with_collar.der, 0.0)
        without = diarization_error_rate(ref, hyp, collar=0)
        self.assertAlmostEqual(without.missed_s, 0.2)
        self.assertAlmostEqual(without.false_alarm_s, 0.2)
        self.assertAlmostEqual(without.der, 0.2)

    def test_empty_hypothesis_is_all_missed(self):
        r = diarization_error_rate([seg("A", 0, 2)], [], collar=0)
        self.assertAlmostEqual(r.missed_s, 2.0)
        self.assertAlmostEqual(r.der, 1.0)

    def test_empty_reference_and_hypothesis(self):
        r = diarization_error_rate([], [], collar=0)
        self.assertEqual(r.der, 0.0)
        self.assertEqual(r.total_ref_s, 0.0)

    def test_empty_reference_with_hypothesis_is_infinite_der(self):
        r = diarization_error_rate([], [seg("X", 0, 1.5)], collar=0)
        self.assertAlmostEqual(r.false_alarm_s, 1.5)
        self.assertTrue(math.isinf(r.der))

    def test_duplicate_same_speaker_segments_do_not_double_count(self):
        ref = [seg("A", 0, 2), seg("A", 1, 3)]
        hyp = [seg("X", 0, 3)]
        r = diarization_error_rate(ref, hyp, collar=0)
        self.assertEqual(r.der, 0.0)
        self.assertAlmostEqual(r.total_ref_s, 3.0)

    def test_optimal_mapping_beats_greedy(self):
        # Co-occurrence: A-X 10, A-Y 9, B-X 9, B-Y 0. Greedy A->X leaves
        # B unmatched (10 correct); optimal A->Y, B->X gives 18 correct.
        ref = [seg("A", 0, 19), seg("B", 19, 28)]
        hyp = [seg("X", 0, 10), seg("Y", 10, 19), seg("X", 19, 28)]
        r = diarization_error_rate(ref, hyp, collar=0)
        self.assertEqual(r.mapping, {"A": "Y", "B": "X"})
        self.assertAlmostEqual(r.confusion_s, 10.0)

    def test_invalid_inputs(self):
        with self.assertRaises(ValueError):
            diarization_error_rate([seg("A", 0, 1)], [], collar=-0.1)
        with self.assertRaises(ValueError):
            Segment(speaker="A", start=2, end=2)
        with self.assertRaises(ValueError):
            Segment(speaker="", start=0, end=1)

    def test_sweep_line_matches_naive_on_random_cases(self):
        # The scorer uses a sweep line for speed; check it against a
        # naive per-interval rescan (with brute-force speaker mapping)
        # on many small random cases, collars and overlap settings.
        def naive(ref, hyp, collar, score_overlap):
            points = {0.0}
            for s in ref + hyp:
                points.update((s.start, s.end))
            bounds = [t for s in ref for t in (s.start, s.end)]
            for b in bounds:
                points.update((max(0.0, b - collar), b + collar))
            intervals, co, total = [], {}, 0.0
            for a, b in zip(sorted(points), sorted(points)[1:]):
                if b - a <= 1e-12:
                    continue
                mid = (a + b) / 2
                if any(x - collar <= mid < x + collar for x in bounds):
                    continue
                r = frozenset(s.speaker for s in ref if s.start <= mid < s.end)
                h = frozenset(s.speaker for s in hyp if s.start <= mid < s.end)
                if not score_overlap and len(r) > 1:
                    continue
                intervals.append((b - a, r, h))
                total += len(r) * (b - a)
                for x in r:
                    for y in h:
                        co[x, y] = co.get((x, y), 0.0) + (b - a)
            rl = sorted({s.speaker for s in ref})
            hl = sorted({s.speaker for s in hyp})
            best, mapping = -1.0, {}
            options = hl + [None] * max(0, len(rl) - len(hl))
            for perm in itertools.permutations(options, len(rl)) if rl else [()]:
                value = sum(co.get((r, h), 0.0) for r, h in zip(rl, perm) if h)
                if value > best:
                    best = value
                    mapping = {r: h for r, h in zip(rl, perm)
                               if h and co.get((r, h), 0.0) > 0}
            missed = fa = conf = 0.0
            for d, r, h in intervals:
                correct = sum(1 for x in r if mapping.get(x) in h)
                missed += max(0, len(r) - len(h)) * d
                fa += max(0, len(h) - len(r)) * d
                conf += (min(len(r), len(h)) - correct) * d
            return missed, fa, conf, total

        rng = random.Random(7)
        for _ in range(200):
            def make(labels):
                out = []
                for _ in range(rng.randint(0, 8)):
                    a = round(rng.uniform(0, 5), 2)
                    out.append(seg(rng.choice(labels), a,
                                   a + round(rng.uniform(0.05, 1.5), 2)))
                return out
            ref, hyp = make("ABC"), make("XYZ")
            collar = rng.choice([0.0, 0.1, 0.25])
            overlap = rng.random() < 0.5
            got = diarization_error_rate(ref, hyp, collar=collar,
                                         score_overlap=overlap)
            expected = naive(ref, hyp, collar, overlap)
            for value, want in zip(
                (got.missed_s, got.false_alarm_s, got.confusion_s,
                 got.total_ref_s), expected):
                self.assertAlmostEqual(value, want, places=9)


class TestHungarian(unittest.TestCase):
    def test_matches_brute_force_on_random_matrices(self):
        rng = random.Random(42)
        for n in range(1, 7):
            for _ in range(50):
                weights = [[rng.random() * 10 for _ in range(n)] for _ in range(n)]
                pairs = _hungarian_max(weights)
                got = sum(weights[i][j] for i, j in pairs)
                best = max(
                    sum(weights[i][perm[i]] for i in range(n))
                    for perm in itertools.permutations(range(n))
                )
                self.assertAlmostEqual(got, best, places=9)

    def test_rectangular(self):
        pairs = _hungarian_max([[1.0, 5.0, 2.0], [4.0, 1.0, 3.0]])
        self.assertEqual(sorted(pairs), [(0, 1), (1, 0)])


if __name__ == "__main__":
    unittest.main()
