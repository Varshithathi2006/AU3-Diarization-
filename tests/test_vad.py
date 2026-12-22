import unittest

import numpy as np

from au3.vad import VadConfig, energy_vad

SR = 16000


def make_audio(bursts, duration_s=6.0, amplitude=0.5, noise=0.001, seed=0):
    rng = np.random.default_rng(seed)
    x = (rng.standard_normal(int(duration_s * SR)) * noise).astype(np.float32)
    t = np.arange(x.size) / SR
    for start, end in bursts:
        mask = (t >= start) & (t < end)
        x[mask] += (amplitude * np.sin(2 * np.pi * 200 * t[mask])).astype(np.float32)
    return x


class TestEnergyVad(unittest.TestCase):
    def test_silence_gives_no_segments(self):
        self.assertEqual(energy_vad(np.zeros(SR * 3, dtype=np.float32), SR), [])

    def test_empty_input(self):
        self.assertEqual(energy_vad(np.empty(0, dtype=np.float32), SR), [])

    def test_single_burst_boundaries_approximately_right(self):
        segments = energy_vad(make_audio([(2.0, 4.0)]), SR)
        self.assertEqual(len(segments), 1)
        self.assertAlmostEqual(segments[0].start, 2.0, delta=0.2)
        self.assertAlmostEqual(segments[0].end, 4.0, delta=0.2)

    def test_close_bursts_are_merged(self):
        segments = energy_vad(make_audio([(1.0, 2.0), (2.2, 3.0)]), SR)
        self.assertEqual(len(segments), 1)

    def test_distant_bursts_stay_separate(self):
        segments = energy_vad(make_audio([(0.5, 1.5), (4.0, 5.0)]), SR)
        self.assertEqual(len(segments), 2)

    def test_short_blip_is_dropped(self):
        config = VadConfig(min_speech_s=0.3, pad_s=0.0)
        segments = energy_vad(make_audio([(2.0, 2.05)]), SR, config)
        self.assertEqual(segments, [])

    def test_stereo_input_is_averaged(self):
        mono = make_audio([(1.0, 2.5)])
        stereo = np.stack([mono, mono], axis=1)
        segments = energy_vad(stereo, SR)
        self.assertEqual(len(segments), 1)

    def test_quiet_recording_still_triggers(self):
        segments = energy_vad(make_audio([(2.0, 4.0)], amplitude=0.01, noise=0.0002), SR)
        self.assertEqual(len(segments), 1)

    def test_absolute_threshold_override(self):
        config = VadConfig(threshold_db=-10.0)
        # Burst RMS is about -9 dBFS, noise far below: detected.
        self.assertEqual(len(energy_vad(make_audio([(2.0, 4.0)]), SR, config)), 1)
        config = VadConfig(threshold_db=0.0)
        self.assertEqual(energy_vad(make_audio([(2.0, 4.0)]), SR, config), [])

    def test_invalid_config(self):
        with self.assertRaises(ValueError):
            VadConfig(smooth_frames=4)


if __name__ == "__main__":
    unittest.main()
