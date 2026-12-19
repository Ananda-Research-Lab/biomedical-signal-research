import math
import sys
import unittest
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from emg_foundation import *


class FoundationTests(unittest.TestCase):
    def test_validation(self):
        self.assertEqual(validate_signal([1, 2]), (1.0, 2.0))
        for x in ([], [float("nan")], [float("inf")], "abc"):
            with self.subTest(x=x), self.assertRaises(ValueError):
                validate_signal(x)
        for fs in (0, -1, float("nan"), float("inf")):
            with self.subTest(fs=fs), self.assertRaises(ValueError):
                validate_fs(fs)
        self.assertEqual(validate_fs(2000), 2000)

    def test_segmentation(self):
        self.assertEqual(segment(range(10), 4), ((0., 1., 2., 3.), (4., 5., 6., 7.)))
        self.assertEqual(len(segment(range(10), 4, 2)), 4)
        self.assertEqual(segment(range(10), 4, include_partial=True)[-1], (8., 9.))
        for size, overlap in ((0, 0), (4, 4), (11, 0), (4, -1)):
            with self.subTest(size=size, overlap=overlap), self.assertRaises(ValueError):
                segment(range(10), size, overlap)

    def test_amplitude_and_normalization(self):
        self.assertAlmostEqual(rms([3, 4]), math.sqrt(12.5))
        self.assertEqual(mav([-1, 2, -3]), 2)
        self.assertEqual(zscore([1, 3]), (-1, 1))
        self.assertEqual(subtract_reference_mean([2, 4], [1, 3]), (0, 2))
        with self.assertRaises(ValueError):
            zscore([2, 2])

    def test_time_features(self):
        self.assertEqual(waveform_length([1, 3, 2]), 3)
        self.assertEqual(waveform_length([1, 3, 2], normalized=True), 1.5)
        self.assertEqual(zero_crossings([-1, 1, -1, 0, 1]), 2)
        self.assertEqual(zero_crossings([-1, 1], threshold=2), 0)
        self.assertEqual(slope_sign_changes([0, 2, 0, 2]), 2)
        with self.assertRaises(ValueError):
            waveform_length([1])
        with self.assertRaises(ValueError):
            zero_crossings([1, 2], threshold=-1)

    def test_fft(self):
        f, m = fft_spectrum(synthetic_signal("sine", fs=256, duration=1), 256)
        self.assertEqual(f[m.index(max(m))], 50)
        self.assertAlmostEqual(max(m), 1.0, places=10)
        f, m = fft_spectrum([1, 0, -1], 3)
        self.assertEqual(len(f), 2)
        self.assertTrue(all(math.isfinite(v) for v in m))

    def test_welch(self):
        x = synthetic_signal("sine", fs=256, duration=2)
        f, p = welch_psd(x, 256, size=256, overlap=128, window="rectangular", detrend=False)
        self.assertEqual(f[p.index(max(p))], 50)
        self.assertAlmostEqual(spectral_power(f, p, 256), 0.5, places=9)
        self.assertEqual(len(segment(x, 256, 128)), 3)
        for kwargs in (dict(size=0), dict(size=256, overlap=256), dict(size=256, window="bad")):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                welch_psd(x, 256, **kwargs)

    def test_bands_and_power(self):
        f, p = welch_psd(synthetic_signal("mixed", fs=256), 256, 256, 0, "rectangular", False)
        self.assertEqual(select_band(f, p, 15, 25, 256)[0], tuple(range(15, 26)))
        self.assertAlmostEqual(total_power(f, p, 256), 0.625, places=9)
        self.assertAlmostEqual(total_power(f, p, 256, (15, 25)), 0.5, places=9)
        self.assertAlmostEqual(frequency_ratio(f, p, 256, (15, 25), (75, 85)), 4, places=8)
        for band in ((-1, 10), (5, 5), (0, 129), (20.1, 20.2)):
            with self.subTest(band=band), self.assertRaises(ValueError):
                select_band(f, p, *band, 256)
        with self.assertRaises(ValueError):
            frequency_ratio((0, 1, 2), (1, 0, 0), 4, (0, 1), (2, 2.1))

    def test_frequency_features(self):
        f, p = (0, 1, 2), (0, 1, 3)
        self.assertEqual(mean_frequency(f, p), 1.75)
        self.assertEqual(median_frequency(f, p), 2)
        self.assertEqual(band_median_frequency(f, p, 1, 2, 4), 2)
        self.assertAlmostEqual(variance_central_frequency(f, p), 0.1875)
        with self.assertRaises(ValueError):
            median_frequency(f, (0, 0, 0))
        with self.assertRaises(ValueError):
            spectral_features([0] * 256, 256, size=256, overlap=0)
        sf = spectral_features(synthetic_signal("sine", fs=256), 256, 256, 0)
        self.assertAlmostEqual(sf["median_frequency_hz"], 50, delta=1)

    def test_kurtosis(self):
        self.assertAlmostEqual(kurtosis([-1, -1, 1, 1]), -2)
        self.assertAlmostEqual(kurtosis([-1, -1, 1, 1], excess=False), 1)
        with self.assertRaises(ValueError):
            kurtosis([2, 2])

    def test_synthetic(self):
        for kind in ("constant", "sine", "mixed", "noise", "amplitude_modulated", "noisy_sine"):
            self.assertEqual(len(synthetic_signal(kind, 256)), 256)
            self.assertEqual(synthetic_signal(kind, 256, seed=9),
                             synthetic_signal(kind, 256, seed=9))
        self.assertNotEqual(synthetic_signal("noise", 256, seed=1),
                            synthetic_signal("noise", 256, seed=2))
        with self.assertRaises(ValueError):
            synthetic_signal("unknown")

    def test_confusion_matrices(self):
        expected = (
            ((53, 23, 19, 78), 131 / 173, 78 / 97, 53 / 76, 78 / 101, 53 / 74, 26 / 33),
            ((14, 3, 0, 18), 32 / 35, 1, 14 / 17, 18 / 21, 28 / 31, 12 / 13),
            ((7, 1, 0, 11), 18 / 19, 1, 7 / 8, 11 / 12, 14 / 15, 22 / 23),
        )
        for counts, *metrics in expected:
            actual = confusion_metrics(*counts)
            for key, value in zip(("accuracy", "sensitivity", "specificity", "precision",
                                   "f1_class0", "f1_class1"), metrics):
                self.assertAlmostEqual(actual[key], value)
        self.assertIsNone(confusion_metrics(1, 0, 1, 0)["precision"])
        for counts in ((0, 0, 0, 0), (-1, 0, 0, 1), (1.0, 0, 0, 1)):
            with self.subTest(counts=counts), self.assertRaises(ValueError):
                confusion_metrics(*counts)


if __name__ == "__main__":
    unittest.main()

