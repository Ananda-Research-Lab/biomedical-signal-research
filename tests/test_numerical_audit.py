import cmath
import math
import random
import sys
import unittest
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from emg_foundation import (
    fft_spectrum, welch_psd, spectral_power, select_band, median_frequency,
    mean_frequency, variance_central_frequency, kurtosis, zero_crossings,
    slope_sign_changes, zscore, segment, stft, spectrogram_magnitude,
    spectrogram_power, synthetic_signal, frequency_ratio, rms, mav,
    waveform_length, spectral_features,
)


class NumericalAudit(unittest.TestCase):
    def test_fft_against_manual_dft_even_and_odd(self):
        for x in ((1, 2, 3, 4), (2, -1, 0, 4, 3)):
            f, amplitude = fft_spectrum(x, 20)
            self.assertEqual(len(f), len(x) // 2 + 1)
            self.assertAlmostEqual(f[1] - f[0], 20 / len(x))
            for k, actual in enumerate(amplitude):
                coefficient = sum(v * cmath.exp(-2j * math.pi * k * i / len(x))
                                  for i, v in enumerate(x))
                factor = 1 if k == 0 or (len(x) % 2 == 0 and k == len(x) // 2) else 2
                self.assertAlmostEqual(actual, factor * abs(coefficient) / len(x), places=12)

    def test_fft_dc_and_nyquist(self):
        self.assertEqual(fft_spectrum([3] * 8, 8)[1][0], 3)
        self.assertAlmostEqual(fft_spectrum([1, -1] * 4, 8)[1][-1], 1, places=12)
        with self.assertRaises(ValueError):
            fft_spectrum([0] * 1025, 1025)

    def test_welch_parseval_rectangular(self):
        rng = random.Random(22)
        x = tuple(rng.uniform(-1, 1) for _ in range(256))
        f, p = welch_psd(x, 256, 256, 0, "rectangular", False)
        self.assertAlmostEqual(spectral_power(f, p, 256), rms(x) ** 2, places=12)
        self.assertAlmostEqual(f[1] - f[0], 1)
        self.assertEqual(len(f), 129)

    def test_welch_window_power_identity(self):
        x = synthetic_signal("noisy_sine", 256, seed=3)
        f, p = welch_psd(x, 256, 256, 0, "hann", False)
        weights = [0.5 - 0.5 * math.cos(2 * math.pi * i / 256) for i in range(256)]
        expected = sum((a * b) ** 2 for a, b in zip(x, weights)) / sum(b * b for b in weights)
        self.assertAlmostEqual(spectral_power(f, p, 256), expected, places=11)
        self.assertAlmostEqual(spectral_power(f, p, 256), 0.5, delta=0.1)

    def test_welch_overlap_and_short(self):
        x = synthetic_signal("sine", 256, duration=2)
        self.assertEqual(len(segment(x, 128, 64)), 7)
        f, p = welch_psd(x, 256, 128, 64, "rectangular", False)
        self.assertAlmostEqual(f[1] - f[0], 2)
        self.assertEqual(f[p.index(max(p))], 50)
        for args in (([1], 1, 1, 0, "hann"), ([1, 2], 1, 3, 0, "hann")):
            with self.assertRaises(ValueError):
                welch_psd(*args)

    def test_frequency_band_boundaries_and_zero_power(self):
        f, p = (0, 10, 20, 30, 40), (0, 1, 2, 3, 4)
        self.assertEqual(select_band(f, p, 10, 30, 80)[0], (10., 20., 30.))
        self.assertEqual(spectral_power(f, p, 80, (10, 30)), 60)
        self.assertEqual(median_frequency(f, p), 30)
        self.assertEqual(mean_frequency(f, p), 30)
        self.assertEqual(variance_central_frequency(f, p), 100)
        with self.assertRaises(ValueError):
            median_frequency(f, (0, 0, 0, 0, 0))
        with self.assertRaises(ValueError):
            frequency_ratio(f, (0, 1, 0, 0, 0), 80, (0, 20), (30, 40))

    def test_time_feature_manual_values(self):
        x = (-2, 0, 3, -1)
        self.assertAlmostEqual(mav(x), 1.5)
        self.assertAlmostEqual(rms(x), math.sqrt(3.5))
        self.assertEqual(waveform_length(x), 9)
        self.assertEqual(zero_crossings(x), 1)
        self.assertEqual(slope_sign_changes(x), 1)
        self.assertEqual(zero_crossings((-1, 1), 2), 0)
        self.assertEqual(slope_sign_changes((0, 2, 0), 4), 0)
        self.assertAlmostEqual(kurtosis((-1, -1, 1, 1)), -2)
        with self.assertRaises(ValueError):
            zscore((0, 0))
        with self.assertRaises(ValueError):
            spectral_features((0,) * 256, 256, 256, 0)

    def test_stft_sinusoid_and_axes(self):
        x = synthetic_signal("sine", 256, duration=2)
        t, f, z = stft(x, 256, 256, 128, 512, "rectangular")
        self.assertEqual(len(t), 3)
        self.assertAlmostEqual(t[0], 127.5 / 256)
        self.assertEqual(f[1] - f[0], 0.5)
        self.assertEqual(f[spectrogram_power(z)[0].index(max(spectrogram_power(z)[0]))], 50)
        self.assertAlmostEqual(max(spectrogram_magnitude(z)[0]), 0.5, places=10)
        self.assertAlmostEqual(max(spectrogram_power(z)[0]), 0.25, places=10)

    def test_stft_mixed_and_burst(self):
        fs = 256
        x = tuple(math.sin(2 * math.pi * 20 * i / fs) +
                  0.5 * math.sin(2 * math.pi * 80 * i / fs) for i in range(512))
        t, f, z = stft(x, fs, 256, 128, 256, "rectangular")
        p = spectrogram_power(z)[0]
        self.assertAlmostEqual(p[f.index(20)] / p[f.index(80)], 4, places=10)
        burst = tuple(math.sin(2 * math.pi * 40 * i / fs) if 256 <= i < 512 else 0.0
                      for i in range(768))
        t, f, z = stft(burst, fs, 256, 0, 256, "rectangular")
        power = spectrogram_power(z)
        self.assertAlmostEqual(power[0][40], 0)
        self.assertGreater(power[1][40], 0.2)
        self.assertAlmostEqual(power[2][40], 0)

    def test_stft_sweep_phase_and_noise(self):
        fs = 256
        sweep = tuple(math.sin(2 * math.pi * (10 * i / fs + 40 * (i / fs) ** 2 / 4))
                      for i in range(512))
        _, f, z = stft(sweep, fs, 128, 0, 128, "hann")
        peaks = [f[row.index(max(row))] for row in spectrogram_power(z)]
        self.assertGreater(peaks[-1], peaks[0])
        phase = math.pi / 2
        a = tuple(math.cos(2 * math.pi * 20 * i / fs) for i in range(256))
        b = tuple(math.cos(2 * math.pi * 20 * i / fs + phase) for i in range(256))
        _, f, za = stft(a, fs, 256, 0, 256, "rectangular")
        _, _, zb = stft(b, fs, 256, 0, 256, "rectangular")
        self.assertAlmostEqual(cmath.phase(zb[0][20] / za[0][20]), phase, places=10)
        noise = synthetic_signal("noisy_sine", fs, seed=7)
        _, f, zn = stft(noise, fs, 256, 0, 256, "hamming")
        self.assertEqual(f[spectrogram_power(zn)[0].index(max(spectrogram_power(zn)[0]))], 50)

    def test_stft_invalid_inputs(self):
        for kwargs in (dict(size=0), dict(size=64, overlap=64),
                       dict(size=64, nfft=100), dict(size=64, nfft=32),
                       dict(size=64, window="bad")):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                stft([0] * 128, 256, **kwargs)
        with self.assertRaises(ValueError):
            stft([0] * 128, 0, size=64)


if __name__ == "__main__":
    unittest.main()

