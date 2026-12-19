"""Numerical reference checks; run with the Phase 3D scientific environment."""
import importlib.util
import math
import sys
import unittest
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from emg_foundation import fft_spectrum, welch_psd, stft, kurtosis, zscore

AVAILABLE = bool(importlib.util.find_spec("numpy") and importlib.util.find_spec("scipy"))
if AVAILABLE:
    import numpy as np
    from scipy import signal, stats


@unittest.skipUnless(AVAILABLE, "NumPy and SciPy are required for reference checks")
class ReferenceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.x = np.random.default_rng(17).standard_normal(1024)

    def test_fft_amplitude_numpy(self):
        _, actual = fft_spectrum(self.x, 2000)
        reference = np.abs(np.fft.rfft(self.x)) / len(self.x)
        reference[1:-1] *= 2
        np.testing.assert_allclose(actual, reference, rtol=0, atol=1e-12)

    def test_welch_scipy(self):
        for window in ("hann", "hamming", "rectangular"):
            with self.subTest(window=window):
                f, actual = welch_psd(self.x, 2000, 256, 128, window, True)
                fr, reference = signal.welch(
                    self.x, fs=2000, window="boxcar" if window == "rectangular" else window,
                    nperseg=256, noverlap=128, detrend="constant", scaling="density")
                np.testing.assert_allclose(f, fr, rtol=0, atol=1e-12)
                np.testing.assert_allclose(actual, reference, rtol=0, atol=1e-12)

    def test_stft_scipy_complex_coefficients(self):
        times, f, actual = stft(self.x[:512], 2000, 128, 64, 128, "hamming", False)
        fr, tr, reference = signal.stft(
            self.x[:512], fs=2000, window="hamming", nperseg=128, noverlap=64,
            nfft=128, detrend=False, boundary=None, padded=False, scaling="spectrum")
        np.testing.assert_allclose(f, fr, rtol=0, atol=1e-12)
        np.testing.assert_allclose(actual, reference.T, rtol=0, atol=1e-12)
        self.assertAlmostEqual(tr[0] - times[0], 0.5 / 2000)

    def test_population_kurtosis_and_zscore_scipy(self):
        self.assertAlmostEqual(kurtosis(self.x), stats.kurtosis(self.x, fisher=True, bias=True))
        np.testing.assert_allclose(zscore(self.x), stats.zscore(self.x, ddof=0), rtol=0, atol=1e-12)


if __name__ == "__main__":
    unittest.main()
