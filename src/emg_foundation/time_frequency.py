"""New post-publication STFT on the existing radix-two FFT for small demonstrations.

This is not the MATLAB program or spectrogram shown in the publication.
"""
import math
from .core import _fft, validate_signal, validate_fs, segment


def stft(samples, fs, size=512, overlap=256, nfft=None, window="hamming", detrend=False):
    """Return (times_s, frequencies_hz, complex_coefficients[frame][bin]).

    No centering, boundary extension, or trailing partial frame. Coefficients
    are divided by the window sum and retain the un-doubled positive-frequency
    complex phasors. FFT length must be a power of two.
    """
    x = validate_signal(samples)
    fs = validate_fs(fs)
    frames = segment(x, size, overlap)
    if nfft is None:
        nfft = size
    if isinstance(nfft, bool) or not isinstance(nfft, int) or nfft < size or nfft & (nfft - 1):
        raise ValueError("nfft must be a power of two at least as large as size")
    if window == "hamming":
        weights = tuple(0.54 - 0.46 * math.cos(2 * math.pi * i / size) for i in range(size))
    elif window == "hann":
        weights = tuple(0.5 - 0.5 * math.cos(2 * math.pi * i / size) for i in range(size))
    elif window == "rectangular":
        weights = (1.0,) * size
    else:
        raise ValueError("unsupported window")
    norm = sum(weights)
    if norm == 0:
        raise ValueError("window has zero sum")
    if not isinstance(detrend, bool):
        raise ValueError("detrend must be bool")
    stride = size - overlap
    times = tuple((j * stride + (size - 1) / 2) / fs for j in range(len(frames)))
    frequencies = tuple(k * fs / nfft for k in range(nfft // 2 + 1))
    coefficients = []
    for frame in frames:
        mean = sum(frame) / size if detrend else 0.0
        padded = [(v - mean) * w for v, w in zip(frame, weights)]
        padded.extend([0.0] * (nfft - size))
        transformed = _fft(padded)
        coefficients.append(tuple(transformed[k] / norm for k in range(nfft // 2 + 1)))
    return times, frequencies, tuple(coefficients)


def spectrogram_magnitude(coefficients):
    return tuple(tuple(abs(value) for value in frame) for frame in coefficients)


def spectrogram_power(coefficients):
    """Squared complex magnitude in signal-unit squared, not PSD."""
    return tuple(tuple(abs(value) ** 2 for value in frame) for frame in coefficients)
