"""Independent, standard-library EMG signal and spectral calculations."""
from __future__ import annotations
import cmath
import math
import random


def validate_signal(samples, min_length=1):
    if isinstance(samples, (str, bytes)):
        raise ValueError("signal must be a numeric sequence")
    try:
        values = tuple(float(x) for x in samples)
    except (TypeError, ValueError) as exc:
        raise ValueError("signal must be a numeric sequence") from exc
    if len(values) < min_length or any(not math.isfinite(x) for x in values):
        raise ValueError("signal is short, empty, or non-finite")
    return values


def validate_fs(fs):
    try:
        fs = float(fs)
    except (TypeError, ValueError) as exc:
        raise ValueError("sampling frequency must be positive and finite") from exc
    if not math.isfinite(fs) or fs <= 0:
        raise ValueError("sampling frequency must be positive and finite")
    return fs


def validate_window(length, size, overlap=0):
    if isinstance(size, bool) or not isinstance(size, int) or size < 1:
        raise ValueError("window size must be a positive integer")
    if isinstance(overlap, bool) or not isinstance(overlap, int) or not 0 <= overlap < size:
        raise ValueError("overlap must be an integer in [0, size)")
    if size > length:
        raise ValueError("window exceeds signal length")
    return size - overlap


def segment(samples, size, overlap=0, include_partial=False):
    x = validate_signal(samples)
    stride = validate_window(len(x), size, overlap)
    if not isinstance(include_partial, bool):
        raise ValueError("include_partial must be bool")
    windows = [x[i:i + size] for i in range(0, len(x) - size + 1, stride)]
    next_start = len(windows) * stride
    if include_partial and next_start < len(x) and next_start + size > len(x):
        windows.append(x[next_start:])
    return tuple(windows)


def rms(samples):
    x = validate_signal(samples)
    return math.sqrt(sum(v * v for v in x) / len(x))


def zscore(samples):
    x = validate_signal(samples)
    mean = sum(x) / len(x)
    sd = math.sqrt(sum((v - mean) ** 2 for v in x) / len(x))
    if sd == 0:
        raise ValueError("constant signal has zero standard deviation")
    return tuple((v - mean) / sd for v in x)


def subtract_reference_mean(samples, reference_samples):
    """Explicit mean subtraction, not the paper's unresolved RMS baseline."""
    x = validate_signal(samples)
    ref = validate_signal(reference_samples)
    mean = sum(ref) / len(ref)
    return tuple(v - mean for v in x)


def _fft(values):
    """Radix-2 FFT with an exact slow DFT fallback for other sizes."""
    n = len(values)
    if n == 1:
        return (complex(values[0]),)
    if n & (n - 1):
        if n > 1024:
            raise ValueError("non-power-of-two FFT above 1024 samples requires a numerical FFT library")
        return tuple(sum(values[t] * cmath.exp(-2j * math.pi * k * t / n)
                         for t in range(n)) for k in range(n))
    even, odd = _fft(values[::2]), _fft(values[1::2])
    out = [0j] * n
    for k in range(n // 2):
        twiddle = cmath.exp(-2j * math.pi * k / n) * odd[k]
        out[k], out[k + n // 2] = even[k] + twiddle, even[k] - twiddle
    return tuple(out)


def fft_spectrum(samples, fs):
    x = validate_signal(samples)
    fs = validate_fs(fs)
    transformed = _fft(x)
    count = len(x) // 2 + 1
    return (tuple(k * fs / len(x) for k in range(count)),
            tuple(abs(transformed[k]) * (1 if k == 0 or (len(x) % 2 == 0 and k == len(x) // 2) else 2) / len(x)
                  for k in range(count)))


def welch_psd(samples, fs, size=512, overlap=256, window="hann", detrend=True):
    x = validate_signal(samples)
    fs = validate_fs(fs)
    windows = segment(x, size, overlap)
    if window not in ("hann", "hamming", "rectangular"):
        raise ValueError("unsupported window")
    if not isinstance(detrend, bool):
        raise ValueError("detrend must be bool")
    if window == "hann":
        weights = tuple(0.5 - 0.5 * math.cos(2 * math.pi * i / size) for i in range(size))
    elif window == "hamming":
        weights = tuple(0.54 - 0.46 * math.cos(2 * math.pi * i / size) for i in range(size))
    else:
        weights = (1.0,) * size
    norm = fs * sum(v * v for v in weights)
    if norm == 0:
        raise ValueError("window has zero energy")
    sums = [0.0] * (size // 2 + 1)
    for part in windows:
        mean = sum(part) / size if detrend else 0.0
        spec = _fft(tuple((v - mean) * w for v, w in zip(part, weights)))
        for k in range(len(sums)):
            factor = 1 if k == 0 or (size % 2 == 0 and k == size // 2) else 2
            sums[k] += factor * abs(spec[k]) ** 2 / norm
    return (tuple(k * fs / size for k in range(len(sums))),
            tuple(v / len(windows) for v in sums))


def _validate_spectrum(frequencies, values):
    f = validate_signal(frequencies)
    p = validate_signal(values)
    if len(f) != len(p) or f[0] < 0 or any(v < 0 for v in p):
        raise ValueError("invalid one-sided spectrum")
    if any(f[i] <= f[i - 1] for i in range(1, len(f))):
        raise ValueError("frequencies must increase")
    return f, p


def select_band(frequencies, values, low, high, fs):
    f, p = _validate_spectrum(frequencies, values)
    nyquist = validate_fs(fs) / 2
    if not all(isinstance(v, (int, float)) and math.isfinite(v) for v in (low, high)):
        raise ValueError("invalid band")
    if low < 0 or high <= low or high > nyquist:
        raise ValueError("band must lie within Nyquist")
    chosen = [(a, b) for a, b in zip(f, p) if low <= a <= high]
    if not chosen:
        raise ValueError("band contains no spectral bin")
    return tuple(a for a, _ in chosen), tuple(b for _, b in chosen)


def spectral_power(frequencies, psd, fs, band=None):
    f, p = _validate_spectrum(frequencies, psd)
    fs = validate_fs(fs)
    if len(f) < 2:
        raise ValueError("spectrum needs at least two bins")
    step = f[1] - f[0]
    if any(not math.isclose(f[i] - f[i - 1], step, rel_tol=1e-9)
           for i in range(2, len(f))):
        raise ValueError("PSD bins must be evenly spaced")
    if band is not None:
        f, p = select_band(f, p, band[0], band[1], fs)
    return sum(p) * step


def mav(samples):
    x = validate_signal(samples)
    return sum(abs(v) for v in x) / len(x)


def waveform_length(samples, normalized=False):
    x = validate_signal(samples, 2)
    if not isinstance(normalized, bool):
        raise ValueError("normalized must be bool")
    total = sum(abs(x[i] - x[i - 1]) for i in range(1, len(x)))
    return total / (len(x) - 1) if normalized else total


def _threshold(threshold):
    if not isinstance(threshold, (int, float)) or not math.isfinite(threshold) or threshold < 0:
        raise ValueError("threshold must be nonnegative and finite")
    return threshold


def zero_crossings(samples, threshold=0.0):
    x = validate_signal(samples, 2)
    t = _threshold(threshold)
    return sum(x[i - 1] * x[i] < 0 and abs(x[i] - x[i - 1]) > t
               for i in range(1, len(x)))


def slope_sign_changes(samples, threshold=0.0):
    x = validate_signal(samples, 3)
    t = _threshold(threshold)
    return sum((x[i] - x[i - 1]) * (x[i + 1] - x[i]) < 0
               and abs((x[i + 1] - x[i]) - (x[i] - x[i - 1])) > t
               for i in range(1, len(x) - 1))


def mean_frequency(frequencies, weights):
    f, w = _validate_spectrum(frequencies, weights)
    total = sum(w)
    if total <= 0:
        raise ValueError("zero spectral weight")
    return sum(a * b for a, b in zip(f, w)) / total


def median_frequency(frequencies, weights):
    f, w = _validate_spectrum(frequencies, weights)
    total = sum(w)
    if total <= 0:
        raise ValueError("zero spectral weight")
    running = 0.0
    for frequency, weight in zip(f, w):
        running += weight
        if running >= total / 2:
            return frequency
    return f[-1]


def band_median_frequency(frequencies, weights, low, high, fs):
    f, w = select_band(frequencies, weights, low, high, fs)
    return median_frequency(f, w)


def total_power(frequencies, psd, fs, band=None):
    return spectral_power(frequencies, psd, fs, band)


def kurtosis(samples, excess=True):
    x = validate_signal(samples, 2)
    mean = sum(x) / len(x)
    m2 = sum((v - mean) ** 2 for v in x) / len(x)
    if m2 == 0:
        raise ValueError("constant signal has undefined kurtosis")
    m4 = sum((v - mean) ** 4 for v in x) / len(x)
    return m4 / (m2 * m2) - (3 if excess else 0)


def variance_central_frequency(frequencies, weights):
    f, w = _validate_spectrum(frequencies, weights)
    center = mean_frequency(f, w)
    return sum(v * (hz - center) ** 2 for hz, v in zip(f, w)) / sum(w)


def frequency_ratio(frequencies, psd, fs, low_band, high_band):
    """Defined here as low-band power divided by high-band power."""
    low = spectral_power(frequencies, psd, fs, low_band)
    high = spectral_power(frequencies, psd, fs, high_band)
    if high <= 0:
        raise ValueError("zero high-band power")
    return low / high


def spectral_features(samples, fs, size=512, overlap=256, band=None):
    f, psd = welch_psd(samples, fs, size, overlap)
    if band is not None:
        selected_f, selected_p = select_band(f, psd, band[0], band[1], fs)
    else:
        selected_f, selected_p = f, psd
    return {
        "mean_frequency_hz": mean_frequency(selected_f, selected_p),
        "median_frequency_hz": median_frequency(selected_f, selected_p),
        "variance_central_frequency_hz2": variance_central_frequency(selected_f, selected_p),
        "total_power": total_power(f, psd, fs, band),
    }


def synthetic_signal(kind, fs=2000, duration=1.0, seed=0):
    """Deterministic software inputs, not clinical or disease simulations."""
    fs = validate_fs(fs)
    if not isinstance(duration, (int, float)) or not math.isfinite(duration) or duration <= 0:
        raise ValueError("duration must be positive and finite")
    n = round(fs * duration)
    if n < 1:
        raise ValueError("duration yields no samples")
    rng = random.Random(seed)
    out = []
    for i in range(n):
        t = i / fs
        if kind == "constant":
            value = 1.0
        elif kind == "sine":
            value = math.sin(2 * math.pi * 50 * t)
        elif kind == "mixed":
            value = math.sin(2 * math.pi * 20 * t) + 0.5 * math.sin(2 * math.pi * 80 * t)
        elif kind == "noise":
            value = rng.gauss(0, 1)
        elif kind == "amplitude_modulated":
            value = (1 + 0.4 * math.sin(2 * math.pi * 5 * t)) * math.sin(2 * math.pi * 50 * t)
        elif kind == "noisy_sine":
            value = math.sin(2 * math.pi * 50 * t) + 0.1 * rng.gauss(0, 1)
        else:
            raise ValueError("unknown synthetic signal kind")
        out.append(value)
    return tuple(out)


def confusion_metrics(tn, fp, fn, tp):
    counts = (tn, fp, fn, tp)
    if any(isinstance(v, bool) or not isinstance(v, int) or v < 0 for v in counts):
        raise ValueError("counts must be nonnegative integers")
    n = sum(counts)
    if n == 0:
        raise ValueError("empty confusion matrix")
    def ratio(a, b):
        return a / b if b else None
    return {
        "n": n,
        "accuracy": (tn + tp) / n,
        "sensitivity": ratio(tp, tp + fn),
        "specificity": ratio(tn, tn + fp),
        "precision": ratio(tp, tp + fp),
        "f1_class0": ratio(2 * tn, 2 * tn + fp + fn),
        "f1_class1": ratio(2 * tp, 2 * tp + fp + fn),
    }

