"""Readable research code derived from the author's inline EMG features."""
import numpy as np
from scipy.signal import welch, periodogram
from .core import validate_fs, _threshold
from scipy.stats import kurtosis


def _channel_matrix(data):
    if np.iscomplexobj(data):
        raise ValueError("expected real samples")
    x = np.asarray(data, dtype=float)
    if x.ndim == 1:
        x = x.reshape(-1, 1)
    if x.ndim != 2 or not x.shape[1] or x.shape[0] < 3 or not np.isfinite(x).all():
        raise ValueError("expected finite (samples, channels) data with at least 3 samples")
    return x


def feature_mav(data):
    x = _channel_matrix(data)
    return np.mean(np.abs(x), axis=0)


def feature_wl(data):
    """Historical normalized WL convention: sum absolute differences / N."""
    x = _channel_matrix(data)
    return np.sum(np.abs(np.diff(x, axis=0)), axis=0) / x.shape[0]


def feature_zc(data, threshold=1e-7):
    threshold = _threshold(threshold)
    x = _channel_matrix(data)
    d = np.diff(x, axis=0)
    return np.sum((x[1:] * x[:-1] < 0) & (np.abs(d) > threshold), axis=0) / x.shape[0]


def feature_ssc(data, threshold=1e-7):
    threshold = _threshold(threshold)
    x = _channel_matrix(data)
    left = x[1:-1] - x[:-2]
    right = x[2:] - x[1:-1]
    # Conventional SSC counts a change in slope sign at a peak or trough.
    return np.sum((left * right < 0) & (np.abs(left) > threshold) & (np.abs(right) > threshold), axis=0) / x.shape[0]


def feature_ssc_historical(data, threshold=1e-7):
    """Reference only: reproduces the surviving notebook's same-sign slope test."""
    x=_channel_matrix(data);left=x[1:-1]-x[:-2];right=x[2:]-x[1:-1]
    return np.sum((left*right>0)&((np.abs(left)>threshold)|(np.abs(right)>threshold)),axis=0)/x.shape[0]


def feature_mnf_historical(data, sampling_rate=2000):
    """Visible S01 convention: two-sided FFT magnitude weighted mean frequency."""
    x = _channel_matrix(data)
    fs = float(sampling_rate)
    if not np.isfinite(fs) or fs <= 0: raise ValueError("sampling_rate must be positive")
    f = np.fft.fftfreq(len(x), d=1/fs)
    magnitude = np.abs(np.fft.fft(x, axis=0))
    denom = magnitude.sum(axis=0)
    if np.any(denom == 0): raise ValueError("zero spectral magnitude")
    return (f[:, None] * magnitude).sum(axis=0) / denom


def _power(data, sampling_rate, *, averaged=False):
    x = _channel_matrix(data)
    fs = validate_fs(sampling_rate)
    if averaged:
        f, p = welch(x, fs=fs, axis=0, nperseg=min(256, len(x)),
                     window="hann", detrend="constant")
    else:
        f, p = periodogram(x, fs=fs, axis=0, detrend=False)
    total = p.sum(axis=0)
    if not np.isfinite(total).all() or np.any(total <= 0):
        raise ValueError("each channel needs finite positive spectral power")
    return f, p, total


def feature_mnf(data, sampling_rate=2000):
    """One-sided power centroid in Hz, including DC."""
    f, p, total = _power(data, sampling_rate)
    return (f[:, None] * p).sum(axis=0) / total


def feature_mdf(data, sampling_rate=2000):
    """First bin reaching half the one-sided power, in Hz."""
    f, p, total = _power(data, sampling_rate)
    return f[np.argmax(np.cumsum(p, axis=0) >= total / 2, axis=0)]


def feature_mdf_historical(data,sampling_rate=2000):
    """Reference only: original two-sided FFT magnitude cumulative-bin formula."""
    x=_channel_matrix(data);f=np.fft.fftfreq(len(x),d=1/float(sampling_rate));m=np.abs(np.fft.fft(x,axis=0))
    return np.array([f[np.searchsorted(np.cumsum(m[:,j]),m[:,j].sum()/2)] for j in range(x.shape[1])])


def feature_vcf(data, sampling_rate=2000):
    """Variance of frequency under Welch power weighting, in Hz squared."""
    f, p, total = _power(data, sampling_rate, averaged=True)
    mean = (f[:, None] * p).sum(axis=0) / total
    return ((f[:, None] - mean)**2 * p).sum(axis=0) / total


def feature_fr(data, sampling_rate=2000, low_hz=20, high_hz=450):
    """Exploratory fraction of Welch power in a closed band."""
    fs = validate_fs(sampling_rate)
    if not 0 <= low_hz < high_hz <= fs / 2:
        raise ValueError("invalid frequency band")
    f, p, total = _power(data, fs, averaged=True)
    mask = (f >= low_hz) & (f <= high_hz)
    if not mask.any():
        raise ValueError("band contains no bins")
    return p[mask].sum(axis=0) / total


def feature_kurtosis(data):
    x = _channel_matrix(data)
    if np.any(np.ptp(x, axis=0) == 0):
        raise ValueError("constant channel has undefined kurtosis")
    result = kurtosis(x, axis=0, fisher=True, bias=True)
    if not np.isfinite(result).all():
        raise ValueError("undefined kurtosis")
    return result


def extract_features(window, sampling_rate=2000):
    """Return 8 author-derived features, one value per channel, in fixed order.

    Order: MAV, normalized WL, ZC rate, conventional SSC rate, one-sided power
    MNF, one-sided power MDF, Welch PSD VCF, excess kurtosis. FR is omitted because its historical
    definition conflicts; call feature_fr explicitly for the documented variant.
    """
    x=_channel_matrix(window)
    return np.concatenate((feature_mav(x),feature_wl(x),feature_zc(x),feature_ssc(x),
                           feature_mnf(x,sampling_rate),feature_mdf(x,sampling_rate),
                           feature_vcf(x,sampling_rate),feature_kurtosis(x)))


def window_features(signal, window_samples=1000, stride_samples=1000, sampling_rate=2000):
    x=_channel_matrix(signal)
    if any(isinstance(v, bool) or not isinstance(v, (int, np.integer))
           for v in (window_samples, stride_samples)):
        raise ValueError("window and stride must be integer sample counts")
    if not 3 <= window_samples <= len(x) or stride_samples < 1:
        raise ValueError("invalid window or stride")
    return np.vstack([extract_features(x[i:i+window_samples],sampling_rate)
                      for i in range(0,len(x)-window_samples+1,stride_samples)])
