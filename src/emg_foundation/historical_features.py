"""Readable research code derived from the author's inline EMG features."""
import numpy as np
from scipy.signal import welch
from scipy.stats import kurtosis


def _channel_matrix(data):
    x = np.asarray(data, dtype=float)
    if x.ndim == 1:
        x = x.reshape(-1, 1)
    if x.ndim != 2 or x.shape[0] < 3 or not np.isfinite(x).all():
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
    x = _channel_matrix(data)
    d = np.diff(x, axis=0)
    return np.sum((x[1:] * x[:-1] < 0) & (np.abs(d) > threshold), axis=0) / x.shape[0]


def feature_ssc(data, threshold=1e-7):
    x = _channel_matrix(data)
    left = x[1:-1] - x[:-2]
    right = x[2:] - x[1:-1]
    # Conventional SSC counts a change in slope sign at a peak or trough.
    return np.sum((left * right < 0) & (np.abs(left) > threshold) & (np.abs(right) > threshold), axis=0) / x.shape[0]


def feature_ssc_historical(data, threshold=1e-7):
    """Reference only: reproduces the surviving notebook's same-sign slope test."""
    x=_channel_matrix(data);left=x[1:-1]-x[:-2];right=x[2:]-x[1:-1]
    return np.sum((left*right>0)&((np.abs(left)>threshold)|(np.abs(right)>threshold)),axis=0)/x.shape[0]


def feature_mnf(data, sampling_rate=2000):
    """Visible S01 convention: two-sided FFT magnitude weighted mean frequency."""
    x = _channel_matrix(data)
    fs = float(sampling_rate)
    if not np.isfinite(fs) or fs <= 0: raise ValueError("sampling_rate must be positive")
    f = np.fft.fftfreq(len(x), d=1/fs)
    magnitude = np.abs(np.fft.fft(x, axis=0))
    denom = magnitude.sum(axis=0)
    if np.any(denom == 0): raise ValueError("zero spectral magnitude")
    return (f[:, None] * magnitude).sum(axis=0) / denom


def feature_mdf(data, sampling_rate=2000):
    """Corrected power median from a one-sided periodogram, in Hz."""
    x = _channel_matrix(data)
    if not np.isfinite(sampling_rate) or sampling_rate<=0: raise ValueError("sampling_rate must be positive")
    f=np.fft.rfftfreq(len(x),d=1/float(sampling_rate));p=np.abs(np.fft.rfft(x,axis=0))**2
    out=[]
    for j in range(x.shape[1]):
        k=np.searchsorted(np.cumsum(p[:,j]),p[:,j].sum()/2)
        out.append(f[k])
    return np.asarray(out)


def feature_mdf_historical(data,sampling_rate=2000):
    """Reference only: original two-sided FFT magnitude cumulative-bin formula."""
    x=_channel_matrix(data);f=np.fft.fftfreq(len(x),d=1/float(sampling_rate));m=np.abs(np.fft.fft(x,axis=0))
    return np.array([f[np.searchsorted(np.cumsum(m[:,j]),m[:,j].sum()/2)] for j in range(x.shape[1])])


def feature_vcf(data, sampling_rate=2000):
    x = _channel_matrix(data); fs=float(sampling_rate)
    out=[]
    for j in range(x.shape[1]):
        f,p=welch(x[:,j],fs=fs,nperseg=min(256,len(x)))
        if p.sum()==0: raise ValueError("zero Welch power")
        mu=np.sum(f*p)/p.sum();out.append(np.sum((f-mu)**2*p)/p.sum())
    return np.asarray(out)


def feature_fr(data, sampling_rate=2000, low_hz=20, high_hz=450):
    """Exploratory Welch band-power ratio; historical FR definition is unresolved.

    Returns power in [low_hz, high_hz] divided by total one-sided Welch power.
    This is explicitly named as a band fraction and is not claimed to match every
    historical function named featureFR.
    """
    x=_channel_matrix(data); fs=float(sampling_rate)
    if not np.isfinite(fs) or fs<=0 or low_hz<0 or high_hz<=low_hz or high_hz>fs/2:
        raise ValueError("invalid sampling rate or frequency band")
    out=[]
    for j in range(x.shape[1]):
        f,p=welch(x[:,j],fs=fs,nperseg=min(256,len(x)))
        total=p.sum()
        if total<=0: raise ValueError("zero Welch power")
        out.append(p[(f>=low_hz)&(f<=high_hz)].sum()/total)
    return np.asarray(out)


def feature_kurtosis(data):
    x=_channel_matrix(data)
    return kurtosis(x,axis=0,fisher=True,bias=True)


def extract_features(window, sampling_rate=2000):
    """Return 8 author-derived features, one value per channel, in fixed order.

    Order: MAV, normalized WL, ZC rate, conventional SSC rate, two-sided-magnitude
    MNF, one-sided power MDF, Welch PSD VCF, excess kurtosis. FR is omitted because its historical
    definition conflicts; call feature_fr explicitly for the documented variant.
    """
    x=_channel_matrix(window)
    return np.concatenate((feature_mav(x),feature_wl(x),feature_zc(x),feature_ssc(x),
                           feature_mnf(x,sampling_rate),feature_mdf(x,sampling_rate),
                           feature_vcf(x,sampling_rate),feature_kurtosis(x)))


def window_features(signal, window_samples=1000, stride_samples=1000, sampling_rate=2000):
    x=_channel_matrix(signal)
    if window_samples < 3 or stride_samples < 1: raise ValueError("invalid window or stride")
    return np.vstack([extract_features(x[i:i+window_samples],sampling_rate)
                      for i in range(0,len(x)-window_samples+1,stride_samples)])
