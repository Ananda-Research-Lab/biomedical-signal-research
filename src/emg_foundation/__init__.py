"""Independent numerical helpers. Notebook adaptations live in separate modules."""
from .core import (
    validate_signal, validate_fs, validate_window, segment, rms, zscore,
    subtract_reference_mean, fft_spectrum, welch_psd, select_band,
    spectral_power, mav, waveform_length, zero_crossings, slope_sign_changes,
    mean_frequency, median_frequency, band_median_frequency, total_power,
    kurtosis, variance_central_frequency, frequency_ratio, spectral_features,
    synthetic_signal, confusion_metrics,
)
from .time_frequency import stft, spectrogram_magnitude, spectrogram_power
