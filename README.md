# EMG feature extraction and ANN classification

Ananda Krishnan S. R. developed the original electromyography (EMG) features and dense neural network during research on tremor classification. This repository adapts surviving notebook cells for Python and includes independent numerical checks. No research data or trained weights are included.

## Run a synthetic example

Use Python 3.13 from the repository root. The four direct dependencies are pinned in [requirements.txt](requirements.txt). On Windows PowerShell run

```powershell
python -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
.venv\Scripts\python.exe -m pip check
.venv\Scripts\python.exe -m unittest discover -s tests -v
.venv\Scripts\python.exe examples/synthetic_ann.py
```

On Linux or macOS substitute `.venv/bin/python` for the Windows interpreter path where compatible wheels are available.

The [example](examples/synthetic_ann.py) generates 40 independent noise recordings with two amplitude levels, extracts two windows per recording and trains for two epochs. Its split counts and confusion matrix check software behavior only.

## From samples to features

With `src` on the Python import path, use [historical_features.py](src/emg_foundation/historical_features.py). Supply finite real samples in consistent amplitude units as a vector or a matrix of shape (samples, channels). Set the actual sampling rate in Hz. The default is 2,000 Hz. No filtering or baseline correction is implicit.

```python
from emg_foundation.historical_features import window_features

# Process each recording separately. Keep its group ID with every output row.
rows = window_features(recording, window_samples=1000, stride_samples=1000,
                       sampling_rate=2000)
```

Only complete windows are used. Each row contains eight blocks of C values for C channels, in input channel order. For example, both MAV values precede both WL values for two channels.

| Block | Definition for N samples | Units |
| --- | --- | --- |
| MAV | Mean absolute amplitude | input |
| WL | Sum of absolute successive differences divided by N | input |
| ZC | Strict sign reversals divided by N, ignoring zero contacts | dimensionless |
| SSC | Strict peaks and troughs divided by N | dimensionless |
| MNF | Power-weighted mean frequency | Hz |
| MDF | First frequency reaching half the total power | Hz |
| VCF | Power-weighted variance about the Welch spectral mean | Hz squared |
| Kurtosis | Population fourth standardized moment minus three | dimensionless |

ZC requires a step greater than 1e-7 input units. SSC requires both adjacent steps to exceed that magnitude. MNF and MDF use an undetrended one-sided periodogram including DC, with paired frequencies combined and DC and Nyquist counted once. VCF uses mean-detrended Hann segments of up to 256 samples with half overlap rounded down. Constant channels have undefined kurtosis and must be investigated before extraction.

## Training and evaluation

Call `train_ann(X, y, groups=ids)` from [ann_workflow.py](src/emg_foundation/ann_workflow.py) with one finite feature row per example and numeric labels 0 and 1 (at least five rows each). Supply a consistent numeric or string ID for each row. Use participant IDs for participant-level holdout. Keep all related windows, repetitions and derived variants in the same group. If the required identifiers are unavailable, independent evaluation of related windows cannot be established.

The grouped split reserves 20% of groups for testing and 20% of the remaining groups for validation, rounding up. It is randomized without stratification. Row counts can vary. Omit groups only for independent examples, which use stratified row splits. Both labels must occur in every partition. Inspect the returned `split_indices` and class balance before interpreting results.

Only training rows fit the standard scaler. Validation loss selects the best weights. Test predictions use a 0.5 threshold, with ties assigned to 1. Confusion matrix rows are true labels and columns are predictions, both ordered [0, 1]. Undefined classification report ratios are set to zero. The default seed is 42. Hardware and numerical libraries can affect training.

## Historical methods and corrections

- S01 cells 8-10 and S02 cells 7-9 contain the inline features. The missing `feature_utils.py` may have overridden them. The three `*_historical` functions retain the visible SSC, MNF and MDF conventions for reference. Same-sign slopes miss extrema, signed frequencies cancel in MNF, and cumulative magnitude in FFT storage order can put MDF far from the signal frequency. The previous repository version also underweighted paired bins in MDF. Recompute features and retrain before using the corrected workflow.
- S01 cells 55-57 supplied the ANN settings. Hidden ReLU widths are 135, 126, 126, 117, 108, 99, 81, 72, 64, 32 and 16. The output is sigmoid with binary cross-entropy and Adam. Defaults are batch size 50, up to 200 epochs and patience 10. Partitioning, training-only scaling, validation checks and the synthetic example are later changes.
- [core.py](src/emg_foundation/core.py) and [time_frequency.py](src/emg_foundation/time_frequency.py) are independent numerical helpers. Core uses N-1 for normalized WL and a slope-difference threshold for SSC counts. Its low/high band ratio differs from the exploratory Welch band/total fraction in `feature_fr`. Neither is included in the feature vector because the historical frequency ratio is unresolved.

## Scope and citation

The study compared healthy NinaPro recordings with simulated Parkinsonian EMG. Clinical diagnostic performance cannot be inferred. The historical input snapshot and notebook state remain uncertain. This repository makes no claim of reproducing the published results.

Krishnan, S. R. Ananda, Rina Maiti, Sourav Chandra, and Abhijit Biswas. “Feature Extraction to Classify Parkinsonian Tremor in EMG Signals.” Responsible and Resilient Design for Society, Volume 11, pp. 257–267. Springer, 2025. [DOI 10.1007/978-981-96-6414-6_22](https://doi.org/10.1007/978-981-96-6414-6_22).

No license has been assigned. Dataset and publisher rights are separate. Keep private recordings, identifiers and derived tables outside this checkout.
