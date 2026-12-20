# EMG feature extraction and ANN classification

Ananda Krishnan S. R. developed the original electromyography (EMG) features and dense neural network during research on tremor classification. The original-style ANN notebook now follows the strongest surviving ten-feature source from signal table through training and evaluation. A separate notebook reconstructs the paper-described workflow, and another preserves a distinct rest ANN variant. The separate Python workflow contains later corrections and independent numerical checks. No research data or trained weights are included.

## ANN layer comparison

| Source in this repository | Hidden Dense layers | Relationship to the paper |
| --- | --- | --- |
| Paper description | 99, 64 × 4, 32 × 4 | One architecture is described for the analysis; no separate rest architecture is specified. These widths total nine hidden layers although the text says ten. The input width is not specified there. |
| [Paper-guided reconstruction](notebooks/paper_workflow_reconstruction.ipynb) | 99, 64 × 4, 32 × 4 | Matches the paper's **listed widths**, not a recovered final model. Its six work or seven rest features are a documented subset, and its group split is a later choice. |
| [Original deep ANN path](notebooks/ANN_model_original_style.ipynb) and [later Python workflow](src/emg_foundation/ann_workflow.py) | 135, 126 × 2, 117, 108, 99, 81, 72, 64, 32, 16 | Eleven hidden layers copied or adapted from the surviving `ANN model.ipynb`; they do **not** match the paper's architecture description. The saved Figure 5(c) matrix appears in that source, but its generating run is unresolved. |
| [Alternate ann-rest_20-12](notebooks/ann_rest_20_12_original_style.ipynb) | 99, 64, 32, with L2 and dropout | Three hidden Dense layers. This is a separate surviving experiment, **not** a rest-specific model specified by the paper. |

Different feature sets were evaluated for work, rest, and rest with 0–45 Hz MDF. The paper does not state that different hidden-layer designs were used for those three cases. It does not resolve whether the same trained weights were reused.

## Original feature-to-ANN notebook

Start with [ANN model — surviving feature-to-ANN path](notebooks/ANN_model_original_style.ipynb). It follows the ten-feature `ANN model.ipynb` variant with active 0–45 Hz MDF, then drops MNF to train the visible nine-input deep ANN. The source contains the saved Figure 5(c) matrix `[[7, 1], [0, 11]]`. Its missing `feature_utils.py`, out-of-order state and inconsistent saved training/validation counts prevent attributing that matrix to an unchanged run. The public notebook uses inline functions as an explicitly labelled substitution, clears saved outputs and reports a held-out test split separately. Supply an authorized nonclinical four-column normalized CSV under `inputs/`; it is not included.

## Paper-guided reconstruction

The separate reconstruction starts with [EMG paper workflow reconstruction](notebooks/paper_workflow_reconstruction.ipynb). Its cells load recordings, apply per-recording z-score, take 6,000-sample nonoverlapping windows at 2,000 Hz, calculate a documented subset of features, split independent groups, define the ANN directly with `Sequential()` and `model.add(...)`, train it and evaluate held-out rows. Run the notebook once with `CONDITION = "rest"` and again with `CONDITION = "work"`. The built-in synthetic recordings make the full sequence runnable without research data. Their metrics are software checks.

For authorized recordings, set `USE_SYNTHETIC = False` and provide `inputs/recordings.csv`. Its columns are `recording_id, group_id, condition, Target, csv_path, sample_column`. Each referenced CSV supplies one EMG channel in the named sample column. `Target` is 0 for healthy and 1 for simulated Parkinsonian. Assign the same group ID to every recording from one independent source. The available historical four-condition CSV has no surviving group identifiers, so it cannot support this split as written.

The paper states z-score preprocessing and 6,000-sample windows. The recovered `ann_20-12.ipynb` includes a 6,000-sample outer segmentation and inline feature calls but then uses 2,000-sample inner windows. The reconstructed notebook uses the paper's single 6,000-sample window. Its MAV, WL, ZC, VCF and kurtosis are adapted from the ten-feature `ANN model.ipynb` cell 7. SSC was corrected to count slope reversals. Rest MDF (0–45 Hz) is active in the ten-feature `ANN model.ipynb` source; the effect of the later missing helper import remains unknown. The paper's RMS baseline correction, frequency ratio and total-power frequency band remain unresolved, so those are absent from the runnable feature vector.

The paper specifies one 99-neuron layer, four 64-neuron layers and four 32-neuron layers, while also calling that ten hidden layers. The listed widths make nine hidden layers. No surviving notebook contains that complete sequence. The reconstruction uses the listed widths and the 99 → 64 → 32 order visible in `ann_18-12.ipynb`. Its 100-epoch limit, batch size 50 and early stopping settings also come from that notebook. The synthetic example uses two epochs for speed. The paper gives an 80% training and 20% testing/validation description without a precise partition procedure. The notebook's group-based train/validation/test split is a later evaluation choice. This code does not claim to reproduce the paper's figures or results.

## Original-style ANN notebooks

- [ANN model](notebooks/ANN_model_original_style.ipynb) follows the ten-feature extraction and deep nine-input network in `ANN model.ipynb`. Its selected inputs are MAV, WL, ZC, SSC, MDF, FR, TP, VCF and kurtosis. The exact historical input snapshot and behavior of the missing `feature_utils.py` remain unknown.
- [ann-rest_20-12](notebooks/ann_rest_20_12_original_style.ipynb) is an alternate three-layer ANN with L2 and dropout from `ann-rest_20-12.ipynb`; it is not the rest architecture stated by the paper. Its CSV is omitted. Provide an authorized copy with feature columns and the 0/1 label in the last column.

Both notebooks keep data loading, feature preparation, splitting, model definition, training and evaluation in separate cells. They contain no saved output or private file path. The model settings come from the recovered notebooks. The S01 notebook replaces removed `predict_classes`, retains validation evaluation and adds a clearly labelled held-out test calculation. Its historical FR equals normalized WL, SSC counts same-sign slopes, and TP omits the 2,000 Hz sampling rate; those formulas are preserved as historical code, not endorsed as corrected features. The separate rest notebook fits MinMaxScaler after setting aside test and validation rows. Neither notebook can establish historical data lineage or prevent related windows crossing row splits.

The [Python ANN workflow](src/emg_foundation/ann_workflow.py) is a **later, improved version**. It validates labels and can hold out groups for evaluation. The [feature module](src/emg_foundation/historical_features.py) separates visible historical formulas from corrected feature calculations. These Python files are adaptations and additions, and they are not the original notebook models.

## Run a synthetic example

Use Python 3.13 from the repository root. The five direct dependencies are pinned in [requirements.txt](requirements.txt). On Windows PowerShell run

```powershell
python -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
.venv\Scripts\python.exe -m pip check
.venv\Scripts\python.exe -m unittest discover -s tests -v
.venv\Scripts\python.exe examples/synthetic_ann.py
```

To run a notebook, start Jupyter from this repository root after installing a notebook interface in the same environment. The data-loading cell states which authorized CSV is required.

    .venv\Scripts\python.exe -m pip install jupyterlab
    .venv\Scripts\python.exe -m jupyter lab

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
