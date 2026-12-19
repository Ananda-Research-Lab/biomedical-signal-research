# EMG feature extraction and ANN research code

Prepared from EMG code authored by Ananda Krishnan S. R. during research. This local release candidate presents readable feature and ANN code derived from surviving notebook cells; it does not claim these files generated the paper's results.

## Source and contribution

Feature functions come from S01 (ANN model notebook), cells 8–10; overlapping definitions were cross-checked against S02 cells 7–9. ANN architecture/training comes from S01 cells 55–57. Its dense widths are 135,126,126,117,108,99,81,72,64,32,16, ReLU hidden activations, sigmoid output, Adam, binary cross-entropy, batch 50, up to 200 epochs, validation-loss patience 10.

The original feature_utils.py is unavailable and might have overwritten inline functions. Prepared code uses visible definitions and labels assumptions. The ANN workflow fits its scaler on the training partition only and uses a stratified held-out test set. This is a documented workflow improvement, not the original notebook's exact split/state.

## Features

Input is finite numeric data shaped (samples, channels); sampling frequency is in Hz and defaults to 2,000. extract_features returns per channel, ordered MAV, normalized WL, ZC rate, conventional SSC rate, visible-convention MNF, corrected one-sided power MDF, Welch VCF, excess kurtosis. FR is separate because historical definitions conflict. feature_mdf_historical and feature_ssc_historical retain the surviving formulas for comparison. The historical MDF uses cumulative magnitude in unsorted two-sided FFT order; at 64 Hz sampled at 1,024 Hz it returns 504 Hz. The historical SSC same-sign slope condition misses extrema. Runnable functions correct these definitions.

## Setup and run

Use Python 3.13 in an isolated environment:

    python -m venv .venv
    .venv\Scripts\python.exe -m pip install -r requirements.txt
    .venv\Scripts\python.exe -m unittest discover -s tests -v
    .venv\Scripts\python.exe examples/synthetic_ann.py

Raw feature functions accept samples-by-channels arrays. ANN training accepts one numeric feature row per labelled example and binary labels. No research dataset is included. Confirm units, channels, label provenance, and grouping before research analysis. Related windows or recordings must not cross partitions; this convenience workflow does not perform subject/recording grouping.

## Example

The synthetic ANN example is only a software smoke test. Its metrics are not research or clinical performance. The dataset should be replaced only with authorized, documented research inputs.

## Limitations and citation

The paper compares healthy NinaPro with simulated Parkinsonian EMG and does not establish clinical diagnostic performance. Historical data lineage, feature_utils.py behavior, frequency-ratio definition, and the exact saved figure-generating notebook state remain unresolved. No prepared result is claimed to reproduce the publication.

Krishnan, S. R. Ananda, Rina Maiti, Sourav Chandra, and Abhijit Biswas. “Feature Extraction to Classify Parkinsonian Tremor in EMG Signals.” Responsible and Resilient Design for Society, Volume 11, pp. 257–267. Springer, 2025. DOI 10.1007/978-981-96-6414-6_22.

The author confirmed authorship of original notebooks. Before public release, review institutional/collaborator rights, possible adapted third-party code, dataset terms, and publisher restrictions. No license is assigned.
