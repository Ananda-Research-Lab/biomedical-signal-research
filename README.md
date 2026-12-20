# Parkinsonian EMG paper code

This repository contains one [step-by-step EMG feature extraction and ANN notebook](notebooks/paper_workflow_reconstruction.ipynb) based on the work of S. R. Ananda Krishnan and coauthors. It loads work or rest EMG recordings, standardizes each recording, divides it into windows, extracts features, trains a dense neural network and evaluates held-out groups. Set `CONDITION` to `"work"` or `"rest"`; both use the same ANN architecture.

## ANN described in the paper

The paper specifies an input layer followed by **99 → 64 × 4 → 32 × 4** hidden neurons, ReLU for every hidden layer and a sigmoid output. It says “ten” hidden layers, although the listed widths total **nine**. The notebook follows the explicit widths. The paper does not describe a separate rest architecture or give an exact input width. The notebook's input width comes from its documented feature subset.

The paper states that 80% of data was used for training and the remainder for testing and validation. It does not give their separate fractions or a split algorithm. The notebook uses a later, documented group-level 80/10/10 split to keep related windows together. The paper does not specify epochs, batch size or early stopping; the notebook uses settings found in `ann_18-12.ipynb` and marks them as such.

## Setup and run

Use Python 3.13. From the repository root:

```powershell
python -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
.venv\Scripts\python.exe -m pip install jupyterlab
.venv\Scripts\python.exe -m jupyter lab
```

Open `notebooks/paper_workflow_reconstruction.ipynb` and run its cells in order. Its default `USE_SYNTHETIC = True` generates noise recordings solely to check that the code runs. Its metrics are **not research or clinical performance**.

For authorized nonclinical recordings, set `USE_SYNTHETIC = False` and put a private `inputs/recordings.csv` manifest beside the notebook's expected repository-root `inputs/` directory. The manifest needs `recording_id, group_id, condition, Target, csv_path, sample_column`. Each referenced CSV contains one numeric EMG channel. `Target` is 0 for healthy and 1 for simulated Parkinsonian. `group_id` identifies an independent source; use the same ID for all related recordings. The data and manifest are not distributed.

## Provenance and limits

This is a **paper-guided reconstruction**, not the exact final training code. The feature functions draw from surviving `ANN model.ipynb` and `ann_20-12.ipynb` cells. The complete ANN layer sequence comes from the paper because it was not found verbatim in a surviving notebook. The original `feature_utils.py` is missing and may have changed historical feature values. SSC was corrected to count slope reversals. The paper's RMS baseline operation, frequency ratio and total-power band could not be established responsibly, so they are absent. Six work features and seven rest features form a documented subset of the paper's features. The original training data and notebook state are unavailable; the publication results have not been reproduced.

The study used healthy NinaPro EMG and simulated Parkinsonian data. The repository does not support claims of clinical diagnostic performance. No dataset, patient record, trained weight or publisher figure is included. No license has been assigned; dataset and publisher rights are separate.

Krishnan, S. R. Ananda, Rina Maiti, Sourav Chandra, and Abhijit Biswas. “Feature Extraction to Classify Parkinsonian Tremor in EMG Signals.” *Responsible and Resilient Design for Society*, vol. 11, pp. 257–267, Springer, 2025. [DOI 10.1007/978-981-96-6414-6_22](https://doi.org/10.1007/978-981-96-6414-6_22).
