"""Small synthetic software demo; not clinical or research evidence."""
import numpy as np
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from emg_foundation.ann_workflow import train_ann
from emg_foundation.historical_features import window_features


if __name__ == "__main__":
    rng = np.random.default_rng(12)
    # Two windows from each synthetic recording stay together.
    groups = np.repeat(np.arange(40), 2)
    y = groups % 2
    x = np.vstack([window_features(rng.normal(size=1000) * (1 + label), 500, 500)
                   for label in y[::2]])
    result = train_ann(x, y, groups=groups, seed=42, epochs=2, batch_size=16)
    print("Synthetic software check", result["split_sizes"])
    print("Synthetic confusion matrix", result["confusion_matrix"].tolist())
