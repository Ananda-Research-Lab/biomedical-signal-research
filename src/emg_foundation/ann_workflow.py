"""ANN workflow adapted from S01; partitioning and scaling added later."""
import numpy as np
from sklearn.model_selection import GroupShuffleSplit, train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import classification_report, confusion_matrix
from tensorflow import keras


WIDTHS = (135, 126, 126, 117, 108, 99, 81, 72, 64, 32, 16)


def build_ann(input_features, seed=42):
    keras.utils.set_random_seed(seed)
    model=keras.Sequential()
    model.add(keras.Input(shape=(input_features,)))
    for width in WIDTHS:
        model.add(keras.layers.Dense(width,activation="relu"))
    model.add(keras.layers.Dense(1,activation="sigmoid"))
    model.compile(optimizer="adam",loss="binary_crossentropy",metrics=["accuracy"])
    return model


def _partitions(y, groups, seed):
    rows = np.arange(len(y))
    if groups is None:
        def split(ids):
            return train_test_split(ids, test_size=.2, random_state=seed, stratify=y[ids])
    else:
        g = np.asarray(groups)
        if g.shape != y.shape or g.dtype.kind not in "iufU":
            raise ValueError("provide one numeric or string group ID per row")
        if g.dtype.kind == "U":
            if any(not v.strip() for v in g):
                raise ValueError("blank group ID")
        elif not np.isfinite(g).all():
            raise ValueError("missing group ID")

        def split(ids):
            splitter = GroupShuffleSplit(n_splits=1, test_size=.2, random_state=seed)
            a, b = next(splitter.split(ids, groups=g[ids]))
            return ids[a], ids[b]

    development, test = split(rows)
    train, validation = split(development)
    parts = dict(train=train, validation=validation, test=test)
    if any(len(np.unique(y[idx])) != 2 for idx in parts.values()):
        raise ValueError("both labels must occur in each partition; check study design")
    return parts


def train_ann(features, labels, seed=42, epochs=200, batch_size=50, patience=10,
              verbose=0, *, groups=None):
    """Supply groups for related rows. Without groups each row must be independent."""
    x, y = np.asarray(features), np.asarray(labels)
    if (x.ndim != 2 or not x.shape[1] or x.dtype.kind not in "iuf"
            or not np.isfinite(x).all()):
        raise ValueError("expected finite real feature matrix")
    if y.shape == (len(x), 1):
        y = y[:, 0]
    if (y.shape != (len(x),) or y.dtype.kind not in "biuf"
            or not np.isin(y, [0, 1]).all()):
        raise ValueError("expected one binary 0/1 label per row")
    y = y.astype(int)
    if min(np.bincount(y, minlength=2)) < 5:
        raise ValueError("need at least five rows per class")
    for value, minimum in ((epochs, 1), (batch_size, 1), (patience, 0)):
        if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
            raise ValueError("invalid epoch, batch size or patience setting")

    parts = _partitions(y, groups, seed)
    train, val, test = parts["train"], parts["validation"], parts["test"]
    scaler = StandardScaler().fit(x[train])
    model = build_ann(x.shape[1], seed)
    stop = keras.callbacks.EarlyStopping(
        monitor="val_loss", patience=patience, restore_best_weights=True)
    history = model.fit(
        scaler.transform(x[train]), y[train], batch_size=batch_size, epochs=epochs,
        validation_data=(scaler.transform(x[val]), y[val]), callbacks=[stop], verbose=verbose)
    scores = model.predict(scaler.transform(x[test]), verbose=0).reshape(-1)
    if not np.isfinite(scores).all():
        raise ValueError("non-finite model predictions")
    pred = (scores >= .5).astype(int)
    return {
        "model": model, "scaler": scaler, "history": history.history,
        "y_test": y[test], "y_pred": pred,
        "confusion_matrix": confusion_matrix(y[test], pred, labels=[0, 1]),
        "classification_report": classification_report(
            y[test], pred, labels=[0, 1], output_dict=True, zero_division=0),
        "split_indices": parts,
        "split_sizes": {key: len(idx) for key, idx in parts.items()},
        "parameters": dict(seed=seed, epochs=epochs, batch_size=batch_size,
                           patience=patience, grouped=groups is not None,
                           hidden_units=list(WIDTHS)),
    }
