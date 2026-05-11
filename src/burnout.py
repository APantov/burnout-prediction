"""Shared data preparation, target binning and baselines for the burnout project.

Everything the notebooks need to agree on lives here, for one reason: the original
coursework copy-pasted its cleaning and binning into four separate notebooks, and that
duplication is exactly where the data leakage lived. There is now one code path.

Two rules this module enforces:

1. The train/test split happens before anything is *fitted*. Scalers, class thresholds
   and resamplers all derive from the training split only.
2. No Maslach Burnout Inventory column ever appears in a feature matrix. The three MBI
   subscales are correlated with each other (-0.46 to -0.54), so leaving one in while
   predicting another leaks the target.
"""

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier, DummyRegressor
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    f1_score,
    mean_absolute_error,
    r2_score,
)
from sklearn.model_selection import train_test_split

DATA_PATH = Path(__file__).resolve().parents[1] / "data" / "medical_data.csv"

RANDOM_STATE = 42
TEST_SIZE = 0.2

TARGETS = ["mbi_ex", "mbi_cy", "mbi_ea"]

TARGET_LABELS = {
    "mbi_ex": "Emotional Exhaustion",
    "mbi_cy": "Cynicism",
    "mbi_ea": "Academic Efficacy",
}

CLASS_NAMES = ["low", "medium", "high"]

PSYCHOMETRIC = ["jspe", "qcae_cog", "qcae_aff", "amsp", "erec_mean", "cesd", "stai_t"]
DEMOGRAPHIC = ["age", "year", "sex", "glang", "part", "job", "stud_h", "health", "psyt"]


def load_raw():
    """Return all 886 responses, with the participant id dropped.

    No row filtering happens here -- see zscore_outlier_mask for why the original
    coursework outlier filter is no longer applied by default.
    """
    df = pd.read_csv(DATA_PATH)
    return df.drop(columns=["id"])


def features_targets(df):
    """Split a frame into (X, y), guaranteeing no MBI column survives into X."""
    X = df.drop(columns=TARGETS)
    y = df[TARGETS].copy()
    assert not set(TARGETS) & set(X.columns), "MBI subscale leaked into the feature matrix"
    return X, y


def zscore_outlier_mask(df, threshold=3.0):
    """The original filter: drop any row with |z| > threshold in *any* column.

    Retained for the sensitivity check in notebook 01, but no longer the default. It
    removed 56 of 886 rows (6.3%), and it did so non-randomly: the dropped rows average
    CES-D 23.8 vs 17.7 and STAI 46.4 vs 42.7. In other words it deleted the most
    depressed and most anxious students -- precisely the population the project is about.
    A CES-D of 51 is a valid, clinically meaningful score, not a recording error.

    Returns a boolean mask of rows to keep.
    """
    numeric = df.select_dtypes(include=[np.number])
    z = np.abs((numeric - numeric.mean()) / numeric.std())
    return (z < threshold).all(axis=1)


def _cut(col, low, high):
    """Map a continuous score onto 0=low, 1=medium, 2=high given two thresholds."""
    return np.where(col < low, 0, np.where(col <= high, 1, 2))


def _stratify_key(y):
    """Coarse bins of emotional exhaustion, used only to balance the split.

    This bins on the full dataset, which is deliberate and is *not* the leak the module
    guards against: deciding which rows land in which split is not the same as fitting a
    transformation on test data. The thresholds that become model targets are refitted on
    the training split alone -- see fit_bins.
    """
    col = y["mbi_ex"]
    return _cut(col, col.mean() - col.std(), col.mean() + col.std())


def split(X, y):
    """Stratified train/test split. Call this before fitting anything at all."""
    return train_test_split(
        X,
        y,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=_stratify_key(y),
    )


def fit_bins(y_train):
    """Derive mean +/- 1 SD class thresholds from the *training* split only.

    The original code computed these over all rows and then split, which let the test
    set influence where the class boundaries fell.

    This binning is a modelling convenience, not a clinical definition; the MBI-SS has
    published cut-offs that would be a more defensible target. See the README.
    """
    return {
        t: (y_train[t].mean() - y_train[t].std(), y_train[t].mean() + y_train[t].std())
        for t in TARGETS
    }


def apply_bins(y, thresholds):
    """Apply thresholds fitted by fit_bins to any split."""
    return pd.DataFrame({t: _cut(y[t], *thresholds[t]) for t in TARGETS}, index=y.index)


def bin_targets(y_train, y_test):
    """Convenience wrapper: fit bins on train, apply to both splits."""
    thresholds = fit_bins(y_train)
    return apply_bins(y_train, thresholds), apply_bins(y_test, thresholds), thresholds


def score_classification(y_true, y_pred):
    """Metrics ordered so the informative ones come first.

    Raw accuracy is listed last on purpose: the medium class holds ~60% of rows, so
    accuracy flatters any model that simply predicts it.
    """
    return {
        "balanced_acc": balanced_accuracy_score(y_true, y_pred),
        "macro_f1": f1_score(y_true, y_pred, average="macro", zero_division=0),
        "accuracy": accuracy_score(y_true, y_pred),
    }


def classification_baselines(X_train, y_train, X_test, y_test):
    """Dummy-classifier reference points for every target.

    Without these the reported accuracies are uninterpretable, which was the single
    largest gap in the original write-up.
    """
    rows = []
    for target in TARGETS:
        for strategy in ("most_frequent", "stratified", "uniform"):
            dummy = DummyClassifier(strategy=strategy, random_state=RANDOM_STATE)
            dummy.fit(X_train, y_train[target])
            scores = score_classification(y_test[target], dummy.predict(X_test))
            rows.append(
                {"target": TARGET_LABELS[target], "model": f"dummy ({strategy})", **scores}
            )
    return pd.DataFrame(rows)


def regression_baselines(X_train, y_train, X_test, y_test):
    """Mean-prediction reference. R^2 is 0 by construction; MAE is the useful column."""
    rows = []
    for target in TARGETS:
        dummy = DummyRegressor(strategy="mean")
        dummy.fit(X_train, y_train[target])
        pred = dummy.predict(X_test)
        rows.append(
            {
                "target": TARGET_LABELS[target],
                "model": "dummy (mean)",
                "r2": r2_score(y_test[target], pred),
                "mae": mean_absolute_error(y_test[target], pred),
            }
        )
    return pd.DataFrame(rows)


def prepared():
    """The standard pipeline every notebook starts from.

    Returns (X_train, X_test, y_train, y_test, yc_train, yc_test, thresholds) where the
    yc_* frames hold the 3-class labels.
    """
    X, y = features_targets(load_raw())
    X_train, X_test, y_train, y_test = split(X, y)
    yc_train, yc_test, thresholds = bin_targets(y_train, y_test)
    return X_train, X_test, y_train, y_test, yc_train, yc_test, thresholds
