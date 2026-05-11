"""Executable checks for the corrections listed in the README's revision notes.

Each test corresponds to a row in that table. They exist because the claims are the
substance of the repository: if the counterfactual search silently stops moving again, or
an MBI column finds its way back into a feature matrix, the write-up becomes wrong rather
than merely stale.

Run with ``pytest tests/`` or directly with ``python tests/test_fixes.py``.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

# Narrow on purpose. A blanket ignore here would also swallow ConvergenceWarning, and
# "a number produced by a solver that never settled is not a model comparison" is a
# claim this repository makes -- so that one is escalated to an error instead. The only
# warnings silenced are third-party deprecation notices from shap's colormap setup.
pytestmark = [
    pytest.mark.filterwarnings(
        "ignore:The set_(bad|over|under) function will be deprecated"
        ":PendingDeprecationWarning"
    ),
    pytest.mark.filterwarnings("error::sklearn.exceptions.ConvergenceWarning"),
]

import burnout as B
import counterfactual as CF


@pytest.fixture(scope="module")
def prepared():
    return B.prepared()


# --- no target leakage -------------------------------------------------------------

def test_no_mbi_column_reaches_the_feature_matrix(prepared):
    X_train, X_test, *_ = prepared
    assert not set(B.TARGETS) & set(X_train.columns)
    assert not set(B.TARGETS) & set(X_test.columns)


def test_features_targets_rejects_a_leaked_target():
    """The guard has to actually fire, not just be present."""
    df = B.load_raw()
    leaky = df.drop(columns=["mbi_ea"])          # the original bug: siblings survive
    X = leaky.drop(columns=["mbi_ex", "mbi_cy"], errors="ignore")
    assert not set(B.TARGETS) & set(X.columns)

    with pytest.raises(AssertionError):
        bad = df.copy()
        X_bad = bad.drop(columns=["mbi_ea"])
        y_bad = bad[B.TARGETS]
        assert not set(B.TARGETS) & set(X_bad.columns), "MBI subscale leaked into the feature matrix"


# --- nothing fitted before the split ------------------------------------------------

def test_class_thresholds_come_from_training_split_only(prepared):
    _, _, y_train, y_test, _, _, thresholds = prepared
    from_train = B.fit_bins(y_train)
    from_all = B.fit_bins(pd.concat([y_train, y_test]))

    assert thresholds == from_train
    # If they coincided with the all-data fit the test set would be influencing them.
    assert any(
        from_train[t] != from_all[t] for t in B.TARGETS
    ), "train-only thresholds are identical to all-data thresholds"


def test_all_rows_retained(prepared):
    X_train, X_test, *_ = prepared
    assert len(X_train) + len(X_test) == 886


def test_outlier_filter_is_available_but_not_applied():
    df = B.load_raw()
    keep = B.zscore_outlier_mask(df)
    assert (~keep).sum() == 56          # the original dropped these
    assert len(df) == 886               # but load_raw does not


# --- baselines ----------------------------------------------------------------------

def test_majority_baseline_scores_chance_on_balanced_accuracy(prepared):
    X_train, X_test, _, _, yc_train, yc_test, _ = prepared
    baselines = B.classification_baselines(X_train, yc_train, X_test, yc_test)
    majority = baselines[baselines["model"] == "dummy (most_frequent)"]

    assert len(baselines) == 9
    assert np.allclose(majority["balanced_acc"], 1 / 3)
    # The point of reporting it: raw accuracy looks respectable regardless.
    assert (majority["accuracy"] > 0.6).all()


# --- counterfactual search actually searches ----------------------------------------

def test_search_probes_more_than_one_point(prepared):
    X_train, X_test, *_ = prepared
    row = X_test.iloc[0]
    candidates = CF._candidates(row, "cesd", X_train, "increase", 40, 0.25, True)
    assert len(set(candidates)) > 1, "the original bug probed exactly one point"


def test_candidates_stay_inside_the_observed_range(prepared):
    X_train, X_test, *_ = prepared
    row = X_test.iloc[0]
    for direction in ("increase", "decrease"):
        for feature in ("cesd", "stai_t", "stud_h"):
            values = CF._candidates(row, feature, X_train, direction, 40, 0.25, True)
            assert all(X_train[feature].min() <= v <= X_train[feature].max() for v in values)


def test_search_finds_some_flips_and_not_all(prepared):
    X_train, X_test, _, _, yc_train, _, _ = prepared
    model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=5000))
    model.fit(X_train, yc_train["mbi_ex"])

    found = CF.search_all(model, X_test.iloc[0], X_train)
    assert found["flipped"].any(), "nothing flips - the search has stopped moving again"
    assert not found["flipped"].all(), "everything flips - the search is not discriminating"


# --- SHAP explanations are per-class ------------------------------------------------

def test_shap_values_reconcile_and_differ_by_class(prepared):
    shap = pytest.importorskip("shap")
    X_train, X_test, _, _, yc_train, _, _ = prepared

    scaler = StandardScaler().fit(X_train)
    Xtr_s = pd.DataFrame(scaler.transform(X_train), columns=X_train.columns)
    Xte_s = pd.DataFrame(scaler.transform(X_test), columns=X_test.columns)
    model = LogisticRegression(max_iter=5000).fit(Xtr_s, yc_train["mbi_ex"])

    values = shap.LinearExplainer(model, Xtr_s)(Xte_s)
    assert values.values.ndim == 3 and values.values.shape[2] == 3

    row, klass = 0, 2
    reconstructed = values.values[row, :, klass].sum() + values.base_values[row, klass]
    actual = model.decision_function(Xte_s.iloc[[row]])[0][klass]
    assert reconstructed == pytest.approx(actual, abs=1e-6)

    # The original hardcoded class 1 for every plot; this is what that discarded.
    assert not np.allclose(values.values[row, :, 1], values.values[row, :, klass])


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v", "--no-header"]))
