"""Single-feature counterfactual search.

The original implementation never moved. It computed ``change_rate`` once and then, on
every one of its 100 iterations, re-assigned ``original_value + change_rate`` -- the same
point each time. So it probed exactly one candidate and reported "did not change after
1000%" for every feature of every model. All of those null results were an artefact.

Three further problems are fixed here:

* Step size was a fraction of the instance's own value, evaluated on *standardised* data
  where that value is frequently near zero or negative. Steps are now measured in units
  of the feature's training-set standard deviation.
* The search ran on standardised (and in one notebook, PCA-projected) inputs, so a result
  could not be read back into anything meaningful. Models here are pipelines that own
  their scaler, so the search runs in native units -- "study 12 more hours a week".
* Only row 0 was ever examined. The search now runs over any instance you hand it.
"""

import numpy as np
import pandas as pd

#: Features that are binary or small-cardinality codes; walking them continuously would
#: produce inputs that cannot exist, so they are enumerated instead.
CATEGORICAL = {"sex", "glang", "part", "job", "psyt", "year", "health"}


def _predict_one(model, row):
    return model.predict(row.to_frame().T)[0]


def _candidates(row, feature, X_train, direction, max_steps, step_sd, clip_to_observed):
    """Ordered candidate values for one feature, nearest change first."""
    if feature in CATEGORICAL:
        return sorted(v for v in X_train[feature].unique() if v != row[feature])

    sign = 1 if direction == "increase" else -1
    step = step_sd * X_train[feature].std()
    values = [row[feature] + sign * k * step for k in range(1, max_steps + 1)]
    if clip_to_observed:
        lo, hi = X_train[feature].min(), X_train[feature].max()
        values = [v for v in values if lo <= v <= hi]
    return values


def search_feature(model, row, feature, X_train, direction="increase",
                   max_steps=40, step_sd=0.25, clip_to_observed=True):
    """Walk ``feature`` in one direction until the prediction changes.

    All candidate points are scored in a single batched ``predict`` call, so cost is one
    model call per feature/direction rather than one per step.

    Returns a dict describing the smallest change that flipped the prediction, or a
    record with ``flipped=False`` if none did.
    """
    original = _predict_one(model, row)
    miss = {
        "feature": feature, "direction": direction, "flipped": False,
        "from_class": int(original), "to_class": None,
        "original_value": row[feature], "new_value": None, "delta": None,
    }

    values = _candidates(row, feature, X_train, direction, max_steps, step_sd, clip_to_observed)
    if not values:
        return miss

    probes = pd.DataFrame([row] * len(values), columns=X_train.columns).reset_index(drop=True)
    probes[feature] = values
    preds = model.predict(probes)

    changed = np.flatnonzero(preds != original)
    if changed.size == 0:
        return miss

    first = int(changed[0])
    return {
        "feature": feature,
        "direction": direction,
        "flipped": True,
        "from_class": int(original),
        "to_class": int(preds[first]),
        "original_value": row[feature],
        "new_value": values[first],
        "delta": values[first] - row[feature],
    }


def search_all(model, row, X_train, **kwargs):
    """Search every feature in both directions; return a tidy frame of what flipped."""
    records = []
    for feature in X_train.columns:
        for direction in ("increase", "decrease"):
            records.append(search_feature(model, row, feature, X_train, direction, **kwargs))
            if feature in CATEGORICAL:
                break  # enumeration is direction-independent
    return pd.DataFrame(records)


def nearest(model, row, X_train, **kwargs):
    """The single smallest intervention (in training SDs) that changes the prediction."""
    found = search_all(model, row, X_train, **kwargs)
    found = found[found["flipped"]].copy()
    if found.empty:
        return None
    sd = X_train.std()
    found["abs_sd"] = found.apply(lambda r: abs(r["delta"]) / sd[r["feature"]], axis=1)
    return found.sort_values("abs_sd").reset_index(drop=True)
