"""Select a prepared resolution by its performance on a tuning set."""
from collections.abc import Mapping

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression


def _numeric_vector(values, label):
    values = np.asarray(values)
    if values.ndim != 1 or not values.size or values.dtype.kind not in "iuf":
        raise ValueError(f"{label} must be a nonempty numeric vector")
    values = values.astype(float)
    if not np.isfinite(values).all():
        raise ValueError(f"{label} must contain only finite values")
    return values


def _data(data, response, features=None):
    if not isinstance(data, pd.DataFrame) or data.empty or data.shape[1] < 2:
        raise ValueError("each dataset must be a nonempty DataFrame with a response and features")
    if not data.columns.is_unique or any(not isinstance(c, str) or not c.strip() for c in data.columns):
        raise ValueError("column names must be unique nonempty strings")
    if response not in data:
        raise ValueError(f"missing response column: {response}")
    x = data.drop(columns=response)
    if features is not None:
        if set(x.columns) != set(features):
            raise ValueError("all datasets must have the same feature names")
        x = x.loc[:, list(features)]
    for column in x:
        _numeric_vector(x[column], column)
    return x.copy(), _numeric_vector(data[response], response)


def _score(truth, prediction, metric):
    prediction = _numeric_vector(prediction, "predictions")
    if len(prediction) != len(truth):
        raise ValueError("the model must return one prediction per tuning observation")
    if callable(metric):
        value = metric(truth.copy(), prediction.copy())
    elif metric == "MSE":
        value = np.mean((truth - prediction) ** 2)
    else:
        if len(truth) < 2 or np.ptp(truth) == 0 or np.ptp(prediction) == 0:
            raise ValueError("correlation is undefined for constant vectors or fewer than two observations")
        if metric == "SCC":
            truth = pd.Series(truth).rank(method="average").to_numpy()
            prediction = pd.Series(prediction).rank(method="average").to_numpy()
        value = np.corrcoef(truth, prediction)[0, 1]
    if (np.ndim(value) != 0 or not isinstance(value, (int, float, np.number))
            or isinstance(value, (bool, np.bool_)) or np.iscomplexobj(value) or not np.isfinite(value)):
        raise ValueError("the metric must return one finite numeric score")
    return float(value)


def ASP(training_data, tuning_data, response="y", metric="PCC", *,
        fit_func=None, predict_func=None, greater_is_better=None):
    """Fit one model per resolution and select by tuning-set performance.

    Parameters
    ----------
    training_data : dict of pandas.DataFrame
        Prepared training datasets keyed by resolution name. Row counts may
        differ; all datasets must share finite numeric features and response.
    tuning_data : pandas.DataFrame
        A separate validation (tuning) set used to score every fitted model.
        It is never used for fitting. The response column is selected by name.
    response : str, default "y"
        Outcome column in every dataset.
    metric : str or callable, default "PCC"
        PCC (Pearson), SCC (Spearman), MSE, or function(truth, prediction).
    fit_func : callable, optional
        function(X, y) returning a fresh fitted model. Default: LinearRegression.
    predict_func : callable, optional
        function(model, X) returning a numeric vector. Default: model.predict(X).
    greater_is_better : bool, optional
        Required for custom metrics. Built-in metric directions are fixed.

    Returns
    -------
    dict
        selected_resolution, score (on the tuning set), model, and scores
        (a DataFrame with resolution and score columns, best first).

    Notes
    -----
    Exact ties select the first input resolution. Failed fits, invalid inputs,
    and undefined scores raise an error. No pooling or automatic refit occurs.
    Keep an independent test set for assessing the selected model afterward.
    """
    if not isinstance(training_data, Mapping) or not training_data:
        raise ValueError("training_data must be a nonempty mapping of resolution names to datasets")
    if any(not isinstance(n, str) or not n.strip() for n in training_data):
        raise ValueError("resolution names must be nonempty strings")
    if not isinstance(response, str) or not response.strip():
        raise ValueError("response must name an outcome column")
    if callable(metric):
        if not isinstance(greater_is_better, (bool, np.bool_)):
            raise ValueError("custom metrics require greater_is_better=True or False")
        maximize = bool(greater_is_better)
    else:
        if not isinstance(metric, str) or metric.upper() not in ("PCC", "SCC", "MSE"):
            raise ValueError("metric must be PCC, SCC, MSE, or a function")
        metric = metric.upper()
        maximize = metric != "MSE"
        if greater_is_better is not None and (
                not isinstance(greater_is_better, (bool, np.bool_)) or greater_is_better != maximize):
            raise ValueError("greater_is_better conflicts with the built-in metric")
    if fit_func is None:
        fit_func = lambda x, y: LinearRegression().fit(x, y)
    if predict_func is None:
        predict_func = lambda model, x: model.predict(x)
    if not callable(fit_func) or not callable(predict_func):
        raise ValueError("fit_func and predict_func must be functions")

    x_tuning, y_tuning = _data(tuning_data, response)
    rows, best = [], None
    for name, data in training_data.items():
        try:
            x, y = _data(data, response, x_tuning.columns)
            model = fit_func(x, y)
            score = _score(y_tuning, predict_func(model, x_tuning.copy()), metric)
        except Exception as exc:
            raise ValueError(f"resolution {name!r}: {exc}") from exc
        rows.append({"resolution": name, "score": score})
        if best is None or (score > best[1] if maximize else score < best[1]):
            best = (name, score, model)
    scores = pd.DataFrame(rows).sort_values("score", ascending=not maximize, kind="stable").reset_index(drop=True)
    return {"selected_resolution": best[0], "score": best[1], "model": best[2], "scores": scores}
