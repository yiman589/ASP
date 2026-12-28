"""The public selection API. Rows are observations; columns are features."""

from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any, Callable, Optional
import warnings

import numpy as np
import pandas as pd


_DIRECTIONS = {"PCC": True, "SCC": True, "MSE": False, "RMSE": False,
               "MAE": False, "R2": True, "ACCURACY": True}


def _named(values, label):
    if not isinstance(values, Mapping) or not values:
        raise ValueError(f"{label} must be a nonempty mapping with resolution names")
    if any(not isinstance(k, str) or not k.strip() for k in values):
        raise ValueError(f"{label} names must be nonempty strings")


def _vector(values, label, numeric=False):
    arr = np.asarray(values)
    if arr.ndim != 1 or not arr.size:
        raise ValueError(f"{label} must be a nonempty one-dimensional vector")
    if pd.isna(arr).any() or np.iscomplexobj(arr):
        raise ValueError(f"{label} contains missing or complex values")
    if numeric:
        if not pd.api.types.is_numeric_dtype(arr.dtype) or pd.api.types.is_bool_dtype(arr.dtype):
            raise ValueError(f"{label} must contain real numeric values")
        arr = arr.astype(float)
        if not np.isfinite(arr).all():
            raise ValueError(f"{label} contains non-finite values")
    elif pd.api.types.is_numeric_dtype(arr.dtype) and not np.isfinite(arr).all():
        raise ValueError(f"{label} contains non-finite values")
    return arr


def _metric(metric, greater_is_better):
    if callable(metric):
        if not isinstance(greater_is_better, (bool, np.bool_)):
            raise ValueError("custom metrics require greater_is_better=True or False")
        return metric, bool(greater_is_better), "custom"
    if not isinstance(metric, str) or metric.upper() not in _DIRECTIONS:
        raise ValueError("metric must be PCC, SCC, MSE, RMSE, MAE, R2, ACCURACY, or callable")
    name = metric.upper()
    if greater_is_better is not None:
        if not isinstance(greater_is_better, (bool, np.bool_)) or bool(greater_is_better) != _DIRECTIONS[name]:
            raise ValueError("greater_is_better conflicts with the built-in metric")
    return name, _DIRECTIONS[name], name


def score_predictions(y_true, y_pred, metric="PCC", *, greater_is_better=None):
    """Score aligned 1-D vectors; custom metrics receive (truth, prediction).

    Undefined correlations and R2, missing values, and non-finite scores raise
    ValueError. ACCURACY expects class labels, not probabilities. Series indices
    are not aligned automatically: supply vectors in the same observation order.
    """
    metric, _, _ = _metric(metric, greater_is_better)
    numeric = isinstance(metric, str) and metric != "ACCURACY"
    truth = _vector(y_true, "y_true", numeric)
    pred = _vector(y_pred, "y_pred", numeric)
    if len(truth) != len(pred):
        raise ValueError("truth and predictions must have the same length")
    if callable(metric):
        value = metric(truth.copy(), pred.copy())
    elif metric == "ACCURACY":
        value = np.mean(truth == pred)
    elif metric in ("PCC", "SCC"):
        if len(truth) < 2 or np.ptp(truth) == 0 or np.ptp(pred) == 0:
            raise ValueError("correlation is undefined for fewer than two values or constant vectors")
        if metric == "SCC":
            truth = pd.Series(truth).rank(method="average").to_numpy()
            pred = pd.Series(pred).rank(method="average").to_numpy()
        value = np.corrcoef(truth, pred)[0, 1]
    elif metric == "R2":
        denominator = np.sum((truth - truth.mean()) ** 2)
        if len(truth) < 2 or denominator == 0:
            raise ValueError("R2 is undefined for fewer than two values or constant truth")
        value = 1 - np.sum((truth - pred) ** 2) / denominator
    elif metric == "MAE":
        value = np.mean(np.abs(truth - pred))
    else:
        value = np.mean((truth - pred) ** 2)
        if metric == "RMSE":
            value = np.sqrt(value)
    if (np.ndim(value) != 0 or not isinstance(value, (int, float, np.number))
            or isinstance(value, (bool, np.bool_)) or np.iscomplexobj(value) or not np.isfinite(value)):
        raise ValueError("metric must return one finite numeric score")
    return float(value)


def _features(data, names=None):
    if not isinstance(data, pd.DataFrame) or data.empty or data.shape[1] == 0:
        raise ValueError("features must be a nonempty pandas DataFrame")
    if not data.columns.is_unique or any(not isinstance(c, str) or not c.strip() for c in data.columns):
        raise ValueError("feature names must be unique nonempty strings")
    if names is not None:
        if set(data.columns) != set(names):
            raise ValueError("feature columns must match the training features exactly")
        data = data.loc[:, list(names)]
    for name in data.columns:
        _vector(data[name], f"feature {name!r}", numeric=True)
    return data.copy()


def _dataset(data, response, names=None):
    if (not isinstance(response, str) or not response.strip() or not isinstance(data, pd.DataFrame)
            or not data.columns.is_unique or response not in data):
        raise ValueError(f"data must be a DataFrame with a unique response column {response!r}")
    x = _features(data.drop(columns=[response]), names)
    y = _vector(data[response], "response")
    return x, y


def _predict(model, x):
    return model.predict(x)


@dataclass
class SelectionResult:
    """Selection outcome, ranked audit table, and optional reusable model.

    ``score`` is a validation score, not an unbiased test-performance estimate.
    A score-only result has no model; ``predict`` then raises ValueError.
    """

    selected_resolution: str
    score: float
    scores: pd.DataFrame
    metric: str
    greater_is_better: bool
    model: Any = None
    predictions: Optional[np.ndarray] = None
    feature_names: Optional[tuple] = None
    task_scores: Optional[pd.DataFrame] = None
    _predict_func: Callable = field(default=_predict, repr=False)

    def predict(self, new_data):
        """Predict with the selected model on numeric feature-only data."""
        if self.model is None:
            raise ValueError("this result has no model; provide models or fit candidates first")
        x = _features(new_data, self.feature_names)
        pred = _vector(self._predict_func(self.model, x), "predictions")
        if len(pred) != len(x):
            raise ValueError("model must return one prediction per observation")
        return pred


def _evaluate(candidates, evaluate, truth, metric, greater_is_better, errors, feature_names=None, predict_func=None):
    _named(candidates, "candidates")
    metric, direction, metric_name = _metric(metric, greater_is_better)
    truth = _vector(truth, "y_true", isinstance(metric, str) and metric != "ACCURACY")
    if errors not in ("raise", "record"):
        raise ValueError("errors must be 'raise' or 'record'")
    rows, best = [], None
    for name, candidate in candidates.items():
        try:
            model, pred = evaluate(candidate)
            pred = _vector(pred, "predictions")
            score = score_predictions(truth, pred, metric, greater_is_better=direction)
            rows.append(dict(resolution=name, score=score, status="ok", error=""))
            if best is None or (score > best[1] if direction else score < best[1]):
                best = (name, score, model, pred.copy())
        except Exception as exc:
            if errors == "raise":
                raise ValueError(f"candidate {name!r} failed: {exc}") from exc
            rows.append(dict(resolution=name, score=np.nan, status="error", error=str(exc)))
    if best is None:
        details = "; ".join(f"{r['resolution']}: {r['error']}" for r in rows)
        raise ValueError(f"no valid candidates; {details}")
    scores = pd.DataFrame(rows)
    scores["rank"] = scores["score"].rank(method="min", ascending=not direction)
    scores = scores.sort_values("rank", kind="stable", na_position="last").reset_index(drop=True)
    return SelectionResult(best[0], best[1], scores, metric_name, direction,
                           best[2], best[3], feature_names,
                           _predict_func=predict_func or _predict)


def select_predictions(predictions, y_true, metric="PCC", *, greater_is_better=None, errors="raise", models=None, predict_func=None):
    """Select a resolution from named, already aligned prediction vectors.

    Optional ``models`` maps the same names to reusable fitted models. No models
    are fitted here. Ties select the first candidate in input order.
    """
    _named(predictions, "predictions")
    if models is not None:
        _named(models, "models")
        if set(models) != set(predictions):
            raise ValueError("models and predictions must have the same resolution names")
    candidates = {name: (None if models is None else models[name], pred)
                  for name, pred in predictions.items()}
    return _evaluate(candidates, lambda value: value, y_true, metric,
                     greater_is_better, errors, predict_func=predict_func)


def evaluate_models(models, validation_data, response="y", metric="PCC", *, predict_func=None, greater_is_better=None, errors="raise"):
    """Evaluate fitted models without training or refitting any model.

    Models must accept the same numeric features. ``predict_func(model, X)``
    adapts another framework or converts probabilities into class labels.
    """
    x, y = _dataset(validation_data, response)
    predict_func = predict_func or _predict
    return _evaluate(models, lambda model: (model, predict_func(model, x.copy())),
                     y, metric, greater_is_better, errors, tuple(x.columns), predict_func)


def select_resolution(training_data, validation_data, response="y", metric="PCC", *, model_factory=None, fit_func=None, predict_func=None, greater_is_better=None, errors="raise"):
    """Fit one independent model per prepared resolution and select by validation.

    ``training_data`` maps resolution names to DataFrames, which may have
    different row counts but must share feature names. Supply either a zero-
    argument ``model_factory`` returning a fresh sklearn-style estimator, or
    ``fit_func(X, y)`` returning a fitted model. The default is LinearRegression.
    Preprocessing belongs inside the fitting callback or estimator pipeline.
    No pooling, splitting, normalization, or post-selection refit is performed.
    """
    _named(training_data, "training_data")
    x, y = _dataset(validation_data, response)
    # Schema failures are input errors, not model failures: never silently skip.
    prepared = {name: _dataset(data, response, tuple(x.columns))
                for name, data in training_data.items()}
    if model_factory is not None and fit_func is not None:
        raise ValueError("provide model_factory or fit_func, not both")
    if fit_func is None:
        if model_factory is None:
            from sklearn.linear_model import LinearRegression
            model_factory = LinearRegression

        def fit_func(features, target):
            model = model_factory()
            model.fit(features, target)
            return model

    predict_func = predict_func or _predict

    def evaluate(data):
        features, target = data
        model = fit_func(features.copy(), target.copy())
        return model, predict_func(model, x.copy())

    return _evaluate(prepared, evaluate, y, metric, greater_is_better, errors,
                     tuple(x.columns), predict_func)


def rank_resolutions(evaluations, *, models=None, predict_func=None):
    """Select using a weighted mean of within-task ranks (lower is better).

    Input columns: resolution, task, score, greater_is_better; optional weight
    (default 1). Each resolution must have exactly one finite score on every
    task. Direction and positive weight must be constant within a task. Tied
    task scores receive average ranks. Aggregate ties use first appearance.
    Raw scores on different scales are never averaged. No fitting occurs.
    """
    required = {"resolution", "task", "score", "greater_is_better"}
    if not isinstance(evaluations, pd.DataFrame) or evaluations.empty or not evaluations.columns.is_unique or not required.issubset(evaluations):
        raise ValueError("evaluations needs resolution, task, score, greater_is_better columns")
    table = evaluations.copy().reset_index(drop=True)
    for col in ("resolution", "task"):
        if any(not isinstance(v, str) or not v.strip() for v in table[col]):
            raise ValueError(f"{col} must contain nonempty strings")
    _vector(table.score, "score", True)
    if table.duplicated(["resolution", "task"]).any():
        raise ValueError("duplicate resolution/task pair")
    names = list(dict.fromkeys(table.resolution))
    tasks = list(dict.fromkeys(table.task))
    if len(table) != len(names) * len(tasks):
        raise ValueError("every resolution must have a score for every task")
    if "weight" not in table:
        table["weight"] = 1.0
    weights = _vector(table.weight, "weight", True)
    if (weights <= 0).any():
        raise ValueError("weights must be positive")
    if any(not isinstance(v, (bool, np.bool_)) for v in table.greater_is_better):
        raise ValueError("greater_is_better must contain booleans")
    table["task_rank"] = np.nan
    for task in tasks:
        mask = table.task == task
        part = table.loc[mask]
        if part.greater_is_better.nunique() != 1 or part.weight.nunique() != 1:
            raise ValueError("direction and weight must be constant within a task")
        table.loc[mask, "task_rank"] = part.score.rank(method="average", ascending=not bool(part.greater_is_better.iloc[0]))
    rows = []
    for name in names:
        part = table.loc[table.resolution == name]
        weights = part.weight.to_numpy(dtype=float)
        weights = weights / weights.max()
        rows.append(dict(resolution=name, score=float(np.average(part.task_rank, weights=weights)), status="ok", error=""))
    scores = pd.DataFrame(rows)
    scores["rank"] = scores.score.rank(method="min")
    scores = scores.sort_values("rank", kind="stable").reset_index(drop=True)
    selected = scores.iloc[0]
    model = None
    if models is not None:
        _named(models, "models")
        if set(models) != set(names):
            raise ValueError("models must match all evaluated resolution names")
        model = models[selected.resolution]
    return SelectionResult(selected.resolution, float(selected.score), scores,
                           "weighted_mean_rank", False, model=model,
                           task_scores=table, _predict_func=predict_func or _predict)


def adapt_pooling(training_data_dict, test_data, metric="PCC", model_func=None, use_torch=False, **kwargs):
    """Compatibility wrapper for the original first-column response interface.

    ``test_data`` is used for selection and therefore serves as validation data.
    Returns the original dictionary keys plus model, scores, and result.
    """
    warnings.warn("adapt_pooling is deprecated; use select_resolution with validation_data", DeprecationWarning, stacklevel=2)
    if not isinstance(test_data, pd.DataFrame) or test_data.shape[1] < 2:
        raise ValueError("test_data must have a response and at least one feature")
    response = test_data.columns[0]
    if use_torch:
        if model_func is None:
            raise ValueError("use_torch=True requires model_func")
        from .torch_utils import train_torch_model, predict_torch_model

        def fit_func(x, y):
            return train_torch_model(model_func(x.shape[1], 1), x, y, **kwargs)

        result = select_resolution(training_data_dict, test_data, response, metric,
                                   fit_func=fit_func, predict_func=predict_torch_model)
    else:
        if model_func is None:
            from sklearn.linear_model import LinearRegression
            model_func = LinearRegression
        result = select_resolution(training_data_dict, test_data, response, metric,
                                   model_factory=lambda: model_func(**kwargs))
    return {"selected_resolution": result.selected_resolution, "score": result.score,
            "model": result.model, "scores": result.scores, "result": result}
