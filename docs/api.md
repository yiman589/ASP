# API and parity contract

R and Python share data semantics, function names, metrics, and ranking rules.
Native models are not transferable between languages. Different training
libraries and solvers need not produce bitwise identical predictions. Shared
fixtures test scores, predictions, and selection to a tolerance of 1e-12 on
well-conditioned linear examples.

## Data contract

`training_data` is a named R list or insertion-ordered Python mapping of data
frames. Names are unique nonempty resolution identifiers. Candidate row counts
may differ; feature names must agree. `response="y"` identifies the outcome by
name, wherever it appears. Features must be finite real numeric columns, not
logical or categorical columns. Encode categorical features and handle missing
values using training-only transformations before passing data.

`validation_data` contains the same feature set and response. During fitting,
features are aligned by name in validation feature order. Validation observations
are never passed to the fitting callback. Existing models must accept the supplied
feature order or handle column names themselves.

`predict` accepts feature-only data. Fitted/evaluated results reorder features by
stored names and reject missing/extra columns. Raw predictions are aligned by
**position**, not pandas indices or R row names. Align sample IDs yourself. This
release supports one scalar response/prediction per row. For multivariate tasks,
compute an appropriate scalar score externally and use `rank_resolutions`.

## Result fields

| Field | Meaning |
| --- | --- |
| `selected_resolution` | Winning input name |
| `score` | Winning validation metric or weighted mean rank |
| `scores` | Sorted table: `resolution`, `score`, `status`, `error`, `rank` |
| `metric`, `greater_is_better` | Objective and optimization direction |
| `model` | Winning fitted/supplied model, otherwise `None` / `NULL` |
| `predictions` | Winning validation predictions; absent for task ranking |
| `feature_names` | Feature order for fit/evaluate workflows |
| `task_scores` | Original task table plus `task_rank` for task ranking |

Use `result.predict(new_data)` in Python and `predict(result, newdata)` in R.
ASP retains only the winning newly fitted model. Save scores as CSV and native
models using their library's serialization. R results can use `saveRDS`; custom
callbacks must remain usable after loading. Prediction-only and task results do
not store feature names; the supplied model/callback is responsible for its schema.

## Selection functions

`select_resolution(training_data, validation_data, response="y", metric="PCC", ...)`
fits an independent model per candidate. `fit_func(X, y)` returns a fitted model;
`predict_func(model, X)` returns a vector. Defaults are R `stats::lm` and Python
`LinearRegression`, both with an intercept. Python also accepts a zero-argument
`model_factory` that creates a fresh sklearn estimator; it is mutually exclusive
with `fit_func`. Put hyperparameters, preprocessing, and seeds inside the callback
or factory. There is no pooling, splitting, normalization, or automatic refit.

`evaluate_models(models, validation_data, response="y", metric="PCC", ...)`
compares named existing models without training. Optional `predict_func` adapts
models that lack the default prediction interface.

`select_predictions(predictions, y_true, metric="PCC", ...)` compares named aligned
vectors. Optional `models` must match all prediction names. Without models, the
result selects a resolution but cannot predict new observations.

All three accept `greater_is_better` for custom metrics and `errors="raise"`
(default) or `errors="record"` for candidate failures.

## Metrics

`score_predictions(y_true, y_pred, metric="PCC", greater_is_better=...)` returns a
finite scalar. Names are case-insensitive.

| Metric | Definition | Optimize |
| --- | --- | --- |
| PCC | Pearson correlation | Maximize |
| SCC | Pearson correlation of average ranks (Spearman) | Maximize |
| MSE | Mean squared error | Minimize |
| RMSE | Square root of MSE | Minimize |
| MAE | Mean absolute error | Minimize |
| R2 | `1 - sum((truth-pred)^2) / sum((truth-mean(truth))^2)` | Maximize |
| ACCURACY | Fraction of equal class labels | Maximize |

Correlations require at least two observations and nonconstant vectors. R2
requires two observations and nonconstant truth; it may be negative. Undefined
or non-finite scores are errors, never replaced with zero. ACCURACY expects
labels, not probabilities; use the same label type in truth and predictions.
Classification requires a suitable model and label-returning predictor.

Custom metrics receive `(truth, prediction)` and return one finite number. They
require `greater_is_better=True/False` (R: `TRUE/FALSE`). Built-in directions cannot
be overridden. Custom metrics validate their own mathematical domain. Probability
losses may use scalar probability predictions and a custom metric.

## Multiple tasks

`rank_resolutions(evaluations, models=..., predict_func=...)` minimizes weighted
mean within-task rank. Required columns: `resolution`, `task`, `score`, and boolean
`greater_is_better`. Optional positive `weight` defaults to 1. Each candidate must
have exactly one finite score per task; weight and direction must be constant
within a task. Tied task scores receive average ranks. Aggregate score is
`sum(weight*task_rank)/sum(weight)`. Ranks discard effect sizes; inspect raw scores
too. No fitting occurs. Optional models must match every resolution name.

## Ties and failures

Exact ties select the first candidate in input order (first appearance in a task
table). No rounding or tolerance is applied. Score tables use competition ranks:
tied winners receive 1, followed by 3. Task-level ties use average ranks.

`errors="raise"` stops on fit/predict/score failures. `errors="record"` retains the
error message with missing score/rank and selects among successful candidates.
All failures raise with the candidate error details. Schema, unknown-metric, and
invalid-direction errors always raise. Failures are not statistical evidence
against a resolution; resolve them before scientific interpretation.

## Optional PyTorch adapter

Install with `python -m pip install './python[torch]'` from a checkout. Helpers in
`asp.torch_utils` provide CPU float32 scalar regression with Adam/MSE:
`train_torch_model` and `predict_torch_model`. Set the torch seed before creating
the model to control initialization. Training uses a forked CPU RNG context.
Prediction supports `(n,)` or `(n, 1)` outputs, preserves singleton batches, and
restores training mode. Use callbacks for GPUs/custom training loops. R can use
native modeling libraries through the same callback contract.
