# Python tutorial

Install the package from a checkout with `python -m pip install ./python`.
Run the complete example from the repository root:

```bash
python inst/tutorials/python_workflow.py
```

The executable tutorial uses the included synthetic CSVs, writes no files, and
demonstrates regression, classification, existing models, predictions, a custom
metric, and task ranking. It requires only the core dependencies.

## Prepared training resolutions

```python
from pathlib import Path
import pandas as pd
from asp import select_resolution, score_predictions

data = Path("inst/extdata") # from the repository root
training = {name: pd.read_csv(data / f"training_{name}.csv")
            for name in ("cell", "fine")}
validation = pd.read_csv(data / "validation.csv")
test = pd.read_csv(data / "test.csv")
result = select_resolution(training, validation, response="y", metric="MSE")
print(result.selected_resolution) # fine
print(result.scores) # fine: approximately 0; cell: 2.5
predictions = result.predict(test.drop(columns="y"))
print(score_predictions(test.y, predictions, "MSE")) # approximately 0
```

The `fine` fixture follows `y = 1 + 2*x1 - x2`. These fixtures demonstrate the
API, not a biological benchmark. Replace them with your own prepared resolutions
and independent validation/test sets. Training row counts can differ; feature
names must agree. The response column can appear anywhere in the table.

## Model choice and training-only preprocessing

```python
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

result = select_resolution(
    training, validation, metric="MSE",
    model_factory=lambda: make_pipeline(StandardScaler(), Ridge(alpha=0.1)),
)
```

The factory creates a fresh model for each resolution. Its scaler learns only
from that candidate's training observations. Alternatively, use `fit_func(X, y)`
and `predict_func(model, X)` for another framework. The winner is `result.model`;
`result.predict` also aligns/checks feature names.

## Classification

```python
from sklearn.linear_model import LogisticRegression

train = pd.DataFrame({"x": [-3., -2., -1., 1., 2., 3.],
                      "label": ["A", "A", "A", "B", "B", "B"]})
coarse = pd.DataFrame({"x": [-2., 2.], "label": ["A", "B"]})
valid = pd.DataFrame({"x": [-1.5, 1.5], "label": ["A", "B"]})
classification = select_resolution(
    {"cell": train, "coarse": coarse}, valid, response="label",
    metric="ACCURACY", model_factory=lambda: LogisticRegression(random_state=0),
)
```

The first candidate wins an exact tie. ACCURACY takes labels. For probability
losses use a probability-returning callback and custom scalar metric with an
explicit direction. Set model seeds yourself for reproducible training.

## Existing predictions and custom metrics

```python
from asp import select_predictions, evaluate_models

# For already fitted models:
# result = evaluate_models({"cell": model_a, "fine": model_b}, validation, metric="MSE")

pred = pd.read_csv(data / "predictions.csv")
vectors = {name: pred[name].to_numpy() for name in ("cell", "fine", "coarse")}
selected = select_predictions(vectors, pred.y.to_numpy(), metric="MAE")

def maximum_error(truth, prediction):
    return float(abs(truth - prediction).max())

custom = select_predictions(vectors, pred.y, maximum_error, greater_is_better=False)
```

Align all vectors to the same sample IDs yourself; ASP aligns predictions by
position. Optionally supply a `models` mapping with the same names to retain the
winning model. Prediction vectors alone cannot reconstruct a model.

Export an audit table using `result.scores.to_csv("scores.csv", index=False)`.
Save native models using their framework's serialization tools, preserving custom
callback definitions where needed. See [multiple tasks](evaluation-tasks.md).
