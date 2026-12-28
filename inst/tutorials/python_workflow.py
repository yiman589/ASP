"""Run after installing ASP: python path/to/python_workflow.py."""
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression, LogisticRegression, Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from asp import (evaluate_models, rank_resolutions, score_predictions,
                 select_predictions, select_resolution)

DATA = Path(__file__).resolve().parents[1] / "extdata"
training = {name: pd.read_csv(DATA / f"training_{name}.csv") for name in ("cell", "fine")}
validation = pd.read_csv(DATA / "validation.csv")
test = pd.read_csv(DATA / "test.csv")

selection = select_resolution(training, validation, metric="MSE")
print("Selected resolution:", selection.selected_resolution)
print(selection.scores.to_string(index=False))
assert selection.selected_resolution == "fine"
test_predictions = selection.predict(test.drop(columns="y"))
print("Final test MSE:", score_predictions(test.y, test_predictions, "MSE"))
np.testing.assert_allclose(test_predictions, test.y, atol=1e-12)

ridge = select_resolution(training, validation, metric="MSE",
    model_factory=lambda: make_pipeline(StandardScaler(), Ridge(alpha=0.1)))
print("Pipeline selection:", ridge.selected_resolution)

models = {name: LinearRegression().fit(df.drop(columns="y"), df.y) for name, df in training.items()}
existing = evaluate_models(models, validation, metric="MSE")
assert existing.selected_resolution == "fine"

pred = pd.read_csv(DATA / "predictions.csv")
vectors = {name: pred[name].to_numpy() for name in ("cell", "fine", "coarse")}
selected = select_predictions(vectors, pred.y, metric="MAE")
assert selected.selected_resolution == "fine"

def maximum_error(truth, prediction):
    return float(np.max(np.abs(truth - prediction)))

custom = select_predictions(vectors, pred.y, maximum_error, greater_is_better=False)
assert custom.selected_resolution == "fine"

train = pd.DataFrame({"x": [-3., -2., -1., 1., 2., 3.], "label": ["A", "A", "A", "B", "B", "B"]})
coarse = pd.DataFrame({"x": [-2., 2.], "label": ["A", "B"]})
valid = pd.DataFrame({"x": [-1.5, 1.5], "label": ["A", "B"]})
classification = select_resolution({"cell": train, "coarse": coarse}, valid,
    response="label", metric="ACCURACY", model_factory=lambda: LogisticRegression(random_state=0))
print("Classification validation accuracy:", classification.score)
assert classification.score == 1.0

ranked = rank_resolutions(pd.read_csv(DATA / "tasks.csv"))
assert ranked.selected_resolution == "fine"
print("Multiple-task ranking:\n", ranked.scores.to_string(index=False))
print("Python tutorial completed.")
