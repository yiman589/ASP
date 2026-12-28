"""Compare installed R and Python ASP packages on shared fixtures."""
from pathlib import Path
import os
import subprocess
import tempfile
import numpy as np
import pandas as pd
from asp import rank_resolutions, score_predictions, select_predictions, select_resolution

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "inst" / "extdata"


def compare_scores(python, r):
    assert python.resolution.tolist() == r.resolution.tolist(), (python, r)
    assert python.status.tolist() == r.status.tolist()
    np.testing.assert_allclose(python.score, r.score, atol=1e-12, rtol=1e-12)
    np.testing.assert_allclose(python["rank"], r["rank"], atol=0, rtol=0)


with tempfile.TemporaryDirectory(prefix="asp-parity-") as output:
    subprocess.run([os.environ.get("RSCRIPT", "Rscript"), str(ROOT / "scripts/check_parity.R"),
                    str(DATA), output], check=True)
    read = lambda name: pd.read_csv(Path(output) / name)
    pred = pd.read_csv(DATA / "predictions.csv")
    for row in read("metrics.csv").itertuples():
        np.testing.assert_allclose(score_predictions(pred.y, pred[row.resolution], row.metric),
                                   row.score, atol=1e-12, rtol=1e-12)
    training = {name: pd.read_csv(DATA / f"training_{name}.csv") for name in ("cell", "fine")}
    fit = select_resolution(training, pd.read_csv(DATA / "validation.csv"), metric="MSE")
    compare_scores(fit.scores, read("fit_scores.csv"))
    test = pd.read_csv(DATA / "test.csv")
    np.testing.assert_allclose(fit.predict(test[["x2", "x1"]]), read("test_predictions.csv").prediction, atol=1e-12)
    ranked = rank_resolutions(pd.read_csv(DATA / "tasks.csv"))
    compare_scores(ranked.scores, read("task_scores.csv"))
    assert read("winners.csv").resolution.tolist() == [fit.selected_resolution, ranked.selected_resolution]
    tied = select_predictions({"z": [1, 2, 3], "a": [1, 2, 3]}, [1, 2, 3], "MSE")
    compare_scores(tied.scores, read("ties.csv"))
    recorded = select_predictions({"bad": [1, 1, 1], "good": [1, 2, 3]}, [1, 2, 3], errors="record")
    compare_scores(recorded.scores, read("failures.csv"))
print("R/Python parity passed: metrics, selection, predictions, task ranks, ties, failures.")
