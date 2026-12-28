"""Behavior tests and shared numerical contract with the R package."""
from pathlib import Path
import unittest
import warnings
import numpy as np
import pandas as pd
from asp import (adapt_pooling, evaluate_models, rank_resolutions,
                 score_predictions, select_predictions, select_resolution)

DATA = Path(__file__).resolve().parents[2] / "inst/extdata"


class SelectionTests(unittest.TestCase):
    def setUp(self):
        self.pred = pd.read_csv(DATA / "predictions.csv")
        self.training = {n: pd.read_csv(DATA / f"training_{n}.csv") for n in ("cell", "fine")}
        self.validation = pd.read_csv(DATA / "validation.csv")

    def test_shared_metric_contract(self):
        for row in pd.read_csv(DATA / "expected_metrics.csv").itertuples():
            with self.subTest(metric=row.metric, resolution=row.resolution):
                self.assertAlmostEqual(score_predictions(self.pred.y, self.pred[row.resolution], row.metric), row.score, places=12)

    def test_fit_and_reuse(self):
        result = select_resolution(self.training, self.validation, metric="MSE")
        self.assertEqual(result.selected_resolution, "fine")
        self.assertAlmostEqual(result.score, 0, places=20)
        test = pd.read_csv(DATA / "test.csv")
        np.testing.assert_allclose(result.predict(test[["x2", "x1"]]), test.y, atol=1e-12)
        self.assertEqual(result.scores.resolution.tolist(), ["fine", "cell"])
        self.assertAlmostEqual(result.scores.score.iloc[1], 2.5)
        with self.assertRaisesRegex(ValueError, "features exactly"):
            result.predict(test)

    def test_response_and_feature_order(self):
        training = {k: v.rename(columns={"y": "target"})[["x2", "target", "x1"]] for k, v in self.training.items()}
        result = select_resolution(training, self.validation.rename(columns={"y": "target"}), response="target", metric="MAE")
        self.assertEqual(result.selected_resolution, "fine")

    def test_existing_models_no_refit(self):
        class Model:
            def predict(self, x):
                return 1 + 2 * x.x1.to_numpy() - x.x2.to_numpy()
            def fit(self, *args):
                raise AssertionError("must not retrain")
        model = Model()
        result = evaluate_models({"fine": model}, self.validation, metric="MSE")
        self.assertIs(result.model, model)
        self.assertEqual(result.score, 0)
        selected = select_predictions({"fine": result.predictions}, self.validation.y,
                                      "MSE", models={"fine": model})
        self.assertIs(selected.model, model)
        np.testing.assert_allclose(selected.predict(self.validation.drop(columns="y")), self.validation.y)

    def test_ties_and_directions(self):
        predictions = {n: self.pred[n] for n in ("cell", "fine", "coarse")}
        for metric in ("PCC", "SCC", "MSE", "MAE", "RMSE", "R2"):
            self.assertEqual(select_predictions(predictions, self.pred.y, metric).selected_resolution, "fine")
        result = select_predictions({"z": [1, 2], "a": [1, 2]}, [1, 2], "MSE")
        self.assertEqual(result.selected_resolution, "z")
        self.assertEqual(result.scores["rank"].tolist(), [1, 1])
        with self.assertRaisesRegex(ValueError, "no model"):
            result.predict(pd.DataFrame({"x": [1]}))

    def test_failure_policy(self):
        result = select_predictions({"bad": [2, 2, 2], "ok": [1, 2, 3]}, [1, 2, 3], errors="record")
        self.assertEqual(result.selected_resolution, "ok")
        self.assertEqual(result.scores.status.tolist(), ["ok", "error"])
        self.assertIn("undefined", result.scores.error.iloc[1])
        self.assertTrue(np.isnan(result.scores["rank"].iloc[1]))
        for metric in ("PCC", "SCC", "R2"):
            with self.assertRaisesRegex(ValueError, "undefined"):
                score_predictions([1, 1], [1, 2], metric)
        with self.assertRaisesRegex(ValueError, "no valid candidates"):
            select_predictions({"bad": [1, 1]}, [1, 2], errors="record")
        with self.assertRaisesRegex(ValueError, "candidate 'bad'"):
            select_predictions({"bad": [1, 1]}, [1, 2])

    def test_custom_metric_and_classification(self):
        loss = lambda t, p: float(np.mean(np.abs(t - p)))
        with self.assertRaisesRegex(ValueError, "require"):
            score_predictions([1, 2], [1, 2], loss)
        result = select_predictions({"bad": [2, 1], "good": [1, 2]}, [1, 2], loss, greater_is_better=False)
        self.assertEqual(result.selected_resolution, "good")
        self.assertEqual(result.metric, "custom")
        self.assertEqual(score_predictions(["A", "B"], ["A", "A"], "accuracy"), 0.5)
        from sklearn.linear_model import LogisticRegression
        train = pd.DataFrame({"x": [-2, -1, 1, 2], "y": ["A", "A", "B", "B"]})
        validation = pd.DataFrame({"x": [-1.5, 1.5], "y": ["A", "B"]})
        result = select_resolution({"cell": train}, validation, metric="ACCURACY", model_factory=LogisticRegression)
        self.assertEqual(result.score, 1)

    def test_bad_inputs(self):
        for truth, pred in [([], [1]), ([np.nan], [1]), ([np.inf], [1]), ([[1]], [1]), ([1, 2], [1]), ([True], [1])]:
            with self.assertRaises(ValueError):
                score_predictions(truth, pred, "MSE")
        with self.assertRaises(ValueError):
            score_predictions([1], [1], "MSE", greater_is_better=True)
        with self.assertRaises(ValueError):
            select_predictions({}, [1])
        for malformed in (self.validation.drop(columns="x1"), self.validation.assign(x1=np.nan), self.validation.assign(x1="bad")):
            with self.assertRaises(ValueError):
                select_resolution(self.training, malformed, errors="record")
        for value in ([1], True, 1j, np.nan):
            with self.assertRaises(ValueError):
                score_predictions([1], [1], lambda a, b: value, greater_is_better=True)
        with self.assertRaises(ValueError):
            select_predictions({"a": [1]}, [1], "MSE", models={"b": object()})
        with self.assertRaises(ValueError):
            select_resolution(self.training, self.validation, model_factory=lambda: None, fit_func=lambda x, y: None)

    def test_callbacks_and_failures(self):
        calls = []
        def fit(x, y):
            calls.append(len(x))
            if y[0] == 2:
                raise RuntimeError("intentional failure")
            return {"offset": 1}
        def predict(model, x):
            return model["offset"] + 2 * x.x1 - x.x2
        result = select_resolution(self.training, self.validation, metric="MSE", fit_func=fit, predict_func=predict, errors="record")
        self.assertEqual(calls, [6, 6])
        self.assertEqual(result.selected_resolution, "fine")
        np.testing.assert_allclose(result.predict(self.validation.drop(columns="y")), self.validation.y)

    def test_task_ranking(self):
        tasks = pd.read_csv(DATA / "tasks.csv")
        result = rank_resolutions(tasks)
        self.assertEqual(result.selected_resolution, "fine")
        np.testing.assert_allclose(result.scores.score, [5 / 3, 2, 7 / 3])
        self.assertEqual(result.scores.resolution.tolist(), ["fine", "coarse", "cell"])
        for invalid in (tasks.iloc[:-1], pd.concat([tasks, tasks.iloc[:1]]), tasks.assign(score=np.nan), tasks.assign(weight=0), tasks.assign(greater_is_better=1)):
            with self.assertRaises(ValueError):
                rank_resolutions(invalid)
        for col, value in (("weight", 3), ("greater_is_better", False)):
            bad = tasks.copy(); bad.loc[0, col] = value
            with self.assertRaises(ValueError):
                rank_resolutions(bad)
        self.assertTrue(np.isfinite(rank_resolutions(tasks.assign(weight=1e308)).score))

    def test_original_interface(self):
        training = {k: v[["y", "x1", "x2"]] for k, v in self.training.items()}
        with warnings.catch_warnings(record=True) as messages:
            warnings.simplefilter("always")
            result = adapt_pooling(training, self.validation[["y", "x1", "x2"]], "MSE")
        self.assertEqual(result["selected_resolution"], "fine")
        self.assertTrue(any(issubclass(m.category, DeprecationWarning) for m in messages))


if __name__ == "__main__":
    unittest.main()
