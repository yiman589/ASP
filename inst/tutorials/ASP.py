"""After installing ASP: python inst/tutorials/ASP.py"""
import numpy as np
import pandas as pd
from asp import ASP

# Replace these synthetic tables with your prepared training resolutions.
training_data = {
    "cell": pd.DataFrame({"x": [0, 1, 2, 3], "y": [1, 2, 3, 4]}),
    "fine": pd.DataFrame({"x": [0, 1, 2], "y": [1, 3, 5]}),
}
# The same separate tuning set evaluates every candidate model.
tuning_data = pd.DataFrame({"x": [4, 5, 6], "y": [9, 11, 13]})
result = ASP(training_data, tuning_data, metric="MSE")
print(result["selected_resolution"])
print(result["scores"])

# Only after selection, evaluate the selected model on an untouched test set.
test_data = pd.DataFrame({"x": [7, 8], "y": [15, 17]})
predictions = result["model"].predict(test_data[["x"]])
print("Test MSE:", np.mean((predictions - test_data.y) ** 2))

assert result["selected_resolution"] == "fine" and result["score"] < 1e-12
np.testing.assert_allclose(predictions, test_data.y, atol=1e-12)
