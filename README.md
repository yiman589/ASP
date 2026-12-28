# ASP: Adaptive Sample Pooling

ASP selects a sample pooling resolution using downstream validation tasks.
Supply prepared datasets, fitted models, predictions, or evaluation scores;
receive the selected resolution, its model when available, and a ranked score
table. **The R and Python packages implement the same selection rules.**

ASP does not currently construct pseudobulk profiles or metacells. Resolution
names are user-defined identifiers, and the choice depends on your evaluation
objective. Author: Yi Man · yman4@jhu.edu · MIT license · Version 0.1.0.

## Installation

The R package lives at the repository root; the Python distribution lives in
`python/`. Install only the language you need. Neither requires the other.
GitHub installation works after this repository is published as `yiman589/ASP`.
This version is not published to CRAN or PyPI.

**R >= 4.1**

```r
install.packages("remotes") # once
remotes::install_github("yiman589/ASP")
library(ASP)
```

For a local checkout: run `R CMD INSTALL .` from the repository root. The R
package uses only base R and `stats`.

**Python >= 3.9**

```bash
python -m pip install "git+https://github.com/yiman589/ASP.git#subdirectory=python"
# Or, from a local checkout:
python -m pip install ./python
```

The distribution name is `asp-pooling`; import it as `asp`. Dependencies are
NumPy, pandas, and scikit-learn. PyTorch is optional.

## Quick start

These synthetic tables stand in for already prepared candidate resolutions.
Rows are observations; columns contain numeric features and one response. They
demonstrate the interface, not the biological effectiveness of pooling.

```python
import pandas as pd
from asp import select_resolution

cell = pd.DataFrame({"x": [0., 1., 2., 3.], "y": [1., 2., 3., 4.]})
fine = pd.DataFrame({"x": [0., 1., 2.], "y": [1., 3., 5.]})
validation = pd.DataFrame({"x": [4., 5., 6.], "y": [9., 11., 13.]})
result = select_resolution({"cell": cell, "fine": fine}, validation, metric="MSE")
print(result.selected_resolution) # fine
print(result.scores)
predictions = result.predict(pd.DataFrame({"x": [7., 8.]})) # [15, 17]
model = result.model
```

```r
library(ASP)
cell <- data.frame(x = 0:3, y = 1:4)
fine <- data.frame(x = 0:2, y = c(1, 3, 5))
validation <- data.frame(x = 4:6, y = c(9, 11, 13))
result <- select_resolution(list(cell = cell, fine = fine), validation, metric = "MSE")
result$selected_resolution # "fine"
result$scores
predictions <- predict(result, data.frame(x = c(7, 8))) # 15, 17
model <- result$model
```

## Choose an entry point

| Your input | Function in both languages | Result |
| --- | --- | --- |
| Prepared training datasets and validation data | `select_resolution` | Selected resolution and fitted model |
| Fitted models and validation data | `evaluate_models` | Selected existing model; no retraining |
| Aligned predictions and outcomes | `select_predictions` | Selected resolution; optional supplied model |
| One score per resolution and evaluation task | `rank_resolutions` | Selection by weighted mean task rank |
| Truth and predictions for one model | `score_predictions` | One metric value |

Metrics include PCC, SCC, MSE, RMSE, MAE, R2, accuracy, and custom scalar scores.
Default fitting uses linear regression with an intercept. Supply fitting and
prediction callbacks for classification or another model family. Native model
objects differ between languages; shared scoring/ranking rules are equivalent.

## Tutorials and documentation

- [Python walkthrough](docs/tutorial-python.md) · [executable script](inst/tutorials/python_workflow.py)
- [R walkthrough](docs/tutorial-r.md) · [executable script](inst/tutorials/r_workflow.R)
- [Multiple tasks and external checkpoints](docs/evaluation-tasks.md)
- [API and cross-language contract](docs/api.md)
- [Validation design](docs/validation.md)
- [Development and tests](CONTRIBUTING.md)
- [Local verification results](docs/verification.md)
- [GitHub publication instructions](docs/releasing.md)

R includes installed help pages (`?ASP::select_resolution`) and tutorials.
Python includes public docstrings (`help(select_resolution)`). Both test suites
use the same [synthetic fixtures](inst/extdata/), and CI checks numerical parity.

## Interpreting a selection

The winner is the best observed candidate for your validation objective. It is
not a universal optimal resolution or an unbiased test-performance estimate.
Split biological subjects **before** constructing training resolutions. Fit
transformations only on training data and compare candidates on the same
validation observations. Use an untouched test set for the final assessment.
ASP does not infer independence between donors, samples, cells, or perturbations.

Exact ties use input order. Undefined scores raise by default; `errors="record"`
retains candidate failures in the score table and selects among successful
candidates. All failures still raise, as do schema errors. No automatic refit on
validation data occurs. Prediction-only selection cannot return a model unless
you also supply one.

## Prototype compatibility

`adaptPooling` (R) and `adapt_pooling` (Python) remain as deprecated wrappers.
Their historical `test_data` argument is used for selection and must be treated
as validation data. R matrix-interface models now use explicit callbacks instead
of silently falling back after a formula-fit error. Install the Python package
before using the prototype import shims in `python/core.py`.
