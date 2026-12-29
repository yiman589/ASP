# ASP: Adaptive Sample Pooling

ASP selects a sample pooling resolution based on performance on a **tuning set
(validation set)**, with a focus on single-cell genomics. Both R and Python use
one function, `ASP`.

Provide training datasets that you have already prepared at different resolutions
and a separate tuning dataset. ASP fits a model on each training dataset,
evaluates every model on the same tuning set, and returns the best resolution
and its fitted model. ASP does not create pseudobulk profiles or metacells.

## Install

**R**

```r
install.packages("remotes") # once
remotes::install_github("yiman589/ASP")
library(ASP)
```

**Python**

```bash
python -m pip install "git+https://github.com/yiman589/ASP.git#subdirectory=python"
```

From a local checkout, use `R CMD INSTALL .` or `python -m pip install ./python`.
R requires R >=4.1; Python requires Python >=3.9, NumPy, pandas, and scikit-learn.

## R example

```r
library(ASP)

training_data <- list(
  cell = data.frame(x = 0:3, y = 1:4),
  fine = data.frame(x = 0:2, y = c(1, 3, 5))
)
tuning_data <- data.frame(x = 4:6, y = c(9, 11, 13))

result <- ASP(training_data, tuning_data, metric = "MSE")
result$selected_resolution # "fine"
result$scores
predict(result$model, newdata = data.frame(x = c(7, 8))) # 15, 17
```

## Python example

```python
import pandas as pd
from asp import ASP

training_data = {
    "cell": pd.DataFrame({"x": [0, 1, 2, 3], "y": [1, 2, 3, 4]}),
    "fine": pd.DataFrame({"x": [0, 1, 2], "y": [1, 3, 5]}),
}
tuning_data = pd.DataFrame({"x": [4, 5, 6], "y": [9, 11, 13]})

result = ASP(training_data, tuning_data, metric="MSE")
print(result["selected_resolution"]) # fine
print(result["scores"])
result["model"].predict(pd.DataFrame({"x": [7, 8]})) # [15, 17]
```

## Inputs and results

Each dataset has observations in rows and numeric features plus an outcome in
columns. All datasets must share feature names, but training row counts may
vary. The outcome defaults to `y`; change it with `response="your_column"`.
Missing and non-finite values are rejected.

The default model is linear regression. `metric` can be `"PCC"` (Pearson,
maximize; default), `"SCC"` (Spearman, maximize), or `"MSE"` (minimize).
The result is an R list or Python dictionary with `selected_resolution`, `score`,
`model`, and `scores`. Scores are measured on the tuning set. Exact ties select
the first resolution; failed fits or undefined scores produce an error.

For another model, pass `fit_func(x, y)` and, if needed,
`predict_func(model, x)`. A custom `metric(truth, prediction)` must return one
finite number and specify `greater_is_better` (`TRUE`/`FALSE` in R,
`True`/`False` in Python). See `?ASP` in R or `help(ASP)` in Python.

The tuning set is used for selection, never for fitting. Split samples before
preparing resolutions, and reserve a separate test set for final assessment.
There is no automatic refitting after selection.

Runnable tutorials: [R](inst/tutorials/ASP.R) and [Python](inst/tutorials/ASP.py).
The examples use synthetic data and do not establish a biological optimum.

Author: Yi Man · yman4@jhu.edu · [MIT license](LICENSE.md)
