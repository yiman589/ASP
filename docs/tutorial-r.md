# R tutorial

Install from a checkout using `R CMD INSTALL .`. Run the complete tutorial:

```bash
Rscript inst/tutorials/r_workflow.R
```

After installation it is also available via `system.file("tutorials",
"r_workflow.R", package="ASP")`. It uses only base R and ASP and writes no files.

## Prepared training resolutions

```r
library(ASP)
fixture <- function(name) read.csv(system.file("extdata", name, package = "ASP"))
training <- list(cell = fixture("training_cell.csv"), fine = fixture("training_fine.csv"))
validation <- fixture("validation.csv")
test <- fixture("test.csv")
result <- select_resolution(training, validation, response = "y", metric = "MSE")
result$selected_resolution # "fine"
result$scores # fine: approximately 0; cell: 2.5
predictions <- predict(result, test[c("x1", "x2")])
score_predictions(test$y, predictions, "MSE") # approximately 0
```

The synthetic `fine` data follow `y = 1 + 2*x1 - x2`. Replace these tables with
your prepared resolutions. Candidate training row counts may differ, but numeric
feature names must agree. Choose your outcome column with `response`; it can
appear anywhere in the table.

## Custom model functions

`fit_func(x, y)` receives training features/outcomes and returns a fitted model.
`predict_func(model, x)` predicts one outcome per row of feature-only data. For
example, use a no-intercept model:

```r
fit_no_intercept <- function(x, y) lm(y ~ . - 1, data = x)
result <- select_resolution(training, validation, metric = "MSE",
                            fit_func = fit_no_intercept)
```

A matrix-interface library can be integrated explicitly, for example if you
install `glmnet` separately:

```r
# fit_ridge <- function(x, y) {
#   glmnet::glmnet(as.matrix(x), y, alpha = 0, lambda = 0.1)
# }
# predict_ridge <- function(model, x) {
#   as.numeric(predict(model, newx = as.matrix(x), s = 0.1))
# }
# result <- select_resolution(training, validation, metric = "MSE",
#                             fit_func = fit_ridge, predict_func = predict_ridge)
```

Keep learned preprocessing inside callbacks and fit it only on training data.
ASP does not silently switch interfaces when a fitting function fails.

## Classification

```r
train <- data.frame(x = c(-3, -2, -1, 1, 2, 3), label = c(0, 0, 1, 0, 1, 1))
valid <- data.frame(x = c(-1.5, 1.5), label = c(0, 1))
fit_binary <- function(x, y) glm(y ~ ., data = x, family = binomial())
predict_label <- function(model, x) {
  as.integer(predict(model, newdata = x, type = "response") >= 0.5)
}
classification <- select_resolution(
  list(cell = train, coarse = train[c(1, 3, 4, 6), ]), valid,
  response = "label", metric = "ACCURACY",
  fit_func = fit_binary, predict_func = predict_label
)
```

ACCURACY takes labels. The threshold is fixed before inspecting validation scores.
R and Python support the same task; different native fitting algorithms or
regularization need not yield identical trained models.

## Existing models, predictions, and custom metrics

```r
models <- lapply(training, function(d) lm(y ~ ., data = d))
existing <- evaluate_models(models, validation, metric = "MSE")
pred <- fixture("predictions.csv")
vectors <- as.list(pred[c("cell", "fine", "coarse")])
selected <- select_predictions(vectors, pred$y, metric = "MAE")
maximum_error <- function(truth, prediction) max(abs(truth - prediction))
custom <- select_predictions(vectors, pred$y, maximum_error, greater_is_better = FALSE)
```

Align prediction vectors by sample IDs before calling ASP. An optional named
`models` list retains the winner when selecting from predictions. Without it,
the result identifies a resolution but cannot predict new data. Export scores
with `write.csv(result$scores, "scores.csv", row.names=FALSE)` and save the result
using `saveRDS(result, "selection.rds")`. Preserve any custom callback dependencies
when reloading. See [multiple tasks](evaluation-tasks.md) for paired task scores.
