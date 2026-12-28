\name{select_resolution}
\alias{select_resolution}
\alias{evaluate_models}
\alias{select_predictions}
\title{Select a Resolution Using Downstream Validation}
\description{Fit models at prepared sample pooling resolutions, evaluate existing
models, or compare aligned predictions. Return the selected resolution, a reusable
model when available, and a ranked validation score table.}
\usage{
select_resolution(training_data, validation_data, response = "y", metric = "PCC",
  fit_func = .asp_fit, predict_func = .asp_predict,
  greater_is_better = NULL, errors = "raise")

evaluate_models(models, validation_data, response = "y", metric = "PCC",
  predict_func = .asp_predict, greater_is_better = NULL, errors = "raise")

select_predictions(predictions, y_true, metric = "PCC",
  greater_is_better = NULL, errors = "raise", models = NULL,
  predict_func = .asp_predict)
}
\arguments{
  \item{training_data}{Named list of prepared training data frames. Candidate
  row counts may differ; all must share the same finite numeric feature columns.}
  \item{validation_data}{Data frame of validation features and response.}
  \item{response}{Name of the response column, wherever it appears in the data.}
  \item{metric}{Metric name or a function; see \code{\link{score_predictions}}.}
  \item{fit_func}{Function \code{function(x, y)} returning a fresh fitted model.
  The default fits a linear regression with an intercept using \code{stats::lm}.}
  \item{predict_func}{Function \code{function(model, x)} returning one prediction
  per row. The default calls \code{stats::predict(model, newdata = x)}.}
  \item{greater_is_better}{Logical optimization direction, required for custom
  metrics. Built-in metric directions cannot be overridden.}
  \item{errors}{\code{"raise"} stops on candidate failures. \code{"record"}
  retains error messages and selects among successful candidates. All candidates
  failing is always an error, as are input schema errors.}
  \item{models}{Named list of fitted models. Optional for prediction selection;
  if provided its names must match the predictions exactly.}
  \item{predictions}{Named list of prediction vectors, aligned by position to
  \code{y_true}. Row names are not used for alignment.}
  \item{y_true}{Vector of observed validation outcomes.}
}
\details{
No pooling, metacell construction, splitting, normalization, or automatic refitting
is performed. Select candidates using validation data and reserve independent
test data for final evaluation. Features are aligned by name during fitting.
Exact score ties select the first candidate in input order. Scores are ranked
with competition ranks; failed candidates have missing scores and ranks.
For classification supply a classification fitting function and a predictor
returning labels, then use \code{metric = "ACCURACY"}.
}
\value{An \code{asp_selection} object with \code{selected_resolution}, \code{score},
\code{scores} (columns resolution, score, status, error, rank), \code{metric},
\code{greater_is_better}, \code{model}, \code{predictions}, \code{feature_names},
\code{task_scores}, and \code{predict_func}. The last two are respectively
\code{NULL} and the prediction callback for these workflows. Without supplied or
fitted models, \code{model} is \code{NULL}. Use \code{predict(result, newdata)}
on feature-only data to reuse the selected model.}
\examples{
cell <- data.frame(x = 0:3, y = 1:4)
fine <- data.frame(x = 0:2, y = c(1, 3, 5))
validation <- data.frame(x = 4:6, y = c(9, 11, 13))
result <- select_resolution(list(cell = cell, fine = fine), validation,
                            metric = "MSE")
print(result)
predict(result, data.frame(x = c(7, 8)))
select_predictions(list(a = c(1, 2, 3), b = c(2, 2, 2)),
                   c(1, 2, 3), metric = "MSE")
}
\seealso{\code{\link{rank_resolutions}}, \code{\link{score_predictions}}}
