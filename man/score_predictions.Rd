\name{score_predictions}
\alias{score_predictions}
\title{Score Aligned Prediction Vectors}
\description{Compute a built-in or custom scalar metric on aligned truth and
predictions. Non-finite and mathematically undefined scores are errors.}
\usage{score_predictions(y_true, y_pred, metric = "PCC", greater_is_better = NULL)}
\arguments{
  \item{y_true}{Nonempty vector of known outcomes.}
  \item{y_pred}{Vector of predictions of the same length, in the same order.}
  \item{metric}{Case-insensitive PCC, SCC, MSE, RMSE, MAE, R2, ACCURACY, or a
  function accepting \code{(truth, prediction)} and returning one finite number.}
  \item{greater_is_better}{Logical direction, required for custom metrics.
  Must agree with the intrinsic direction for built-in metrics if supplied.}
}
\details{
PCC and SCC are Pearson and Spearman correlations. Spearman uses average ranks
for ties. MSE, RMSE, and MAE are mean squared, root mean squared, and mean absolute
errors and are minimized. R2 is one minus residual sum of squares divided by the
centered sum of squares of truth; it may be negative. ACCURACY is the fraction
of equal class labels. Correlations, R2, and accuracy are maximized.
Correlations require two observations and nonconstant vectors. R2 requires two
observations and nonconstant truth. Missing values are never dropped. Regression
metrics require finite numeric vectors. ACCURACY expects labels, not probabilities;
use the same label type for truth and predictions.
}
\value{One finite numeric score.}
\examples{
score_predictions(c(1, 2, 3), c(1, 2, 4), "MSE")
score_predictions(c("A", "B"), c("A", "A"), "ACCURACY")
score_predictions(1:3, c(1, 2, 4), function(y, p) max(abs(y - p)),
                  greater_is_better = FALSE)
}
