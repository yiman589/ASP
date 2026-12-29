\name{ASP}
\alias{ASP}
\title{Select a Sample Pooling Resolution Using a Tuning Set}
\description{Fit a model on each prepared training dataset, evaluate the models
on the same separate tuning (validation) set, and return the best resolution
and its fitted model.}
\usage{
ASP(training_data, tuning_data, response = "y", metric = "PCC",
    fit_func = NULL, predict_func = NULL, greater_is_better = NULL)
}
\arguments{
  \item{training_data}{Named list of training data frames, one per resolution.
  Row counts may differ. All datasets must share numeric feature names and an
  outcome column. Missing and non-finite values are rejected.}
  \item{tuning_data}{A separate data frame with the same columns, used only for
  evaluating candidate models and selecting the resolution.}
  \item{response}{Name of the outcome column, default \code{"y"}.}
  \item{metric}{\code{"PCC"} (Pearson, maximize), \code{"SCC"} (Spearman,
  maximize), \code{"MSE"} (minimize), or a function of truth and predictions
  returning one finite numeric score. Names are case-insensitive.}
  \item{fit_func}{Optional \code{function(x, y)} returning a fresh fitted model.
  The default fits linear regression with an intercept using \code{stats::lm}.}
  \item{predict_func}{Optional \code{function(model, x)} returning one numeric
  prediction per row. Defaults to \code{stats::predict(model, newdata = x)}.}
  \item{greater_is_better}{Logical direction required for custom metrics.
  Directions for built-in metrics cannot be overridden.}
}
\value{A list containing \code{selected_resolution}, \code{score} (the selected
model's tuning score), \code{model}, and \code{scores} (a data frame of resolution
names and tuning scores, sorted best first). Use \code{predict(result$model,
newdata)} or your custom prediction function to reuse the model.}
\details{Exact ties select the first input resolution. Correlations require at
least two observations and nonconstant vectors; Spearman uses average ranks for
ties. Failed fits and undefined scores raise errors. ASP does not construct
pseudobulk profiles or metacells, split data, or refit on the tuning set. Keep
an independent test set to assess the selected model after selection.}
\examples{
training <- list(cell = data.frame(x = 0:3, y = 1:4),
                 fine = data.frame(x = 0:2, y = c(1, 3, 5)))
tuning <- data.frame(x = 4:6, y = c(9, 11, 13))
result <- ASP(training, tuning, metric = "MSE")
result$selected_resolution
result$scores
predict(result$model, newdata = data.frame(x = c(7, 8)))
}
