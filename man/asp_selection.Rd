\name{asp_selection}
\alias{asp_selection}
\alias{predict.asp_selection}
\alias{print.asp_selection}
\title{Use and Inspect a Selected ASP Model}
\description{Print the validation audit table or make new predictions with a selected model.}
\usage{
\method{predict}{asp_selection}(object, newdata, ...)
\method{print}{asp_selection}(x, ...)
}
\arguments{
  \item{object, x}{An \code{asp_selection} object.}
  \item{newdata}{Feature-only numeric data frame. Column names must match stored
  training/evaluation features when available; columns are reordered by name.
  Do not include response or sample identifier columns as extra features.}
  \item{...}{Reserved for S3 compatibility; currently unused.}
}
\value{\code{predict} returns one prediction per observation. \code{print}
invisibly returns the selection object.}
\details{Prediction fails if no model was supplied or fitted. Prediction-only
and task-ranking results do not store feature names; the model or callback is
responsible for its input schema.}
