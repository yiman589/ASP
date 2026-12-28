\name{adaptPooling}
\alias{adaptPooling}
\title{Compatibility Wrapper for the Original ASP Prototype}
\description{Deprecated first-column response interface.
Use \code{\link{select_resolution}} for new code.}
\usage{adaptPooling(training_data_list, test_data, metric = "PCC", func = stats::lm, ...)}
\arguments{
  \item{training_data_list}{Named list of prepared training data frames.}
  \item{test_data}{Validation data, despite the historical name. Its first column
  identifies the response column in all input tables.}
  \item{metric}{Metric name; see \code{\link{score_predictions}}.}
  \item{func}{Formula-interface fitting function, default \code{stats::lm}.}
  \item{...}{Additional named arguments passed to \code{func}.}
}
\details{Matrix-interface models should use explicit callbacks with
\code{select_resolution}; no automatic interface fallback is performed. Data
used for selection cannot also serve as untouched final test data.}
\value{An \code{asp_selection} object retaining the original
\code{selected_resolution} and \code{score} fields, plus model and diagnostics.}
