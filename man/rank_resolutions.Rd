\name{rank_resolutions}
\alias{rank_resolutions}
\title{Select a Resolution Across Paired Evaluation Tasks}
\description{Minimize a weighted mean of within-task ranks across a complete
table of resolution-by-task evaluation scores. No model fitting occurs.}
\usage{rank_resolutions(evaluations, models = NULL, predict_func = .asp_predict)}
\arguments{
  \item{evaluations}{Data frame with character columns \code{resolution} and
  \code{task}, finite numeric \code{score}, logical \code{greater_is_better},
  and optionally positive numeric \code{weight} (default 1).}
  \item{models}{Optional named list of existing models matching all resolutions.}
  \item{predict_func}{Prediction callback for a supplied model; defaults to
  \code{stats::predict(model, newdata = x)}.}
}
\details{
Every resolution must have exactly one finite score on every task. Weights and
directions must be constant within a task. The best score gets rank 1 and tied
scores receive average ranks. Aggregate scores are weighted mean task ranks;
the lowest wins. Exact aggregate ties select the resolution appearing first.
Ranks discard effect sizes; also examine the original scores. Use validation
tasks or folds, not a final test set, for selection.
}
\value{An \code{asp_selection} object as described in
\code{\link{select_resolution}}, with \code{metric = "weighted_mean_rank"},
\code{greater_is_better = FALSE}, and \code{task_scores} containing the input
table with \code{weight} and \code{task_rank}. Predictions and feature names are
\code{NULL}. The model is \code{NULL} unless models were supplied.}
\examples{
tasks <- data.frame(resolution = c("cell", "fine", "cell", "fine"),
                    task = c("correlation", "correlation", "loss", "loss"),
                    score = c(0.5, 0.8, 3, 1),
                    greater_is_better = c(TRUE, TRUE, FALSE, FALSE))
rank_resolutions(tasks)
}
