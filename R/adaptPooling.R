# Compatibility interface for the original ASP prototype.
adaptPooling <- function(training_data_list, test_data, metric = "PCC", func = stats::lm, ...) {
  .Deprecated("select_resolution")
  if (!is.data.frame(test_data) || ncol(test_data) < 2L) {
    stop("test_data must have a response and at least one feature", call. = FALSE)
  }
  response <- names(test_data)[1]
  extra <- list(...)
  fit <- function(x, y) {
    outcome <- ".asp_outcome"
    while (outcome %in% names(x)) outcome <- paste0(outcome, "_")
    data <- x
    data[[outcome]] <- y
    do.call(func, c(list(formula = stats::reformulate(".", response = outcome), data = data), extra))
  }
  select_resolution(training_data_list, test_data, response, metric, fit_func = fit)
}
