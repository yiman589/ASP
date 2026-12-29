.asp_data <- function(data, response, features = NULL) {
  if (!is.data.frame(data) || !nrow(data) || ncol(data) < 2L)
    stop("each dataset must be a nonempty data frame with a response and features")
  if (anyNA(names(data)) || anyDuplicated(names(data)) || any(!nzchar(trimws(names(data)))))
    stop("column names must be unique nonempty strings")
  if (!response %in% names(data)) stop("missing response column: ", response)
  if (!all(vapply(data, function(x) is.numeric(x) && !is.complex(x) && is.null(dim(x)), logical(1))) ||
      any(!is.finite(as.matrix(data))))
    stop("all columns must contain finite numeric values")
  x <- data[, setdiff(names(data), response), drop = FALSE]
  if (!is.null(features)) {
    if (!setequal(names(x), features)) stop("all datasets must have the same feature names")
    x <- x[, features, drop = FALSE]
  }
  list(x = x, y = as.numeric(data[[response]]))
}

.asp_lm <- function(x, y) {
  outcome <- ".asp_outcome"
  while (outcome %in% names(x)) outcome <- paste0(outcome, "_")
  x[[outcome]] <- y
  stats::lm(stats::reformulate(".", response = outcome), data = x)
}

.asp_score <- function(truth, prediction, metric) {
  if (!is.numeric(prediction) || is.complex(prediction) || !is.null(dim(prediction)) ||
      length(prediction) != length(truth) || any(!is.finite(prediction)))
    stop("the model must return one finite numeric prediction per tuning observation")
  prediction <- as.numeric(prediction)
  if (is.function(metric)) {
    value <- metric(truth, prediction)
  } else if (metric == "MSE") {
    value <- mean((truth - prediction)^2)
  } else {
    if (length(truth) < 2L || diff(range(truth)) == 0 || diff(range(prediction)) == 0)
      stop("correlation is undefined for constant vectors or fewer than two observations")
    value <- stats::cor(truth, prediction, method = if (metric == "SCC") "spearman" else "pearson")
  }
  if (!is.numeric(value) || is.complex(value) || length(value) != 1L || !is.finite(value))
    stop("the metric must return one finite numeric score")
  unname(as.numeric(value))
}

# Fit candidates on training data and choose using the same separate tuning set.
ASP <- function(training_data, tuning_data, response = "y", metric = "PCC",
                fit_func = NULL, predict_func = NULL, greater_is_better = NULL) {
  resolutions <- names(training_data)
  if (!is.list(training_data) || !length(training_data) || is.null(resolutions) ||
      anyNA(resolutions) || anyDuplicated(resolutions) || any(!nzchar(trimws(resolutions))))
    stop("training_data must be a nonempty list with unique resolution names", call. = FALSE)
  if (!is.character(response) || length(response) != 1L || is.na(response) || !nzchar(trimws(response)))
    stop("response must name an outcome column", call. = FALSE)
  if (is.function(metric)) {
    if (!is.logical(greater_is_better) || length(greater_is_better) != 1L || is.na(greater_is_better))
      stop("custom metrics require greater_is_better = TRUE or FALSE", call. = FALSE)
    maximize <- greater_is_better
  } else {
    if (!is.character(metric) || length(metric) != 1L || is.na(metric) ||
        !toupper(metric) %in% c("PCC", "SCC", "MSE"))
      stop("metric must be PCC, SCC, MSE, or a function", call. = FALSE)
    metric <- toupper(metric)
    maximize <- metric != "MSE"
    if (!is.null(greater_is_better) && !identical(greater_is_better, maximize))
      stop("greater_is_better conflicts with the built-in metric", call. = FALSE)
  }
  if (is.null(fit_func)) fit_func <- .asp_lm
  if (is.null(predict_func)) predict_func <- function(model, x) stats::predict(model, newdata = x)
  if (!is.function(fit_func) || !is.function(predict_func))
    stop("fit_func and predict_func must be functions", call. = FALSE)

  tuning <- .asp_data(tuning_data, response)
  scores <- data.frame(resolution = resolutions, score = NA_real_)
  best <- NULL
  for (i in seq_along(training_data)) {
    current <- tryCatch({
      data <- .asp_data(training_data[[i]], response, names(tuning$x))
      model <- fit_func(data$x, data$y)
      score <- .asp_score(tuning$y, predict_func(model, tuning$x), metric)
      list(model = model, score = score)
    }, error = function(e) stop("resolution '", resolutions[i], "': ", conditionMessage(e), call. = FALSE))
    scores$score[i] <- current$score
    better <- is.null(best) || if (maximize) current$score > best$score else current$score < best$score
    if (better) best <- list(selected_resolution = resolutions[i], score = current$score, model = current$model)
  }
  scores <- scores[order(if (maximize) -scores$score else scores$score, seq_len(nrow(scores))), , drop = FALSE]
  rownames(scores) <- NULL
  best$scores <- scores
  best
}
