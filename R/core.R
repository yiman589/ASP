.asp_named <- function(values, label) {
  n <- names(values)
  if (!is.list(values) || !length(values) || is.null(n) ||
      anyNA(n) || any(!nzchar(trimws(n))) || anyDuplicated(n)) {
    stop(label, " must be a nonempty list with unique resolution names", call. = FALSE)
  }
}

.asp_vector <- function(values, label, numeric = FALSE) {
  if (!is.atomic(values) || !is.null(dim(values)) || !length(values) || anyNA(values) || is.complex(values)) {
    stop(label, " must be a nonempty vector without missing or complex values", call. = FALSE)
  }
  if (numeric && (!is.numeric(values) || is.complex(values))) {
    stop(label, " must contain real numeric values", call. = FALSE)
  }
  if (is.numeric(values) && any(!is.finite(values))) {
    stop(label, " contains non-finite values", call. = FALSE)
  }
  values
}

.asp_metric <- function(metric, greater_is_better) {
  directions <- c(PCC = TRUE, SCC = TRUE, MSE = FALSE, RMSE = FALSE,
                  MAE = FALSE, R2 = TRUE, ACCURACY = TRUE)
  if (is.function(metric)) {
    if (!is.logical(greater_is_better) || length(greater_is_better) != 1L || is.na(greater_is_better)) {
      stop("custom metrics require greater_is_better = TRUE or FALSE", call. = FALSE)
    }
    return(list(metric = metric, direction = greater_is_better, name = "custom"))
  }
  if (!is.character(metric) || length(metric) != 1L || is.na(metric) ||
      !toupper(metric) %in% names(directions)) {
    stop("metric must be PCC, SCC, MSE, RMSE, MAE, R2, ACCURACY, or a function", call. = FALSE)
  }
  metric <- toupper(metric)
  direction <- unname(directions[metric])
  if (!is.null(greater_is_better) && !identical(greater_is_better, direction)) {
    stop("greater_is_better conflicts with the built-in metric", call. = FALSE)
  }
  list(metric = metric, direction = direction, name = metric)
}

#' Score aligned truth and prediction vectors
#' @export
score_predictions <- function(y_true, y_pred, metric = "PCC", greater_is_better = NULL) {
  spec <- .asp_metric(metric, greater_is_better)
  metric <- spec$metric
  numeric <- !is.function(metric) && metric != "ACCURACY"
  truth <- .asp_vector(y_true, "y_true", numeric)
  pred <- .asp_vector(y_pred, "y_pred", numeric)
  if (length(truth) != length(pred)) stop("truth and predictions must have the same length", call. = FALSE)
  if (is.function(metric)) {
    value <- metric(truth, pred)
  } else if (metric == "ACCURACY") {
    value <- mean(as.character(truth) == as.character(pred))
  } else if (metric %in% c("PCC", "SCC")) {
    if (length(truth) < 2L || diff(range(truth)) == 0 || diff(range(pred)) == 0) {
      stop("correlation is undefined for fewer than two values or constant vectors", call. = FALSE)
    }
    value <- stats::cor(truth, pred, method = if (metric == "SCC") "spearman" else "pearson")
  } else if (metric == "R2") {
    denominator <- sum((truth - mean(truth))^2)
    if (length(truth) < 2L || denominator == 0) {
      stop("R2 is undefined for fewer than two values or constant truth", call. = FALSE)
    }
    value <- 1 - sum((truth - pred)^2) / denominator
  } else if (metric == "MAE") {
    value <- mean(abs(truth - pred))
  } else {
    value <- mean((truth - pred)^2)
    if (metric == "RMSE") value <- sqrt(value)
  }
  if (!is.numeric(value) || is.complex(value) || length(value) != 1L || !is.finite(value)) {
    stop("metric must return one finite numeric score", call. = FALSE)
  }
  unname(as.numeric(value))
}

.asp_features <- function(data, feature_names = NULL) {
  if (!is.data.frame(data) || !nrow(data) || !ncol(data)) {
    stop("features must be a nonempty data.frame", call. = FALSE)
  }
  n <- names(data)
  if (anyNA(n) || any(!nzchar(trimws(n))) || anyDuplicated(n)) {
    stop("feature names must be unique nonempty strings", call. = FALSE)
  }
  if (!is.null(feature_names)) {
    if (!setequal(n, feature_names)) stop("feature columns must match the training features exactly", call. = FALSE)
    data <- data[, feature_names, drop = FALSE]
  }
  for (name in names(data)) .asp_vector(data[[name]], paste("feature", name), TRUE)
  data
}

.asp_dataset <- function(data, response, feature_names = NULL) {
  if (!is.character(response) || length(response) != 1L || is.na(response) || !nzchar(trimws(response)) ||
      !is.data.frame(data) || anyDuplicated(names(data)) || !response %in% names(data)) {
    stop("data must be a data.frame with a unique response column", call. = FALSE)
  }
  x <- .asp_features(data[, setdiff(names(data), response), drop = FALSE], feature_names)
  y <- .asp_vector(data[[response]], "response")
  list(x = x, y = y)
}

.asp_predict <- function(model, x) stats::predict(model, newdata = x)

.asp_fit <- function(x, y) {
  .asp_vector(y, "response", TRUE)
  outcome <- ".asp_outcome"
  while (outcome %in% names(x)) outcome <- paste0(outcome, "_")
  x[[outcome]] <- y
  stats::lm(stats::reformulate(".", response = outcome), data = x)
}

.asp_result <- function(name, score, scores, metric, direction, model = NULL,
                        predictions = NULL, feature_names = NULL, task_scores = NULL,
                        predict_func = .asp_predict) {
  structure(list(selected_resolution = name, score = score, scores = scores,
                 metric = metric, greater_is_better = direction, model = model,
                 predictions = predictions, feature_names = feature_names,
                 task_scores = task_scores, predict_func = predict_func),
            class = "asp_selection")
}

.asp_evaluate <- function(candidates, evaluate, truth, metric, greater_is_better,
                          errors, feature_names = NULL, predict_func = .asp_predict) {
  .asp_named(candidates, "candidates")
  spec <- .asp_metric(metric, greater_is_better)
  truth <- .asp_vector(truth, "y_true", !is.function(spec$metric) && spec$metric != "ACCURACY")
  if (length(errors) != 1L || is.na(errors) || !errors %in% c("raise", "record")) {
    stop("errors must be 'raise' or 'record'", call. = FALSE)
  }
  rows <- vector("list", length(candidates))
  best <- NULL
  for (i in seq_along(candidates)) {
    name <- names(candidates)[i]
    outcome <- tryCatch({
      evaluated <- evaluate(candidates[[i]])
      pred <- .asp_vector(evaluated$pred, "predictions")
      value <- score_predictions(truth, pred, spec$metric, spec$direction)
      list(model = evaluated$model, pred = pred, score = value)
    }, error = function(e) e)
    if (inherits(outcome, "error")) {
      message <- conditionMessage(outcome)
      if (errors == "raise") stop("candidate '", name, "' failed: ", message, call. = FALSE)
      rows[[i]] <- data.frame(resolution = name, score = NA_real_, status = "error", error = message)
    } else {
      rows[[i]] <- data.frame(resolution = name, score = outcome$score, status = "ok", error = "")
      better <- is.null(best) || if (spec$direction) outcome$score > best$score else outcome$score < best$score
      if (better) best <- c(list(name = name), outcome)
    }
  }
  scores <- do.call(rbind, rows)
  if (is.null(best)) {
    stop("no valid candidates; ", paste(paste(scores$resolution, scores$error, sep = ": "), collapse = "; "), call. = FALSE)
  }
  scores$rank <- rank(if (spec$direction) -scores$score else scores$score, ties.method = "min", na.last = "keep")
  scores <- scores[order(scores$rank, seq_len(nrow(scores)), na.last = TRUE), , drop = FALSE]
  rownames(scores) <- NULL
  .asp_result(best$name, best$score, scores, spec$name, spec$direction,
              best$model, best$pred, feature_names, predict_func = predict_func)
}

#' Select a resolution from existing predictions
#' @export
select_predictions <- function(predictions, y_true, metric = "PCC",
                               greater_is_better = NULL, errors = "raise",
                               models = NULL, predict_func = .asp_predict) {
  .asp_named(predictions, "predictions")
  if (!is.null(models)) {
    .asp_named(models, "models")
    if (!setequal(names(models), names(predictions))) stop("models and predictions must have the same resolution names", call. = FALSE)
  }
  candidates <- lapply(names(predictions), function(n) list(model = models[[n]], pred = predictions[[n]]))
  names(candidates) <- names(predictions)
  .asp_evaluate(candidates, identity, y_true, metric, greater_is_better, errors, predict_func = predict_func)
}

#' Evaluate fitted models without retraining
#' @export
evaluate_models <- function(models, validation_data, response = "y", metric = "PCC",
                            predict_func = .asp_predict, greater_is_better = NULL,
                            errors = "raise") {
  data <- .asp_dataset(validation_data, response)
  evaluate <- function(model) list(model = model, pred = predict_func(model, data$x))
  .asp_evaluate(models, evaluate, data$y, metric, greater_is_better, errors,
                names(data$x), predict_func)
}

#' Fit models at prepared resolutions and select by validation performance
#' @export
select_resolution <- function(training_data, validation_data, response = "y", metric = "PCC",
                              fit_func = .asp_fit, predict_func = .asp_predict,
                              greater_is_better = NULL, errors = "raise") {
  .asp_named(training_data, "training_data")
  validation <- .asp_dataset(validation_data, response)
  prepared <- lapply(training_data, .asp_dataset, response = response, feature_names = names(validation$x))
  evaluate <- function(data) {
    model <- fit_func(data$x, data$y)
    list(model = model, pred = predict_func(model, validation$x))
  }
  .asp_evaluate(prepared, evaluate, validation$y, metric, greater_is_better, errors,
                names(validation$x), predict_func)
}

#' Rank resolutions across complete, paired evaluation tasks
#' @export
rank_resolutions <- function(evaluations, models = NULL, predict_func = .asp_predict) {
  required <- c("resolution", "task", "score", "greater_is_better")
  if (!is.data.frame(evaluations) || !nrow(evaluations) || anyDuplicated(names(evaluations)) ||
      !all(required %in% names(evaluations))) {
    stop("evaluations needs resolution, task, score, greater_is_better columns", call. = FALSE)
  }
  table <- evaluations
  for (col in c("resolution", "task")) {
    if (!is.character(table[[col]]) || anyNA(table[[col]]) || any(!nzchar(trimws(table[[col]])))) {
      stop(col, " must contain nonempty strings", call. = FALSE)
    }
  }
  .asp_vector(table$score, "score", TRUE)
  if (anyDuplicated(table[c("resolution", "task")])) stop("duplicate resolution/task pair", call. = FALSE)
  resolutions <- unique(table$resolution)
  tasks <- unique(table$task)
  if (nrow(table) != length(resolutions) * length(tasks)) stop("every resolution must have a score for every task", call. = FALSE)
  if (!"weight" %in% names(table)) table$weight <- 1
  .asp_vector(table$weight, "weight", TRUE)
  if (any(table$weight <= 0)) stop("weights must be positive", call. = FALSE)
  if (!is.logical(table$greater_is_better) || anyNA(table$greater_is_better)) stop("greater_is_better must contain logical values", call. = FALSE)
  table$task_rank <- NA_real_
  for (task in tasks) {
    idx <- which(table$task == task)
    part <- table[idx, , drop = FALSE]
    if (length(unique(part$greater_is_better)) != 1L || length(unique(part$weight)) != 1L) {
      stop("direction and weight must be constant within a task", call. = FALSE)
    }
    table$task_rank[idx] <- rank(if (part$greater_is_better[1]) -part$score else part$score, ties.method = "average")
  }
  values <- vapply(resolutions, function(n) {
    part <- table[table$resolution == n, , drop = FALSE]
    stats::weighted.mean(part$task_rank, part$weight / max(part$weight))
  }, numeric(1))
  scores <- data.frame(resolution = resolutions, score = unname(values), status = "ok", error = "")
  scores$rank <- rank(scores$score, ties.method = "min")
  scores <- scores[order(scores$rank, seq_len(nrow(scores))), , drop = FALSE]
  rownames(scores) <- NULL
  name <- scores$resolution[1]
  model <- NULL
  if (!is.null(models)) {
    .asp_named(models, "models")
    if (!setequal(names(models), resolutions)) stop("models must match all evaluated resolution names", call. = FALSE)
    model <- models[[name]]
  }
  .asp_result(name, scores$score[1], scores, "weighted_mean_rank", FALSE,
              model = model, task_scores = table, predict_func = predict_func)
}

#' Predict with a selected model
#' @export
predict.asp_selection <- function(object, newdata, ...) {
  if (is.null(object$model)) stop("this result has no model; provide models or fit candidates first", call. = FALSE)
  x <- .asp_features(newdata, object$feature_names)
  pred <- .asp_vector(object$predict_func(object$model, x), "predictions")
  if (length(pred) != nrow(x)) stop("model must return one prediction per observation", call. = FALSE)
  pred
}

#' Print an ASP selection
#' @export
print.asp_selection <- function(x, ...) {
  cat("ASP selected resolution:", x$selected_resolution, "\n")
  cat("Validation", x$metric, "=", format(x$score), "\n")
  print(x$scores, row.names = FALSE)
  invisible(x)
}
