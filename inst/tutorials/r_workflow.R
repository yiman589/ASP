# Run after installing ASP: Rscript inst/tutorials/r_workflow.R
library(ASP)
fixture <- function(name) read.csv(system.file("extdata", name, package = "ASP"))
training <- list(cell = fixture("training_cell.csv"), fine = fixture("training_fine.csv"))
validation <- fixture("validation.csv")
test <- fixture("test.csv")

selection <- select_resolution(training, validation, metric = "MSE")
print(selection)
stopifnot(selection$selected_resolution == "fine")
test_predictions <- predict(selection, test[c("x1", "x2")])
cat("Final test MSE:", score_predictions(test$y, test_predictions, "MSE"), "\n")
stopifnot(max(abs(test_predictions - test$y)) < 1e-12)

models <- lapply(training, function(d) lm(y ~ ., data = d))
existing <- evaluate_models(models, validation, metric = "MSE")
stopifnot(existing$selected_resolution == "fine")

pred <- fixture("predictions.csv")
vectors <- as.list(pred[c("cell", "fine", "coarse")])
selected <- select_predictions(vectors, pred$y, metric = "MAE")
stopifnot(selected$selected_resolution == "fine")
maximum_error <- function(truth, prediction) max(abs(truth - prediction))
custom <- select_predictions(vectors, pred$y, maximum_error, greater_is_better = FALSE)
stopifnot(custom$selected_resolution == "fine")

train <- data.frame(x = c(-3, -2, -1, 1, 2, 3), label = c(0, 0, 1, 0, 1, 1))
valid <- data.frame(x = c(-1.5, 1.5), label = c(0, 1))
fit_binary <- function(x, y) glm(y ~ ., data = x, family = binomial())
predict_label <- function(model, x) as.integer(predict(model, newdata = x, type = "response") >= 0.5)
classification <- select_resolution(list(cell = train, coarse = train[c(1, 3, 4, 6), ]),
  valid, response = "label", metric = "ACCURACY", fit_func = fit_binary, predict_func = predict_label)
cat("Classification validation accuracy:", classification$score, "\n")
stopifnot(classification$score == 1)

ranked <- rank_resolutions(fixture("tasks.csv"))
stopifnot(ranked$selected_resolution == "fine")
print(ranked)
cat("R tutorial completed.\n")
