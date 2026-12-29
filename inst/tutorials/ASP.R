# After installing ASP: Rscript inst/tutorials/ASP.R
library(ASP)

# Replace these synthetic tables with your prepared training resolutions.
training_data <- list(
  cell = data.frame(x = 0:3, y = 1:4),
  fine = data.frame(x = 0:2, y = c(1, 3, 5))
)
# The same separate tuning set evaluates every candidate model.
tuning_data <- data.frame(x = 4:6, y = c(9, 11, 13))

result <- ASP(training_data, tuning_data, metric = "MSE")
print(result$selected_resolution)
print(result$scores)

# Only after selection, evaluate the selected model on an untouched test set.
test_data <- data.frame(x = c(7, 8), y = c(15, 17))
predictions <- predict(result$model, newdata = test_data["x"])
cat("Test MSE:", mean((predictions - test_data$y)^2), "\n")

stopifnot(result$selected_resolution == "fine", result$score < 1e-12,
          max(abs(predictions - test_data$y)) < 1e-12)
