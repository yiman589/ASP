# Validation design

1. Define the task, candidates, metric, and task weights before inspecting scores.
2. Split independent biological units into training, validation, and final test
   sets. Cells from the same donor/specimen usually are not independent subjects;
   group splits accordingly.
3. Construct candidate training resolutions using only training units. Never
   put held-out cells/subjects into training pseudobulks. ASP expects these
   prepared datasets from the user.
4. Fit preprocessing and models on training data. Compare candidates on the same
   validation observations, features, expression scales, and task definitions.
5. Select using validation scores; preserve the full table, split identifiers,
   resolution definitions, preprocessing, and seeds.
6. Evaluate the selected model once on untouched test data. Report this separately
   from the score used for selection.

The winning validation score is not an uncertainty estimate or significance test.
Searching more resolutions, hyperparameters, or objectives can increase selection
optimism. Small differences may not persist across seeds/subjects. Nested
validation can assess the complete procedure: select inside each outer training
split, then assess the selected configuration on its outer held-out set.

ASP does not split, cross-validate, pool, normalize, impute, encode categories,
or automatically refit. You control these choices. Paired validation fold scores
can be supplied to `rank_resolutions`, with one task per fold. This selects a
configuration, not a fold-trained model. Refit explicitly if appropriate while
preserving untouched outer test data.

For perturbation tasks, fix the gene panel, baseline, expression scale, and delta
definition across models. Genes in a perturbation vector are not independent
biological replicates. An external benchmark used to choose a checkpoint becomes
selection/validation data and cannot simultaneously be reported as untouched
final test performance.
