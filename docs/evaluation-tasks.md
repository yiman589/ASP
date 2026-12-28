# Multiple tasks and existing checkpoints

Use `rank_resolutions` when each resolution has already been evaluated on a common
collection of tasks: validation datasets, perturbations, or held-out folds. Every
resolution must have a finite score on every task; resolve missing/failed
evaluations before ranking.

| resolution | task | score | greater_is_better | weight |
| --- | --- | ---: | --- | ---: |
| cell | expression | 0.6 | TRUE | 2 |
| fine | expression | 0.8 | TRUE | 2 |
| coarse | expression | 0.8 | TRUE | 2 |
| cell | response | 1 | FALSE | 1 |
| fine | response | 2 | FALSE | 1 |
| coarse | response | 4 | FALSE | 1 |

The first task might use correlation and the second MSE. Specify directions and
weights before inspecting the winner. ASP ranks within each task, with average
ranks for ties, and minimizes weighted mean rank. Here `fine` wins with `5/3`,
followed by `coarse` with `2` and `cell` with `7/3`.

```python
import pandas as pd
from asp import rank_resolutions
tasks = pd.read_csv("inst/extdata/tasks.csv")
result = rank_resolutions(tasks)
print(result.scores)
print(result.task_scores)
```

```r
library(ASP)
tasks <- read.csv(system.file("extdata", "tasks.csv", package = "ASP"))
result <- rank_resolutions(tasks)
result$scores
result$task_scores
```

Ranks accommodate different scales but discard score magnitudes. If your objective
is mean correlation or loss across observations, compute that explicitly and
provide one aggregate-score task per resolution. Do not interpret weighted rank
as a correlation, loss, p-value, or uncertainty estimate.

## Existing foundation-model checkpoints

ASP does not download or initialize specific foundation models. Use their native
tools to load models and generate aligned validation predictions. Then choose:

1. `evaluate_models`: provide loaded models and a prediction callback accepting
   numeric validation features.
2. `select_predictions`: supply an aligned scalar vector for each resolution.
   For a single perturbation, this could be an aligned vector of predicted gene
   deltas, scored against observed deltas with PCC.
3. `rank_resolutions`: supply one scalar task score per resolution/perturbation,
   such as Pearson delta. This is convenient for large checkpoint collections.

No model checkpoints are bundled. Resolution labels such as `cell` and `try3`
are identifiers. If model family also varies, use unique names such as
`family_a/try3` and retain metadata for family, resolution, seed, and checkpoint.

An optional named `models` mapping/list retains the winning loaded model.
Otherwise use `selected_resolution` to look up a checkpoint in your own manifest.
A model cannot be reconstructed from scores alone.

## Paired validation folds

Generate predictions for all candidates on the same held-out folds, fitting only
on each fold's training units. Use one task identifier per fold and identical fold
weights across candidates. `rank_resolutions` selects a resolution, not a single
fold-trained model. Refit the chosen configuration explicitly if needed, then
evaluate on an untouched outer test set. Fold scores used for selection do not
give an unbiased estimate of the whole selection procedure.
