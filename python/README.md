# ASP: Adaptive Sample Pooling

`ASP` fits a model at each prepared sample pooling resolution, evaluates it on a
separate tuning (validation) set, and selects the best resolution and fitted model.

```bash
python -m pip install "git+https://github.com/yiman589/ASP.git#subdirectory=python"
```

From a checkout: `python -m pip install ./python`.

```python
import pandas as pd
from asp import ASP

training_data = {
    "cell": pd.DataFrame({"x": [0, 1, 2], "y": [1, 2, 3]}),
    "fine": pd.DataFrame({"x": [0, 1, 2], "y": [1, 3, 5]}),
}
tuning_data = pd.DataFrame({"x": [3, 4], "y": [7, 9]})
result = ASP(training_data, tuning_data, metric="MSE")
print(result["selected_resolution"])
print(result["scores"])
result["model"].predict(pd.DataFrame({"x": [5]}))
```

The default model is linear regression. Metrics are PCC (default), SCC, and MSE;
custom fitting, prediction, and metric functions are also supported. The tuning
set is never used for fitting; keep separate test data for final assessment.
ASP does not construct pseudobulk profiles or metacells.

See the [repository](https://github.com/yiman589/ASP) for the matching R package
and tutorials. Requires Python >=3.9, NumPy, pandas, and scikit-learn.
Author: Yi Man (yman4@jhu.edu). MIT license.
