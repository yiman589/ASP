# ASP: Adaptive Sample Pooling for Python

Select a prepared sample pooling resolution by downstream validation performance.
Fit a model per resolution, evaluate existing models/predictions, or combine task
scores with weighted ranks. Returns a reusable selected model and an audit table.
ASP does not create pseudobulk profiles or metacells.

```bash
python -m pip install "git+https://github.com/yiman589/ASP.git#subdirectory=python"
```

From a local checkout: `python -m pip install ./python`. The GitHub command works
after the repository is published; there is no PyPI release yet. Requires Python
>=3.9, NumPy, pandas, and scikit-learn.

```python
import pandas as pd
from asp import select_resolution

training = {
    "cell": pd.DataFrame({"x": [0, 1, 2], "y": [1, 2, 3]}),
    "fine": pd.DataFrame({"x": [0, 1, 2], "y": [1, 3, 5]}),
}
validation = pd.DataFrame({"x": [3, 4], "y": [7, 9]})
result = select_resolution(training, validation, metric="MSE")
print(result.selected_resolution)
print(result.scores)
print(result.predict(pd.DataFrame({"x": [5]})))
```

Use validation data for selection and untouched test data for final assessment.
The [repository](https://github.com/yiman589/ASP) provides matching R functionality,
[tutorials](https://github.com/yiman589/ASP/tree/main/docs), API documentation, and
tests. Author: Yi Man (yman4@jhu.edu). MIT license.
