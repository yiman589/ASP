# Developing ASP

The root is an R package. The independent Python distribution is in `python/`,
with importable code in `python/src/asp/`. Keep selection semantics, metrics,
validation rules, and shared fixtures synchronized. Native model fits can differ;
identical prediction/task inputs must yield equivalent scores and decisions.

## Local checks

From the repository root:

```bash
python -m pip install -e './python[dev]'
python -m unittest discover -s python/tests -v
python inst/tutorials/python_workflow.py
python -m build python
python -m twine check python/dist/*

R CMD build .
R CMD check --no-manual ASP_0.1.0.tar.gz
R CMD INSTALL ASP_0.1.0.tar.gz
Rscript inst/tutorials/r_workflow.R
python scripts/check_parity.py
```

Parity checks require both packages installed and `Rscript` on PATH (or set
`RSCRIPT` to its path). They compare metrics, linear predictions, winners, task
ranks, ties, and failure behavior on shared fixtures. Python uses `unittest`,
R uses base-R tests run by `R CMD check`. Optional torch tests skip if torch is
absent; a separate CI job installs torch and runs them.

Public R help is hand-maintained in `man/*.Rd`; roxygen regeneration is not
required and would replace these manuals from incomplete source comments.
Keep versions synchronized in DESCRIPTION, pyproject.toml, Python `__init__.py`,
CITATION.cff, and release notes. Add meaningful shared fixtures for scoring/ranking
changes, including invalid inputs. Use small synthetic data rather than private
datasets or model weights. Bug reports should include a minimal reproducible
example, package version, and expected versus observed behavior.

Packaging references: [Python Packaging User Guide](https://packaging.python.org/en/latest/tutorials/packaging-projects/)
and [Writing R Extensions](https://cran.r-project.org/doc/manuals/r-release/R-exts.html).
