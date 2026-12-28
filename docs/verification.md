# Verification for version 0.1.0

Verified locally on 28 December 2026, on Linux, from the repository files.

| Check | Result |
| --- | --- |
| R source archive build and installation | Passed |
| `R CMD check --no-manual` | **Status: OK**, including help, examples, and tests |
| Python `unittest` suite | **13 tests passed**, including optional PyTorch tests |
| Executable R tutorial | Passed |
| Executable Python tutorial | Passed |
| R/Python parity script | Passed for metrics, fitted predictions, winners, task ranks, ties, failures |
| Python wheel build and installation | Passed; installed-wheel tutorial passed |
| Python source archive build and installation | Passed with the declared build backend |
| Core import/scoring with torch imports blocked | Passed |
| Source syntax, local documentation links, workflow structure | Passed |
| Archive contents and Python license metadata | Checked |

Environment: R 4.3.2, Python 3.10.17, NumPy 1.26.4, pandas 2.2.3,
scikit-learn 1.5.2, PyTorch 2.1.0+cu121, setuptools 80.1.0.

The wheel was installed into an isolated virtual environment that reused the
existing scientific dependencies. Source archive installation used the existing
setuptools 80.1.0 backend without network downloads. When building without pip's
normal isolation, ensure setuptools >=77 is installed, as declared in
`python/pyproject.toml`; older backends cannot parse the current license metadata.

The R check did not build a PDF manual. Remote package-index lookups were
unavailable in the sandbox; the package uses only installed base R and `stats`
and the check finished with Status: OK. Local checks do not establish biological
validity or generalization of any chosen resolution.

GitHub Actions is configured for Linux, macOS, and Windows, plus Python 3.9/3.12
and optional torch. Those remote jobs have not run until this repository is pushed.
No GitHub repository, CRAN submission, or PyPI release was created.

Local release files are in `dist/` (ignored by Git): R source package, Python
wheel/source archive, and a source-only repository ZIP. The R check log is under
`dist/ASP.Rcheck/00check.log`. Rebuild artifacts and rerun checks after source changes.
