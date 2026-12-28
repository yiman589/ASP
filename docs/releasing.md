# Publishing ASP to GitHub

The files target `https://github.com/yiman589/ASP`. R installs from the repository
root; Python installs from `python/`. GitHub distribution does not require CRAN
or PyPI publication.

## First publication

Run the checks in [CONTRIBUTING.md](../CONTRIBUTING.md), then inspect the files to
commit. Create an empty `ASP` repository under `yiman589` on GitHub, without a
separate generated README or license. From this folder:

```bash
git init -b main
git add .
git status
git commit -m "Initial ASP R and Python packages"
git remote add origin https://github.com/yiman589/ASP.git
git push -u origin main
```

These are publication instructions; no remote is created or pushed automatically.
If an `ASP` repository already exists, inspect it and merge deliberately or choose
a different name. Do not overwrite an existing remote. Update metadata URLs,
installation commands, and citation metadata if the repository name changes.

GitHub Actions runs Python tests, R checks, tutorials, and cross-language parity
on pushes and pull requests. Wait for them to pass before announcing a release.
CI does not automatically upload to package registries.

## Release downloads

```bash
python -m build python
R CMD build .
git tag v0.1.0
git push origin v0.1.0
```

Create a GitHub release for the tag. Attach the Python wheel/source archive from
`python/dist/` and `ASP_0.1.0.tar.gz` for R. A downloaded wheel installs with
`python -m pip install path/to/file.whl`. The R archive installs with
`install.packages("ASP_0.1.0.tar.gz", repos=NULL, type="source")`.

Pinned GitHub installs:

```bash
python -m pip install "git+https://github.com/yiman589/ASP.git@v0.1.0#subdirectory=python"
```

```r
remotes::install_github("yiman589/ASP@v0.1.0")
```

The local `dist/` directory may contain verified release artifacts and logs; it
is excluded from version control. Rebuild artifacts after changing source code.

## Future registry submissions

This repository targets GitHub installation. Before CRAN/PyPI submission, check
name availability (`ASP`, `asp-pooling`), current registry requirements, and
distribution metadata. Neither package name is claimed to be reserved or already
published. Verify with the current registry tooling before uploading.
