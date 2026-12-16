# Contributing

Bug reports, questions and pull requests are welcome; please open an issue or email jacobperez544@gmail.com.

```bash
pip install -e ".[dev]"
pytest              # includes the check against the original code in legacy/
```

Changes to `src/edjo/detect.py` must keep `tests/test_legacy_equivalence.py` passing under the default parameters,
so the published results stay reproducible. Put behaviour changes behind an `EDJOParams` option instead.

To release: bump `version` in `pyproject.toml` and `CITATION.cff`, update `CHANGELOG.md`, and publish a GitHub
release. The `publish` workflow uploads to PyPI; the conda-forge feedstock picks up the new version automatically.
