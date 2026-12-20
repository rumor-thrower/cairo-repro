# Python project template

Starter for Python projects with ruff and pre-commit.

## Setup

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements-dev.txt
pre-commit install
```

After this, `git commit` runs ruff (lint and format) and basic file checks.
Run them on the whole repo with `pre-commit run --all-files`.

To enable mypy, uncomment the local hook block in `.pre-commit-config.yaml`
and add `[tool.mypy]` settings to `pyproject.toml`.
