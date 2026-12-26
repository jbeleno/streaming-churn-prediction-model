#!/bin/sh
# Everything that must pass before publishing, on the oldest and the newest Python supported.
set -e
cd "$(dirname "$0")"
for python in 3.12 3.14; do
  echo "== Python $python"
  uv run --locked --isolated --python "$python" sh -c '
    ruff check . && ruff format --check . && mypy && pytest -q --cov --cov-fail-under=90'
done
echo "All good"
