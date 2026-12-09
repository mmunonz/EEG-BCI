#!/bin/zsh
set -e
cd "$(dirname "$0")"
mkdir -p logs
echo "Running the full project. Earlier results will be kept."
.venv/bin/python run_project.py
echo "Finished. Open Start BCI Lab.command to inspect your results."
read "?Press Return to close."
