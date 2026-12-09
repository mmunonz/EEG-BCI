#!/bin/zsh
cd "${0:A:h}"
export JUPYTER_CONFIG_DIR="$PWD/.config/jupyter"
export JUPYTER_DATA_DIR="$PWD/.config/jupyter-data"
export JUPYTER_RUNTIME_DIR="$PWD/.config/jupyter-runtime"
export MNE_DATA="$PWD/data"
export MNE_DATASETS_BNCI_PATH="$PWD/data"
export MPLCONFIGDIR="$PWD/.config/matplotlib"
exec .venv/bin/python -m jupyterlab --notebook-dir="$PWD" --ServerApp.ip=127.0.0.1
