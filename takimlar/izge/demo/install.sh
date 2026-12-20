#!/bin/sh
set -eu
: "${IZGE_ENV:=$HOME/.venvs/izge-ws24}"
python_bin=${PYTHON:-python3}
"$python_bin" -c 'import sys; sys.exit(0 if (3,10) <= sys.version_info[:2] <= (3,12) else "Use PYTHON=python3.11 bash install.sh")'
"$python_bin" -m venv "$IZGE_ENV"
"$IZGE_ENV/bin/python" -m pip install --only-binary=:all: numpy==1.26.4 onnxruntime==1.22.0 opencv-python-headless==4.11.0.86
exec "$IZGE_ENV/bin/python" -B "$(dirname "$0")/test_demo.py"
