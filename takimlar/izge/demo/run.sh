#!/bin/sh
set -eu
umask 077
: "${IZGE_ENV:=$HOME/.venvs/izge-ws24}"
exec "$IZGE_ENV/bin/python" -B "$(dirname "$0")/inference.py" "$@"
