#!/usr/bin/env bash
set -euo pipefail
root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
target=${1:?Usage: build.sh /path/to/copied-project}
exec "${CXX:-g++}" -std=c++17 -O3 -DNDEBUG -fPIC -shared -ffp-contract=off -fno-fast-math -Wall -Wextra -Werror "$root/geom_fast.cpp" -o "$target/geom_fast.so"
