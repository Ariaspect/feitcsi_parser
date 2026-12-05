#!/bin/bash
# Builds the compiler / flag variants the benchmark compares into build/bench/ (native/README.md "Benchmarks"):
#   gcc-O2, gcc-O3, gcc-O3-lto, gcc-O3-pgo          x86-64 baseline (portable)
#   gcc-native, gcc-native-lto-pgo                   -march=native (this CPU)
#   clang-O3, clang-native                           clang 18 through zig cc (the toolchain of the aarch64 build)
# PGO trains on 5 one-minute captures and 20 Day 1 windows (CAP: the captures folder, default ../captures).
set -euo pipefail
cd "$(dirname "$0")/.."
make build/model_data.inc >/dev/null
CAP=${CAP:-../captures}
OUT=build/bench
mkdir -p $OUT
SRC="src/capture.cpp src/gate.cpp src/series.cpp src/model.cpp src/fft.cpp src/eigen.cpp src/pool.cpp src/main.cpp"
COMMON="-std=c++20 -O3 -DNDEBUG -ffp-contract=off -fno-math-errno -Ibuild -Isrc"
NATIVE="-march=native -mtune=native -mprefer-vector-width=512"
ZIG=${ZIG:-uv run --no-project --with ziglang==0.13.0 python -m ziglang}

train() {   # run a PGO-instrumented binary on the training windows
  for s in 20261013_030844 20261009_112535 20261021_142736 20261022_115821 20261023_115348; do
    "$1" --fold env1 "$CAP/$s.bin" >/dev/null
  done
  "$1" --fold scnC --t0 "$(seq -s, 0 450 8550)" "$CAP/20261023_132301.bin" >/dev/null
}
pgo() {     # name, flags (both phases link the same output name, which the profile files are named after)
  local d=$OUT/pgo-$1
  rm -rf "$d" && mkdir -p "$d"
  g++ ${COMMON} $2 -fprofile-generate -fprofile-dir="$d" $SRC -o "$d/prog" -pthread
  train "$d/prog"
  g++ ${COMMON} $2 -fprofile-use -fprofile-dir="$d" -Werror=missing-profile $SRC -o "$d/prog" -pthread
  cp "$d/prog" $OUT/$1
}

g++ ${COMMON/-O3/-O2} -march=x86-64 $SRC -o $OUT/gcc-O2 -pthread
g++ ${COMMON} -march=x86-64 $SRC -o $OUT/gcc-O3 -pthread
g++ ${COMMON} -march=x86-64 -flto=auto $SRC -o $OUT/gcc-O3-lto -pthread
pgo gcc-O3-pgo "-march=x86-64"
g++ ${COMMON} $NATIVE $SRC -o $OUT/gcc-native -pthread
pgo gcc-native-lto-pgo "$NATIVE -flto=auto"
$ZIG c++ -target x86_64-linux-gnu ${COMMON} -mcpu=x86_64 $SRC -o $OUT/clang-O3
$ZIG c++ -target x86_64-linux-gnu ${COMMON} -mcpu=native $SRC -o $OUT/clang-native
ls -la $OUT | grep -v pgo-
