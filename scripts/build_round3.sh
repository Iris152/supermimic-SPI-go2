#!/bin/bash
# Copyright (c) 2026-2027 zh
# 仓库根目录运行 bash scripts/build_round3.sh
set -eu
mj=.venv/lib/python3.11/site-packages/mujoco
mkdir -p build
g++ -std=c++17 -shared -fPIC -O3 -fopenmp -Wall -I"$mj/include" src/round3/batch.cpp "$mj"/libmujoco.so.* -Wl,-rpath,"$PWD/$mj" -o build/round3.so
