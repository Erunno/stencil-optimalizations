#!/bin/bash

set -euo pipefail

if [ -d build ]; then
	rm -rf build
fi

cmake -S . -B build -G "Unix Makefiles" -DSTENCIL_BUILD_LEGACY=ON -DSTENCIL_BUILD_BENCH=OFF -DCMAKE_BUILD_TYPE=Release
