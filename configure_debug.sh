#!/bin/bash
rm -rf build
cmake -S . -B build -G "Unix Makefiles" -DSTENCIL_BUILD_LEGACY=ON -DSTENCIL_BUILD_BENCH=OFF -DCMAKE_BUILD_TYPE=Debug
