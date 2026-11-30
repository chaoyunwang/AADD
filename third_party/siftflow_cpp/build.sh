#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
CXX="${CXX:-g++}"
CXXFLAGS="-O3 -std=c++14 -fPIC -fvisibility=hidden -Wno-write-strings -Wno-unused-result"

echo "Building libdense_sift.so..."
"${CXX}" ${CXXFLAGS} -shared \
    -I"${SCRIPT_DIR}/mex_stub" \
    -I"${SCRIPT_DIR}/mexDenseSIFT" \
    "${SCRIPT_DIR}/dense_sift_capi.cpp" \
    "${SCRIPT_DIR}/mexDenseSIFT/Matrix.cpp" \
    "${SCRIPT_DIR}/mexDenseSIFT/Vector.cpp" \
    -o "${SCRIPT_DIR}/libdense_sift.so"

echo "Building libdiscrete_flow.so..."
"${CXX}" ${CXXFLAGS} -shared \
    -I"${SCRIPT_DIR}/mex_stub" \
    -I"${SCRIPT_DIR}/mexDiscreteFlow" \
    "${SCRIPT_DIR}/discrete_flow_capi.cpp" \
    "${SCRIPT_DIR}/mexDiscreteFlow/BPFlow.cpp" \
    "${SCRIPT_DIR}/mexDiscreteFlow/Stochastic.cpp" \
    -o "${SCRIPT_DIR}/libdiscrete_flow.so"

echo "Built SIFT-flow shared libraries in ${SCRIPT_DIR}:"
ls -lh "${SCRIPT_DIR}/libdense_sift.so" "${SCRIPT_DIR}/libdiscrete_flow.so"
