# Native C++ SIFT-flow Backend

This directory wraps Ce Liu's original C++ SIFT-flow implementation (`mexDenseSIFT/` and `mexDiscreteFlow/`) with minimal C-ABI shims (`dense_sift_capi.cpp` and `discrete_flow_capi.cpp`) so `aadd.evaluation.siftflow` can compute exact Dense-SIFT descriptors and coarse-to-fine discrete belief-propagation optical flow directly from Python without requiring MATLAB.

## Build (Linux / macOS)

```bash
bash third_party/siftflow_cpp/build.sh
```

This produces `libdense_sift.so` and `libdiscrete_flow.so` in this directory using only `g++` (no external OpenCV or Qt dependencies).
