#include "project.h"
#include "Image.h"
#include "BPFlow.h"

#include <cstring>

extern "C" {

__attribute__((visibility("default")))
int compute_discrete_flow(
    const unsigned char* im1_hwc,
    int h1,
    int w1,
    int nchannels,
    const unsigned char* im2_hwc,
    int h2,
    int w2,
    double alpha,
    double d,
    double gamma,
    int n_iterations,
    int n_hierarchy,
    int wsize,
    const int* offset_x,
    const int* offset_y,
    const int* win_x,
    const int* win_y,
    double* out_flow_hw2
) {
    if (!im1_hwc || !im2_hwc || !out_flow_hw2 || h1 <= 0 || w1 <= 0 || h2 <= 0 || w2 <= 0 || nchannels <= 0) {
        return -1;
    }

    BPFlow bpflow;
    bpflow.setDisplay(false);
    bpflow.LoadImages(w1, h1, nchannels, im1_hwc, w2, h2, im2_hwc);
    bpflow.setPara(alpha, d);
    bpflow.setHomogeneousMRF(wsize);

    if (offset_x && offset_y) {
        bpflow.LoadOffset(offset_x, offset_y);
    }
    if (win_x && win_y) {
        bpflow.LoadWinSize(win_x, win_y);
    }

    bpflow.ComputeDataTerm();
    bpflow.ComputeRangeTerm(gamma);
    bpflow.MessagePassing(n_iterations, n_hierarchy, nullptr);
    bpflow.ComputeVelocity();

    const DImage& flow = bpflow.flow();
    const size_t n_elems = static_cast<size_t>(h1) * w1 * 2;
    std::memcpy(out_flow_hw2, flow.data(), n_elems * sizeof(double));
    return 0;
}

}  // extern "C"
