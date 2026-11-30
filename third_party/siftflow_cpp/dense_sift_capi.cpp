#include "project.h"
#include "Image.h"
#include "ImageFeature.h"

#include <cstring>

extern "C" {

__attribute__((visibility("default")))
int compute_dense_sift(
    const double* img_hwc,
    int height,
    int width,
    int nchannels,
    int cell_size,
    int step_size,
    int boundary_included,
    unsigned char* out_sift_hw128,
    int* out_h,
    int* out_w
) {
    if (!img_hwc || !out_sift_hw128 || height <= 0 || width <= 0 || nchannels <= 0) {
        return -1;
    }
    DImage im(width, height, nchannels);
    std::memcpy(im.pData, img_hwc, static_cast<size_t>(height) * width * nchannels * sizeof(double));

    UCImage imsift;
    ImageFeature::imSIFT(im, imsift, cell_size, step_size, boundary_included != 0, 8);

    const int sw = imsift.width();
    const int sh = imsift.height();
    const int sc = imsift.nchannels();
    if (out_h) *out_h = sh;
    if (out_w) *out_w = sw;
    std::memcpy(out_sift_hw128, imsift.pData, static_cast<size_t>(sh) * sw * sc * sizeof(unsigned char));
    return 0;
}

}  // extern "C"
