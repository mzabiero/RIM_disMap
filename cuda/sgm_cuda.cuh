#pragma once
#include <cstdint>

struct SgmTimings {
    float total_s;
    float kernel_s;
};

SgmTimings run_sgm_depth_cuda(
    const uint8_t* left_host,
    const uint8_t* right_host,
    float* depth_host,
    int H, int W,
    float focal_px, float baseline_m,
    int D, int P1, int P2,
    int tau, float doffs
);
