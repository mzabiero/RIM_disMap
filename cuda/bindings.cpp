#include <nanobind/nanobind.h>
#include <nanobind/ndarray.h>

#include <cstdint>
#include <memory>
#include <stdexcept>

#include "sgm_cuda.cuh"

namespace nb = nanobind;
using GrayImg = nb::ndarray<const uint8_t, nb::ndim<2>, nb::c_contig, nb::device::cpu>;

nb::tuple get_depth_map_cpp(
    GrayImg left,
    GrayImg right,
    float focal_px,
    float baseline_m,
    int D,
    int P1,
    int P2,
    int tau,
    float doffs
) {
    const int H = static_cast<int>(left.shape(0));
    const int W = static_cast<int>(left.shape(1));

    if (static_cast<int>(right.shape(0)) != H || static_cast<int>(right.shape(1)) != W) {
        throw std::invalid_argument("left and right image must have the same dimensions!");
    }
    if (D <= 0 || D > W) {
        throw std::invalid_argument("argument D must satisfy: 0 < D <= W");
    }

    auto buffer = std::make_unique<float[]>(static_cast<size_t>(H) * static_cast<size_t>(W));

    SgmTimings timings = run_sgm_depth_cuda(
        left.data(), right.data(), buffer.get(),
        H, W, focal_px, baseline_m, D, P1, P2, tau, doffs
    );

    float* raw_ptr = buffer.release();
    nb::capsule owner(raw_ptr, [](void* p) noexcept {
        delete[] static_cast<float*>(p);
    });

    size_t shape[2] = { static_cast<size_t>(H), static_cast<size_t>(W) };
    auto depth_arr = nb::ndarray<nb::numpy, float, nb::ndim<2>>(raw_ptr, 2, shape, owner);

    return nb::make_tuple(depth_arr, timings.total_s, timings.kernel_s);
}

NB_MODULE(_sgm_cuda, m) {
    m.doc() = "Moduł CUDA do wyznaczania mapy głębi metodą SGM";
    m.def(
        "get_depth_map",
        &get_depth_map_cpp,
        nb::arg("left"),
        nb::arg("right"),
        nb::arg("focal_px"),
        nb::arg("baseline_m"),
        nb::arg("D") = 64,
        nb::arg("P1") = 5,
        nb::arg("P2") = 30,
        nb::arg("tau") = 1,
        nb::arg("doffs") = 0.0f
    );
}
