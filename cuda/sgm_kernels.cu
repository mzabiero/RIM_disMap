#include "sgm_cuda.cuh"

#include <chrono>
#include <climits>
#include <cmath>
#include <cuda_runtime.h>
#include <stdexcept>
#include <string>

#define CUDA_CHECK(call)                                                      \
    do {                                                                      \
        cudaError_t err = (call);                                             \
        if (err != cudaSuccess) {                                             \
            throw std::runtime_error(std::string("CUDA error: ") +            \
                                     cudaGetErrorString(err));                \
        }                                                                     \
    } while (0)

template <typename T>
struct DeviceBuffer {
    T* ptr = nullptr;

    explicit DeviceBuffer(size_t count) {
        CUDA_CHECK(cudaMalloc(&ptr, count * sizeof(T)));
    }
    ~DeviceBuffer() {
        if (ptr) cudaFree(ptr);
    }
    DeviceBuffer(const DeviceBuffer&) = delete;
    DeviceBuffer& operator=(const DeviceBuffer&) = delete;
};


__global__ void census5x5_kernel(
    const uint8_t* __restrict__ img,
    uint32_t* __restrict__ census,
    int H, int W
) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= W || y >= H) return;

    uint8_t center = img[y * W + x];
    uint32_t bits = 0;

    #pragma unroll
    for (int dy = -2; dy <= 2; ++dy) {
        int ny = y + dy;
        #pragma unroll
        for (int dx = -2; dx <= 2; ++dx) {
            if (dy == 0 && dx == 0) continue;
            int nx = x + dx;
            uint8_t neighbor = (ny >= 0 && ny < H && nx >= 0 && nx < W)
                                   ? img[ny * W + nx]
                                   : 0;
            bits = (bits << 1) | static_cast<uint32_t>(neighbor < center);
        }
    }

    census[y * W + x] = bits;
}


__global__ void hamming_cost_kernel(
    const uint32_t* __restrict__ left_census,
    const uint32_t* __restrict__ right_census,
    uint8_t* __restrict__ left_cost,
    uint8_t* __restrict__ right_cost,
    int H, int W, int D
) {
    int d = blockIdx.x * blockDim.x + threadIdx.x;
    int x = blockIdx.y * blockDim.y + threadIdx.y;
    int y = blockIdx.z;
    if (d >= D || x >= W || y >= H) return;

    size_t out_idx = (static_cast<size_t>(y) * W + x) * D + d;
    uint32_t c_left = left_census[y * W + x];
    uint32_t c_right = right_census[y * W + x];

    uint8_t cost_l = 24;
    if (x >= d) {
        cost_l = static_cast<uint8_t>(__popc(c_left ^ right_census[y * W + (x - d)]));
    }
    left_cost[out_idx] = cost_l;

    uint8_t cost_r = 24;
    if (x + d < W) {
        cost_r = static_cast<uint8_t>(__popc(left_census[y * W + (x + d)] ^ c_right));
    }
    right_cost[out_idx] = cost_r;
}


__device__ __forceinline__ int block_reduce_min(int val, int* warp_mins) {
    const unsigned mask = 0xffffffffu;
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        val = min(val, __shfl_down_sync(mask, val, offset));
    }

    int lane = threadIdx.x & 31;
    int wid = threadIdx.x >> 5;
    int num_warps = blockDim.x >> 5;

    if (lane == 0) {
        warp_mins[wid] = val;
    }
    __syncthreads();

    if (wid == 0) {
        int v = (lane < num_warps) ? warp_mins[lane] : INT_MAX;
        #pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1) {
            v = min(v, __shfl_down_sync(mask, v, offset));
        }
        if (lane == 0) {
            warp_mins[0] = v;
        }
    }
    __syncthreads();
    return warp_mins[0];
}


__global__ void sgm_aggregate_dir_kernel(
    const uint8_t* __restrict__ cost,
    uint16_t* __restrict__ S,
    int H, int W, int D,
    int P1, int P2,
    int dx, int dy
) {
    extern __shared__ int smem[];
    int* L_prev = smem;
    int* L_curr = smem + D;
    __shared__ int warp_mins[8];  // max 256 wątków = 8 warpów

    // Wyznaczenie punktu startowego ścieżki dla tego bloku
    int bid = blockIdx.x;
    int x = 0;
    int y = 0;

    if (dy == 0) {
        // Poziomo: H bloków
        y = bid;
        x = (dx > 0) ? 0 : (W - 1);
    } else if (dx == 0) {
        // Pionowo: W bloków
        x = bid;
        y = (dy > 0) ? 0 : (H - 1);
    } else {
        // Przekątne: W + H - 1 bloków
        if (bid < W) {
            x = bid;
            y = (dy > 0) ? 0 : (H - 1);
        } else {
            int k = bid - W;
            x = (dx > 0) ? 0 : (W - 1);
            y = (dy > 0) ? (k + 1) : k;
        }
    }

    int tid = threadIdx.x;

    // Pierwszy piksel na ścieżce: L(p0, d) = C(p0, d)
    size_t base = (static_cast<size_t>(y) * W + x) * D;
    int local_min = INT_MAX;
    for (int d = tid; d < D; d += blockDim.x) {
        int c = static_cast<int>(cost[base + d]);
        L_prev[d] = c;
        S[base + d] += static_cast<uint16_t>(c);
        local_min = min(local_min, c);
    }
    int min_prev = block_reduce_min(local_min, warp_mins);

    // Marsz wzdłuż ścieżki o wektor (dx, dy)
    x += dx;
    y += dy;
    while (x >= 0 && x < W && y >= 0 && y < H) {
        base = (static_cast<size_t>(y) * W + x) * D;
        int min_p2 = min_prev + P2;
        local_min = INT_MAX;

        for (int d = tid; d < D; d += blockDim.x) {
            int best = min(L_prev[d], min_p2);
            if (d > 0) {
                best = min(best, L_prev[d - 1] + P1);
            }
            if (d + 1 < D) {
                best = min(best, L_prev[d + 1] + P1);
            }

            int val = static_cast<int>(cost[base + d]) + best - min_prev;
            L_curr[d] = val;
            S[base + d] += static_cast<uint16_t>(val);
            local_min = min(local_min, val);
        }

        __syncthreads();
        int* tmp = L_prev;
        L_prev = L_curr;
        L_curr = tmp;

        min_prev = block_reduce_min(local_min, warp_mins);

        x += dx;
        y += dy;
    }
}

static void launch_sgm_8paths(
    const uint8_t* d_cost,
    uint16_t* d_S,
    int H, int W, int D,
    int P1, int P2
) {
    const size_t s_bytes = static_cast<size_t>(H) * W * D * sizeof(uint16_t);
    CUDA_CHECK(cudaMemset(d_S, 0, s_bytes));

    int threads = 64;
    if (D > 128) {
        threads = 256;
    } else if (D > 64) {
        threads = 128;
    }
    size_t smem_bytes = static_cast<size_t>(2 * D) * sizeof(int);

    const int dirs[8][2] = {
        { 1,  0}, {-1,  0},
        { 0,  1}, { 0, -1},
        { 1,  1}, {-1,  1},
        { 1, -1}, {-1, -1}
    };

    for (int i = 0; i < 8; ++i) {
        int dx = dirs[i][0];
        int dy = dirs[i][1];
        int blocks = (dy == 0) ? H : ((dx == 0) ? W : (W + H - 1));

        sgm_aggregate_dir_kernel<<<blocks, threads, smem_bytes>>>(
            d_cost, d_S, H, W, D, P1, P2, dx, dy
        );
    }
    CUDA_CHECK(cudaGetLastError());
}


__global__ void wta_argmin_kernel(
    const uint16_t* __restrict__ S,
    int* __restrict__ disp,
    int H, int W, int D
) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= W || y >= H) return;

    size_t base = (static_cast<size_t>(y) * W + x) * D;
    uint16_t best_cost = S[base];
    int best_d = 0;

    for (int d = 1; d < D; ++d) {
        uint16_t c = S[base + d];
        if (c < best_cost) {
            best_cost = c;
            best_d = d;
        }
    }

    disp[y * W + x] = best_d;
}


__device__ __forceinline__ void minmax_swap(int& a, int& b) {
    int lo = min(a, b);
    int hi = max(a, b);
    a = lo;
    b = hi;
}

__global__ void median3x3_kernel(
    const int* __restrict__ in,
    int* __restrict__ out,
    int H, int W
) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= W || y >= H) return;

    int w[9];
    int k = 0;
    #pragma unroll
    for (int dy = -1; dy <= 1; ++dy) {
        int yy = min(max(y + dy, 0), H - 1);
        #pragma unroll
        for (int dx = -1; dx <= 1; ++dx) {
            int xx = min(max(x + dx, 0), W - 1);
            w[k++] = in[yy * W + xx];
        }
    }

    // 19-porównaniowa sieć medianowa dla 9 elementów -> mediana trafia do w[4]
    minmax_swap(w[0], w[1]); minmax_swap(w[1], w[2]); minmax_swap(w[0], w[1]);
    minmax_swap(w[3], w[4]); minmax_swap(w[4], w[5]); minmax_swap(w[3], w[4]);
    minmax_swap(w[6], w[7]); minmax_swap(w[7], w[8]); minmax_swap(w[6], w[7]);

    minmax_swap(w[0], w[3]); minmax_swap(w[3], w[6]);
    minmax_swap(w[5], w[8]); minmax_swap(w[2], w[5]);
    minmax_swap(w[1], w[4]); minmax_swap(w[4], w[7]); minmax_swap(w[1], w[4]);

    minmax_swap(w[2], w[4]); minmax_swap(w[4], w[6]); minmax_swap(w[2], w[4]);

    out[y * W + x] = w[4];
}


__global__ void crossval_and_depth_kernel(
    const int* __restrict__ disp_left,
    const int* __restrict__ disp_right,
    float* __restrict__ depth,
    int H, int W,
    float focal_px, float baseline_m,
    int tau, float doffs
) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= W || y >= H) return;

    int idx = y * W + x;
    int dl = disp_left[idx];
    int xr = x - dl;

    bool valid = false;
    if (xr >= 0 && xr < W) {
        int dr = disp_right[y * W + xr];
        if (abs(dl - dr) <= tau) {
            valid = true;
        }
    }

    float d_eff = static_cast<float>(dl) + doffs;
    if (valid && dl >= 0 && d_eff > 0.0f) {
        depth[idx] = (focal_px * baseline_m) / d_eff;
    } else {
        depth[idx] = NAN;
    }
}


SgmTimings run_sgm_depth_cuda(
    const uint8_t* left_host,
    const uint8_t* right_host,
    float* depth_host,
    int H, int W,
    float focal_px, float baseline_m,
    int D, int P1, int P2,
    int tau, float doffs
) {
    auto t_total_start = std::chrono::steady_clock::now();

    const size_t n_pixels = static_cast<size_t>(H) * static_cast<size_t>(W);
    const size_t n_vol = n_pixels * static_cast<size_t>(D);

    // Alokacje na GPU
    DeviceBuffer<uint8_t> d_left_img(n_pixels);
    DeviceBuffer<uint8_t> d_right_img(n_pixels);
    DeviceBuffer<uint32_t> d_left_census(n_pixels);
    DeviceBuffer<uint32_t> d_right_census(n_pixels);
    DeviceBuffer<uint8_t> d_left_cost(n_vol);
    DeviceBuffer<uint8_t> d_right_cost(n_vol);
    DeviceBuffer<uint16_t> d_S(n_vol);
    DeviceBuffer<int> d_disp_l_raw(n_pixels);
    DeviceBuffer<int> d_disp_r_raw(n_pixels);
    DeviceBuffer<int> d_disp_l(n_pixels);
    DeviceBuffer<int> d_disp_r(n_pixels);
    DeviceBuffer<float> d_depth(n_pixels);

    cudaEvent_t k_start, k_stop;
    CUDA_CHECK(cudaEventCreate(&k_start));
    CUDA_CHECK(cudaEventCreate(&k_stop));

    // Transfer obrazów RAM -> VRAM
    CUDA_CHECK(cudaMemcpy(d_left_img.ptr, left_host, n_pixels * sizeof(uint8_t), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_right_img.ptr, right_host, n_pixels * sizeof(uint8_t), cudaMemcpyHostToDevice));

    dim3 block2d(16, 16);
    dim3 grid2d((W + block2d.x - 1) / block2d.x, (H + block2d.y - 1) / block2d.y);

    dim3 block_cost(32, 8);
    dim3 grid_cost((D + block_cost.x - 1) / block_cost.x, (W + block_cost.y - 1) / block_cost.y, H);

    // --- Start pomiaru samych kerneli ---
    CUDA_CHECK(cudaEventRecord(k_start));

    // 1. Census 5x5
    census5x5_kernel<<<grid2d, block2d>>>(d_left_img.ptr, d_left_census.ptr, H, W);
    census5x5_kernel<<<grid2d, block2d>>>(d_right_img.ptr, d_right_census.ptr, H, W);
    CUDA_CHECK(cudaGetLastError());

    // 2. Koszt Hamminga (L i R)
    hamming_cost_kernel<<<grid_cost, block_cost>>>(
        d_left_census.ptr, d_right_census.ptr,
        d_left_cost.ptr, d_right_cost.ptr,
        H, W, D
    );
    CUDA_CHECK(cudaGetLastError());

    // 3a + 4a. Agregacja SGM (lewy) -> WTA (lewy)
    launch_sgm_8paths(d_left_cost.ptr, d_S.ptr, H, W, D, P1, P2);
    wta_argmin_kernel<<<grid2d, block2d>>>(d_S.ptr, d_disp_l_raw.ptr, H, W, D);
    CUDA_CHECK(cudaGetLastError());

    // 3b + 4b. Agregacja SGM (prawy, w tym samym d_S) -> WTA (prawy)
    launch_sgm_8paths(d_right_cost.ptr, d_S.ptr, H, W, D, P1, P2);
    wta_argmin_kernel<<<grid2d, block2d>>>(d_S.ptr, d_disp_r_raw.ptr, H, W, D);
    CUDA_CHECK(cudaGetLastError());

    // 5. Filtr medianowy 3x3
    median3x3_kernel<<<grid2d, block2d>>>(d_disp_l_raw.ptr, d_disp_l.ptr, H, W);
    median3x3_kernel<<<grid2d, block2d>>>(d_disp_r_raw.ptr, d_disp_r.ptr, H, W);
    CUDA_CHECK(cudaGetLastError());

    // 6. Kroswalidacja L-R + głębia
    crossval_and_depth_kernel<<<grid2d, block2d>>>(
        d_disp_l.ptr, d_disp_r.ptr, d_depth.ptr,
        H, W, focal_px, baseline_m, tau, doffs
    );
    CUDA_CHECK(cudaGetLastError());

    CUDA_CHECK(cudaEventRecord(k_stop));
    // --- Koniec pomiaru samych kerneli ---

    // Transfer wynikowej mapy głębi VRAM -> RAM
    CUDA_CHECK(cudaMemcpy(depth_host, d_depth.ptr, n_pixels * sizeof(float), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaEventSynchronize(k_stop));

    float kernel_ms = 0.0f;
    CUDA_CHECK(cudaEventElapsedTime(&kernel_ms, k_start, k_stop));

    cudaEventDestroy(k_start);
    cudaEventDestroy(k_stop);

    auto t_total_end = std::chrono::steady_clock::now();
    float total_s = std::chrono::duration<float>(t_total_end - t_total_start).count();

    return SgmTimings{ total_s, kernel_ms * 1e-3f };
}
