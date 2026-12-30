// Regression tests for sm_89 decode performance invariants:
// 1. init_lazy_gdn_streams leaves lz_s null when lazy_dev is false so lazy_on() stays off below CC 9.0.
// 2. ptx::evict_first_policy() emits a non-zero L2::evict_first policy handle on sm_80+ (including sm_89).
#include "basalt/kernels/ptx_async.cuh"
#include "models/qwen4exp/decode/verify/common.hpp"

#include <cuda_runtime.h>

#include <cstdint>
#include <cstdio>
#include <string>

namespace {

__global__ void read_evict_first_policy_kernel(uint64_t* out) {
    if (threadIdx.x == 0 && blockIdx.x == 0) *out = basalt::kernels::ptx::evict_first_policy();
}

void destroy_pair(cudaStream_t& s, cudaEvent_t& e0, cudaEvent_t& e1) {
    if (s) { cudaStreamDestroy(s); s = nullptr; }
    if (e0) { cudaEventDestroy(e0); e0 = nullptr; }
    if (e1) { cudaEventDestroy(e1); e1 = nullptr; }
}

bool test_lazy_stream_split() {
    using basalt::core::verify_detail::init_lazy_gdn_streams;
    cudaStream_t lz_s = nullptr, l2a_s = nullptr;
    cudaEvent_t lz_f = nullptr, lz_j = nullptr, l2a_f = nullptr, l2a_j = nullptr;
    std::string err;

    if (!init_lazy_gdn_streams(false, lz_s, lz_f, lz_j, l2a_s, l2a_f, l2a_j, err)) {
        std::fprintf(stderr, "sm89_verify_regression_test: lazy_dev=false failed: %s\n", err.c_str());
        return false;
    }
    const bool ok_off = lz_s == nullptr && lz_f == nullptr && lz_j == nullptr &&
                        l2a_s != nullptr && l2a_f != nullptr && l2a_j != nullptr;
    destroy_pair(lz_s, lz_f, lz_j);
    destroy_pair(l2a_s, l2a_f, l2a_j);
    if (!ok_off) {
        std::fprintf(stderr, "sm89_verify_regression_test: lazy_dev=false created lz_* or missed l2a_*\n");
        return false;
    }

    if (!init_lazy_gdn_streams(true, lz_s, lz_f, lz_j, l2a_s, l2a_f, l2a_j, err)) {
        std::fprintf(stderr, "sm89_verify_regression_test: lazy_dev=true failed: %s\n", err.c_str());
        return false;
    }
    const bool ok_on = lz_s != nullptr && lz_f != nullptr && lz_j != nullptr &&
                       l2a_s == nullptr && l2a_f == nullptr && l2a_j == nullptr;
    destroy_pair(lz_s, lz_f, lz_j);
    destroy_pair(l2a_s, l2a_f, l2a_j);
    if (!ok_on) {
        std::fprintf(stderr, "sm89_verify_regression_test: lazy_dev=true missed lz_* or created l2a_*\n");
        return false;
    }
    return true;
}

bool test_evict_first_policy(int major) {
    uint64_t* d_pol = nullptr;
    if (cudaMalloc(&d_pol, sizeof(uint64_t)) != cudaSuccess) {
        std::fprintf(stderr, "sm89_verify_regression_test: cudaMalloc failed\n");
        return false;
    }
    cudaMemset(d_pol, 0, sizeof(uint64_t));
    read_evict_first_policy_kernel<<<1, 1>>>(d_pol);
    uint64_t h_pol = 0;
    const cudaError_t sync = cudaDeviceSynchronize();
    const cudaError_t copy = cudaMemcpy(&h_pol, d_pol, sizeof(uint64_t), cudaMemcpyDeviceToHost);
    cudaFree(d_pol);
    if (sync != cudaSuccess || copy != cudaSuccess) {
        std::fprintf(stderr, "sm89_verify_regression_test: kernel failed (%s / %s)\n",
                     cudaGetErrorString(sync), cudaGetErrorString(copy));
        return false;
    }
    if (major >= 8 && h_pol == 0ull) {
        std::fprintf(stderr, "sm89_verify_regression_test: evict_first_policy() returned 0 on CC %d.x\n", major);
        return false;
    }
    std::printf("sm89_verify_regression_test: evict_first_policy=0x%llx\n", (unsigned long long) h_pol);
    return true;
}

}  // namespace

int main() {
    int count = 0;
    if (cudaGetDeviceCount(&count) != cudaSuccess || count <= 0) return 77;
    int major = 0;
    if (cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, 0) != cudaSuccess) return 77;
    if (!test_lazy_stream_split()) return 1;
    if (!test_evict_first_policy(major)) return 1;
    std::printf("sm89_verify_regression_test: PASS\n");
    return 0;
}
