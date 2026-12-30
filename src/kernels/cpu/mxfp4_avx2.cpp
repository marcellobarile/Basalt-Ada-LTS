// src/kernels/cpu/mxfp4_avx2.cpp - MXFP4 multi-token expert rows in AVX2 (mxfp4_avx2_rows.inc) + AVX-VNNI dispatch.
#include "basalt/kernels/cpu/mxfp4_avx2.hpp"

#define GGML_COMMON_DECL_CPP
#define GGML_COMMON_IMPL_CPP
#include "basalt/ggml/ggml_common.h"

#include <immintrin.h>

#include <bit>
#include <cmath>
#include <cstring>

#include "basalt/kernels/cpu/expert_layout.hpp"

#define BASALT_MXFP4_VNNI 0
#define BASALT_MXFP4_EXPORT(name) name##_base
#include "mxfp4_avx2_rows.inc"

namespace basalt::kernels::cpu {

bool mxfp4_256_fits(int n_embd, int n_ff) noexcept {
    return n_embd > 0 && n_ff > 0 && n_embd % (2 * QK_MXFP4) == 0 && n_ff % (2 * QK_MXFP4) == 0 && n_embd <= kMaxN &&
           n_ff <= kMaxN;
}

void mxfp4_256_gu_rows(const uint8_t* blob, size_t gu_row, size_t up_off, int n, const SwiGlu& glu,
                       const void* const* act, int nt, float* const* ff, int r0, int r1) {
    if (nt <= 0 || r0 >= r1) return;
    static const bool vnni = cpu_avxvnni_ok();
    if (vnni) mxfp4_256_gu_rows_vnni(blob, gu_row, up_off, n, glu, act, nt, ff, r0, r1);
    else mxfp4_256_gu_rows_base(blob, gu_row, up_off, n, glu, act, nt, ff, r0, r1);
}

void mxfp4_256_down_rows(const uint8_t* w, size_t row_bytes, int n, const void* const* act, int nt, float* const* out,
                         int r0, int r1) {
    if (nt <= 0 || r0 >= r1) return;
    static const bool vnni = cpu_avxvnni_ok();
    if (vnni) mxfp4_256_down_rows_vnni(w, row_bytes, n, act, nt, out, r0, r1);
    else mxfp4_256_down_rows_base(w, row_bytes, n, act, nt, out, r0, r1);
}

// Column-major sparse W_down. Keep the AVX-512 order of FP32 FMAs within a group and across its half-scales.
// Each pass uses at most eight YMM group sums. Accumulators between groups live in L1.
namespace {
constexpr int kMaxGroups = kMaxN / 32;

inline __m256 e8m0_half_8(const uint8_t* p) {
    const __m256i e = _mm256_cvtepu8_epi32(_mm_loadl_epi64((const __m128i*) p));
    const __m256i normal = _mm256_slli_epi32(_mm256_sub_epi32(e, _mm256_set1_epi32(1)), 23);
    const __m256i sub_m = _mm256_cmpgt_epi32(_mm256_set1_epi32(2), e);
    if (_mm256_testz_si256(sub_m, sub_m)) [[likely]] return _mm256_castsi256_ps(normal);
    const __m256i sub = _mm256_sllv_epi32(_mm256_set1_epi32(0x00200000), e);
    return _mm256_castsi256_ps(_mm256_blendv_epi8(normal, sub, sub_m));
}

// The 8 int8 weights of rows [8v, 8v + 8) of a pass, as floats: from the pass's decoded bytes `wi8` (lane v of 16 bytes
// per 128-bit register) in the order the AVX-512 rows convert them.
inline __m256 cvt8(__m128i wi8, int half) {
    return _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(half ? _mm_srli_si128(wi8, 8) : wi8));
}

template <int NT>
int active_groups(const float* const* ff, int n_groups, uint32_t* masks, int* active_cg) {
    const __m256 z = _mm256_setzero_ps();
    int n_active = 0;
    for (int cg = 0; cg < n_groups; ++cg) {
        uint32_t umask = 0;
        for (int t = 0; t < NT; ++t) {
            const float* fp = ff[t] + cg * 32;
            uint32_t m = 0;
            for (int q = 0; q < 4; ++q)
                m |= (uint32_t) _mm256_movemask_ps(_mm256_cmp_ps(_mm256_loadu_ps(fp + 8 * q), z, _CMP_NEQ_UQ)) << (8 * q);
            umask |= m;
        }
        if (umask != 0) {
            masks[n_active] = umask;
            active_cg[n_active] = cg;
            ++n_active;
        }
    }
    return n_active;
}

// Single-token (NT == 1), CH halves of 64 rows (CH=2: 128 rows = 64B full cache line per active column).
// Keeps all 8 YMM group sums in registers per half while reading both halves of each active column's cache line
// inside the same active-group iteration.
template <int CH>
void rows_1tok(const uint8_t* w, int n_embd, int n_ff, const float* const* ff, float* const* out, int r0, int r1) {
    static_assert(CH == 1 || CH == 2);
    constexpr int ROWS = 64 * CH;
    const int n_groups = n_ff / 32;
    const size_t group_bytes = (size_t) n_embd * 17u;
    const size_t col_stride = (size_t) (n_embd >> 1);
    const __m128i values = _mm_loadu_si128((const __m128i*) kvalues_mxfp4);
    const __m128i m4b = _mm_set1_epi8(0x0f);
    const __m256 z = _mm256_setzero_ps();

    uint32_t masks[kMaxGroups];
    int active_cg[kMaxGroups];
    const int n_active = active_groups<1>(ff, n_groups, masks, active_cg);

    constexpr int kPfAhead = 3;
    for (int r_base = r0; r_base < r1; r_base += ROWS) {
        const size_t ch0_byte = (size_t) (r_base >> 6) * 32u;
        alignas(32) float acc[ROWS];
        for (int v = 0; v < ROWS / 8; ++v) _mm256_store_ps(acc + 8 * v, z);

        const auto pf_group = [&](int idx) {
            const uint8_t* pg = w + (size_t) active_cg[idx] * group_bytes;
            _mm_prefetch((const char*) (pg + (size_t) r_base), _MM_HINT_T0);
            if constexpr (CH == 2) _mm_prefetch((const char*) (pg + (size_t) r_base + 64), _MM_HINT_T0);
            const uint8_t* pcols = pg + (size_t) n_embd + ch0_byte;
            uint32_t pm = masks[idx];
            while (pm) {
                const int pj = std::countr_zero(pm);
                pm &= pm - 1;
                _mm_prefetch((const char*) (pcols + (size_t) pj * col_stride), _MM_HINT_T0);
            }
        };
        const int prime = n_active < kPfAhead ? n_active : kPfAhead;
        for (int pi = 0; pi < prime; ++pi) pf_group(pi);

        for (int ai = 0; ai < n_active; ++ai) {
            if (ai + kPfAhead < n_active) pf_group(ai + kPfAhead);
            const int cg = active_cg[ai];
            const uint32_t mask0 = masks[ai];
            const uint8_t* g_ptr = w + (size_t) cg * group_bytes;
            const uint8_t* cols0 = g_ptr + (size_t) n_embd + ch0_byte;
            for (int ch = 0; ch < CH; ++ch) {
                const uint8_t* cols = cols0 + (size_t) ch * 32u;
                __m256 g[8];
                for (int v = 0; v < 8; ++v) g[v] = z;
                uint32_t mask = mask0;
                while (mask) {
                    const int j = std::countr_zero(mask);
                    mask &= mask - 1;
                    const uint8_t* cp = cols + (size_t) j * col_stride;
                    const __m256 a = _mm256_set1_ps(ff[0][cg * 32 + j]);
                    const __m128i q0 = _mm_loadu_si128((const __m128i*) cp);
                    const __m128i q1 = _mm_loadu_si128((const __m128i*) (cp + 16));
                    const __m128i wq[4] = {
                        _mm_shuffle_epi8(values, _mm_and_si128(q0, m4b)),
                        _mm_shuffle_epi8(values, _mm_and_si128(q1, m4b)),
                        _mm_shuffle_epi8(values, _mm_and_si128(_mm_srli_epi16(q0, 4), m4b)),
                        _mm_shuffle_epi8(values, _mm_and_si128(_mm_srli_epi16(q1, 4), m4b))};
                    // Constant indices let the compiler keep all eight group sums in registers.
                    const auto add = [&](int v) {
                        g[v] = _mm256_fmadd_ps(cvt8(wq[v >> 1], v & 1), a, g[v]);
                    };
                    add(0); add(1); add(2); add(3);
                    add(4); add(5); add(6); add(7);
                }
                const uint8_t* sc = g_ptr + (size_t) r_base + (size_t) ch * 64u;
                float* ap = acc + ch * 64;
                for (int v = 0; v < 8; ++v)
                    _mm256_store_ps(ap + 8 * v, _mm256_fmadd_ps(g[v], e8m0_half_8(sc + 8 * v), _mm256_load_ps(ap + 8 * v)));
            }
        }
        float* dst = out[0] + r_base;
        for (int v = 0; v < ROWS / 8; ++v) _mm256_storeu_ps(dst + 8 * v, _mm256_load_ps(acc + 8 * v));
    }
}

// Multi-token (NT = 2..8), single DRAM pass over W_down per 128-row (64B cache-line) tile.
// Keeps group accumulators strictly in YMM registers by tiling each 64-row half into register-resident sub-bands:
//   NT = 2:    32 rows (4 YMM/tok -> 8 YMM),      2 bands per half (lo/hi nibbles)
//   NT = 3..6: 16 rows (2 YMM/tok -> 6..12 YMM),  4 bands per half
//   NT = 7..8:  8 rows (1 YMM/tok -> 7..8 YMM),   8 bands per half
// Branchless over tokens inside each active column: inactive tokens have ff[t][col] == +0.0f, so FMA is bit-exact
// and eliminates all per-column token-mask branch mispredictions.
template <int NT, int NV_BAND, bool HI_NIBBLE>
inline void sparse_band(const uint8_t* const* col_cp, const float (*col_ff)[NT], int nj,
                        size_t byte_off, const uint8_t* sc, float (*acc)[128], int row_off,
                        __m128i values, __m128i m4b) {
    static_assert(NV_BAND == 1 || NV_BAND == 2 || NV_BAND == 4);
    const __m256 z = _mm256_setzero_ps();
    __m256 g[NT][NV_BAND];
    for (int t = 0; t < NT; ++t)
        for (int v = 0; v < NV_BAND; ++v) g[t][v] = z;

    for (int k = 0; k < nj; ++k) {
        const uint8_t* cp = col_cp[k] + byte_off;
        const float* fv = col_ff[k];
        if constexpr (NV_BAND == 4) {
            const __m128i q0 = _mm_loadu_si128((const __m128i*) cp);
            const __m128i q1 = _mm_loadu_si128((const __m128i*) (cp + 16));
            const __m128i wq0 = _mm_shuffle_epi8(values, _mm_and_si128(HI_NIBBLE ? _mm_srli_epi16(q0, 4) : q0, m4b));
            const __m128i wq1 = _mm_shuffle_epi8(values, _mm_and_si128(HI_NIBBLE ? _mm_srli_epi16(q1, 4) : q1, m4b));
            const __m256 w0 = cvt8(wq0, 0), w1 = cvt8(wq0, 1);
            const __m256 w2 = cvt8(wq1, 0), w3 = cvt8(wq1, 1);
            for (int t = 0; t < NT; ++t) {
                const __m256 a = _mm256_set1_ps(fv[t]);
                g[t][0] = _mm256_fmadd_ps(w0, a, g[t][0]);
                g[t][1] = _mm256_fmadd_ps(w1, a, g[t][1]);
                g[t][2] = _mm256_fmadd_ps(w2, a, g[t][2]);
                g[t][3] = _mm256_fmadd_ps(w3, a, g[t][3]);
            }
        } else if constexpr (NV_BAND == 2) {
            const __m128i q = _mm_loadu_si128((const __m128i*) cp);
            const __m128i wq = _mm_shuffle_epi8(values, _mm_and_si128(HI_NIBBLE ? _mm_srli_epi16(q, 4) : q, m4b));
            const __m256 w0 = cvt8(wq, 0);
            const __m256 w1 = cvt8(wq, 1);
            for (int t = 0; t < NT; ++t) {
                const __m256 a = _mm256_set1_ps(fv[t]);
                g[t][0] = _mm256_fmadd_ps(w0, a, g[t][0]);
                g[t][1] = _mm256_fmadd_ps(w1, a, g[t][1]);
            }
        } else {
            const __m128i q = _mm_loadl_epi64((const __m128i*) cp);
            const __m128i wq = _mm_shuffle_epi8(values, _mm_and_si128(HI_NIBBLE ? _mm_srli_epi16(q, 4) : q, m4b));
            const __m256 w0 = cvt8(wq, 0);
            for (int t = 0; t < NT; ++t) {
                const __m256 a = _mm256_set1_ps(fv[t]);
                g[t][0] = _mm256_fmadd_ps(w0, a, g[t][0]);
            }
        }
    }

    for (int v = 0; v < NV_BAND; ++v) {
        const __m256 s = e8m0_half_8(sc + 8 * v);
        for (int t = 0; t < NT; ++t) {
            float* ap = acc[t] + row_off + 8 * v;
            _mm256_store_ps(ap, _mm256_fmadd_ps(g[t][v], s, _mm256_load_ps(ap)));
        }
    }
}

template <int NT, int CH>
void rows_multi(const uint8_t* w, int n_embd, int n_ff, const float* const* ff, float* const* out, int r0, int r1) {
    static_assert(NT >= 2 && NT <= 8);
    static_assert(CH == 1 || CH == 2);
    constexpr int ROWS = 64 * CH;
    constexpr int NV = ROWS / 8;
    const int n_groups = n_ff / 32;
    const size_t group_bytes = (size_t) n_embd * 17u;
    const size_t col_stride = (size_t) (n_embd >> 1);
    const __m128i values = _mm_loadu_si128((const __m128i*) kvalues_mxfp4);
    const __m128i m4b = _mm_set1_epi8(0x0f);
    const __m256 z = _mm256_setzero_ps();

    uint32_t masks[kMaxGroups];
    int active_cg[kMaxGroups];
    const int n_active = active_groups<NT>(ff, n_groups, masks, active_cg);

    constexpr int kPfAhead = 3;
    for (int r_base = r0; r_base < r1; r_base += ROWS) {
        const size_t ch0_byte = (size_t) (r_base >> 6) * 32u;
        alignas(32) float acc[NT][128];
        for (int t = 0; t < NT; ++t)
            for (int v = 0; v < NV; ++v) _mm256_store_ps(acc[t] + 8 * v, z);

        const auto pf_group = [&](int idx) {
            const uint8_t* pg = w + (size_t) active_cg[idx] * group_bytes;
            _mm_prefetch((const char*) (pg + (size_t) r_base), _MM_HINT_T0);
            if constexpr (CH == 2) _mm_prefetch((const char*) (pg + (size_t) r_base + 64), _MM_HINT_T0);
            const uint8_t* pcols = pg + (size_t) n_embd + ch0_byte;
            uint32_t pm = masks[idx];
            while (pm) {
                const int pj = std::countr_zero(pm);
                pm &= pm - 1;
                _mm_prefetch((const char*) (pcols + (size_t) pj * col_stride), _MM_HINT_T0);
            }
        };
        const int prime = n_active < kPfAhead ? n_active : kPfAhead;
        for (int pi = 0; pi < prime; ++pi) pf_group(pi);

        const uint8_t* col_cp[32];
        float col_ff[32][NT];

        for (int ai = 0; ai < n_active; ++ai) {
            if (ai + kPfAhead < n_active) pf_group(ai + kPfAhead);
            const int cg = active_cg[ai];
            const uint8_t* g_ptr = w + (size_t) cg * group_bytes;
            const uint8_t* cols0 = g_ptr + (size_t) n_embd + ch0_byte;
            const uint8_t* sc0 = g_ptr + (size_t) r_base;

            int nj = 0;
            uint32_t mask = masks[ai];
            while (mask) {
                const int j = std::countr_zero(mask);
                mask &= mask - 1;
                col_cp[nj] = cols0 + (size_t) j * col_stride;
                const int col = cg * 32 + j;
                for (int t = 0; t < NT; ++t) col_ff[nj][t] = ff[t][col];
                ++nj;
            }
            for (int ch = 0; ch < CH; ++ch) {
                const size_t ch_b = (size_t) ch * 32u;
                const int ch_r = ch * 64;
                const uint8_t* sc = sc0 + ch_r;
                if constexpr (NT == 2) {
                    sparse_band<NT, 4, false>(col_cp, col_ff, nj, ch_b, sc + 0, acc, ch_r + 0, values, m4b);
                    sparse_band<NT, 4, true>(col_cp, col_ff, nj, ch_b, sc + 32, acc, ch_r + 32, values, m4b);
                } else if constexpr (NT <= 5) {
                    sparse_band<NT, 2, false>(col_cp, col_ff, nj, ch_b + 0, sc + 0, acc, ch_r + 0, values, m4b);
                    sparse_band<NT, 2, false>(col_cp, col_ff, nj, ch_b + 16, sc + 16, acc, ch_r + 16, values, m4b);
                    sparse_band<NT, 2, true>(col_cp, col_ff, nj, ch_b + 0, sc + 32, acc, ch_r + 32, values, m4b);
                    sparse_band<NT, 2, true>(col_cp, col_ff, nj, ch_b + 16, sc + 48, acc, ch_r + 48, values, m4b);
                } else {
                    sparse_band<NT, 1, false>(col_cp, col_ff, nj, ch_b + 0, sc + 0, acc, ch_r + 0, values, m4b);
                    sparse_band<NT, 1, false>(col_cp, col_ff, nj, ch_b + 8, sc + 8, acc, ch_r + 8, values, m4b);
                    sparse_band<NT, 1, false>(col_cp, col_ff, nj, ch_b + 16, sc + 16, acc, ch_r + 16, values, m4b);
                    sparse_band<NT, 1, false>(col_cp, col_ff, nj, ch_b + 24, sc + 24, acc, ch_r + 24, values, m4b);
                    sparse_band<NT, 1, true>(col_cp, col_ff, nj, ch_b + 0, sc + 32, acc, ch_r + 32, values, m4b);
                    sparse_band<NT, 1, true>(col_cp, col_ff, nj, ch_b + 8, sc + 40, acc, ch_r + 40, values, m4b);
                    sparse_band<NT, 1, true>(col_cp, col_ff, nj, ch_b + 16, sc + 48, acc, ch_r + 48, values, m4b);
                    sparse_band<NT, 1, true>(col_cp, col_ff, nj, ch_b + 24, sc + 56, acc, ch_r + 56, values, m4b);
                }
            }
        }
        for (int t = 0; t < NT; ++t) {
            float* dst = out[t] + r_base;
            for (int v = 0; v < NV; ++v) _mm256_storeu_ps(dst + 8 * v, _mm256_load_ps(acc[t] + 8 * v));
        }
    }
}

template <int CH>
void dispatch_sparse_down(const uint8_t* w, int n_embd, int n_ff, const float* const* ff, int nt, float* const* out,
                          int r0, int r1) {
    for (int t = 0; t < nt; t += 8) {
        switch (nt - t) {
            case 1: rows_1tok<CH>(w, n_embd, n_ff, ff + t, out + t, r0, r1); break;
            case 2: rows_multi<2, CH>(w, n_embd, n_ff, ff + t, out + t, r0, r1); break;
            case 3: rows_multi<3, CH>(w, n_embd, n_ff, ff + t, out + t, r0, r1); break;
            case 4: rows_multi<4, CH>(w, n_embd, n_ff, ff + t, out + t, r0, r1); break;
            case 5: rows_multi<5, CH>(w, n_embd, n_ff, ff + t, out + t, r0, r1); break;
            case 6: rows_multi<6, CH>(w, n_embd, n_ff, ff + t, out + t, r0, r1); break;
            case 7: rows_multi<7, CH>(w, n_embd, n_ff, ff + t, out + t, r0, r1); break;
            default: rows_multi<8, CH>(w, n_embd, n_ff, ff + t, out + t, r0, r1); break;
        }
    }
}
}  // namespace

void mxfp4_256_sparse_down_rows(const uint8_t* w_colmajor, int n_embd, int n_ff, const float* const* ff, int nt,
                                float* const* out, int r0, int r1) {
    if (nt <= 0 || r0 >= r1) return;
    if ((r0 & 127) == 0 && (r1 & 127) == 0) dispatch_sparse_down<2>(w_colmajor, n_embd, n_ff, ff, nt, out, r0, r1);
    else dispatch_sparse_down<1>(w_colmajor, n_embd, n_ff, ff, nt, out, r0, r1);
}

}  // namespace basalt::kernels::cpu
