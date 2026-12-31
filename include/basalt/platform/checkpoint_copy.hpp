#pragma once

#include <cstddef>
#if defined(_WIN32)
#include <algorithm>
#include <array>
#include <execution>
#endif

namespace basalt::platform {

/// Windows keeps checkpoints in pageable RAM. Split large copies from the
/// pinned staging buffer across the Windows thread pool. Each callback owns
/// a disjoint range and must finish before the staging buffer can be reused.
template <class Copy>
void for_each_checkpoint_chunk(size_t bytes, Copy copy) {
#if defined(_WIN32)
    constexpr std::array<size_t, 8> parts{0, 1, 2, 3, 4, 5, 6, 7};
    constexpr size_t min_chunk = 4u << 20;
    const size_t stride = bytes / parts.size();
    if (stride >= min_chunk) {
        std::for_each(std::execution::par, parts.begin(), parts.end(), [&](size_t i) {
            const size_t offset = i * stride;
            copy(offset, i + 1 == parts.size() ? bytes - offset : stride);
        });
        return;
    }
#endif
    copy(0, bytes);
}

}  // namespace basalt::platform
