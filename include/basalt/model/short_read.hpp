// The crossover between repeated decode windows and one batched prompt read.
#pragma once

#include <algorithm>
#include <chrono>
#include <cmath>

namespace basalt::model {

// Single-slot text reads only. Around the crossover, staging dominates a batch,
// while a window costs about the same even when its last few rows are empty.
class ShortReadTuner {
    struct Samples {
        double ms[4]{};
        int next = 0, used = 0;
        void add(double cost) {
            ms[next] = cost;
            next = (next + 1) % 4;
            used = std::min(4, used + 1);
        }
        // Avoid learning cold starts or temporary contention as permanent costs.
        double best() const { return *std::min_element(ms, ms + used); }
    };
    Samples windows_, batch_;
    int cutoff_ = 0;

public:
    using Clock = std::chrono::steady_clock;
    int limit(int initial) const { return cutoff_ ? cutoff_ : initial; }

    static bool nearby(int rows, int initial) { return rows >= initial / 2 && rows <= 2 * initial; }

    // Called after a successful read, never between chunks of that read. Round
    // down to full windows and require a two-window move to avoid oscillation.
    bool observe(int initial, int width, int rows, bool windows, double ms) {
        if (!nearby(rows, initial) || !(ms > 0) || !std::isfinite(ms)) return false;
        if (windows) windows_.add(ms / ((rows + width - 1) / width));
        else batch_.add(ms);
        if (windows_.used < 2 || batch_.used < 2) return false;
        const double count = std::clamp(batch_.best() / windows_.best(), 0.5 * initial / width, 2.0 * initial / width);
        const int next = (int) count * width;
        if (std::abs(next - limit(initial)) < 2 * width) return false;
        cutoff_ = next;
        return true;
    }
};

}  // namespace basalt::model
