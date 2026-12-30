// The crossover between repeated decode windows and one batched prompt read.
#pragma once

#include "basalt/platform/clock.hpp"
#include <algorithm>
#include <cmath>
#include <cstdint>

namespace basalt::model {

/// Snapshot of ShortReadTuner's active routing cutoff, calibration samples, and per-path totals.
struct ShortReadStats {
    bool auto_on = false;
    int initial = 0;
    int limit = 0;
    int width = 0;
    int moves = 0;
    int win_samples = 0;
    int batch_samples = 0;
    double win_best_ms = 0.0;
    double batch_best_ms = 0.0;
    uint64_t win_reads = 0;
    uint64_t win_tokens = 0;
    double win_ms = 0.0;
    uint64_t batch_reads = 0;
    uint64_t batch_tokens = 0;
    double batch_ms = 0.0;
};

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
    int moves_ = 0;
    uint64_t win_reads_ = 0, win_tokens_ = 0;
    double win_ms_ = 0.0;
    uint64_t batch_reads_ = 0, batch_tokens_ = 0;
    double batch_ms_ = 0.0;

public:
    using Clock = std::chrono::steady_clock;
    int limit(int initial) const { return cutoff_ ? cutoff_ : initial; }

    static bool nearby(int rows, int initial) { return rows >= initial / 2 && rows <= 2 * initial; }

    /// Clear calibration samples, cutoff moves, and per-path totals (used after startup warmup).
    void reset() { *this = ShortReadTuner{}; }

    /// Record one completed text read against the decode-window or batched prompt path.
    void record(int rows, bool windows, double ms) {
        if (rows <= 0 || !(ms > 0) || !std::isfinite(ms)) return;
        if (windows) {
            ++win_reads_;
            win_tokens_ += (uint64_t) rows;
            win_ms_ += ms;
        } else {
            ++batch_reads_;
            batch_tokens_ += (uint64_t) rows;
            batch_ms_ += ms;
        }
    }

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
        ++moves_;
        return true;
    }

    /// Current routing mode, active cutoff, calibration state, and per-path read totals.
    ShortReadStats stats(bool auto_on, int initial, int width) const {
        ShortReadStats s;
        s.auto_on = auto_on;
        s.initial = initial;
        s.limit = auto_on ? limit(initial) : initial;
        s.width = width;
        s.moves = moves_;
        s.win_samples = windows_.used;
        s.batch_samples = batch_.used;
        s.win_best_ms = windows_.used > 0 ? windows_.best() : 0.0;
        s.batch_best_ms = batch_.used > 0 ? batch_.best() : 0.0;
        s.win_reads = win_reads_;
        s.win_tokens = win_tokens_;
        s.win_ms = win_ms_;
        s.batch_reads = batch_reads_;
        s.batch_tokens = batch_tokens_;
        s.batch_ms = batch_ms_;
        return s;
    }
};

}  // namespace basalt::model
