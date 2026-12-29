// tests/model/stage_tuner_test.cpp - the stage cut that follows a read: a read the stage card is the long pole of moves the cut
// toward the main card, a balanced read and matched cards keep it, the cut never gives the stage more than the shares did,
// a short read, a given share or --reproducible changes nothing.
#include "basalt/model/stage_tuner.hpp"
#include "basalt/model/short_read.hpp"
#include "basalt/protocol.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <string>

using basalt::model::StageTuner;
using basalt::model::link_stage_cuts;

static int g_fail = 0;
#define CHECK(c)                                                              \
    do {                                                                      \
        if (!(c)) { std::printf("FAIL %s:%d: %s\n", __FILE__, __LINE__, #c); ++g_fail; } \
    } while (0)

// what a read of `chunks` chunks measures when the main card costs `a` and the stage card `b` ms per layer and chunk
static void measure(const StageTuner& t, int cut, int end, double a, double b, int chunks, double& total, double& stage) {
    total = t.read_ms(end - cut, a, b, chunks);
    stage = (double) chunks * (double) (end - cut) * b;
}

int main() {
    // Single-card prompt routing compares complete decode windows with one batch.
    {
        basalt::model::ShortReadTuner tuner;
        tuner.observe(320, 16, 160, true, 2000); // cold
        tuner.observe(320, 16, 160, true, 600);
        tuner.observe(320, 16, 600, false, 3000);
        tuner.observe(320, 16, 800, false, 1200); // too far from the crossover
        tuner.observe(320, 16, 600, false, 0);
        CHECK(tuner.limit(320) == 320); // wait for both paths
        tuner.observe(320, 16, 600, false, 1920);
        CHECK(tuner.limit(320) == 512); // 32 windows fit in a batch
        tuner.observe(320, 16, 600, false, 1860);
        CHECK(tuner.limit(320) == 512); // ignore a one-window move
        tuner.observe(320, 16, 600, false, 300);
        CHECK(tuner.limit(320) == 160); // bound a downward move
        for (int i = 0; i < 4; ++i) tuner.observe(320, 16, 600, false, 3000);
        CHECK(tuner.limit(320) == 640); // expire old costs and bound an upward move
        // verify stats snapshot, move count, per-path totals, and protocol line formatting
        tuner.record(160, true, 600.0);
        tuner.record(600, false, 1920.0);
        tuner.record(4096, false, 4000.0);
        tuner.record(0, true, 10.0);      // ignored
        tuner.record(100, true, 0.0);     // ignored
        const auto st = tuner.stats(true, 320, 16);
        CHECK(st.auto_on && st.initial == 320 && st.limit == 640 && st.width == 16);
        CHECK(st.moves == 3);
        CHECK(st.win_samples == 2 && st.batch_samples == 4);
        CHECK(std::abs(st.win_best_ms - 60.0) < 1e-6);
        CHECK(std::abs(st.batch_best_ms - 3000.0) < 1e-6);
        CHECK(st.win_reads == 1 && st.win_tokens == 160 && std::abs(st.win_ms - 600.0) < 1e-6);
        CHECK(st.batch_reads == 2 && st.batch_tokens == 4696 && std::abs(st.batch_ms - 5920.0) < 1e-6);
        const std::string line = basalt::protocol::short_read_line(st);
        CHECK(line == "SREAD mode=auto initial=320 limit=640 width=16 moves=3 win_n=2 batch_n=4 "
                      "win_best_ms=60.00 batch_best_ms=3000.00 win_reads=1 win_tok=160 win_ms=600.0 "
                      "batch_reads=2 batch_tok=4696 batch_ms=5920.0\n");
        tuner.reset();
        const auto empty = tuner.stats(false, 0, 16);
        CHECK(empty.limit == 0 && empty.moves == 0 && empty.win_samples == 0 && empty.win_reads == 0);
        const std::string off_line = basalt::protocol::short_read_line(empty);
        CHECK(off_line == "SREAD mode=off initial=0 limit=0 width=16 moves=0 win_n=0 batch_n=0 "
                          "win_reads=0 win_tok=0 win_ms=0.0 batch_reads=0 batch_tok=0 batch_ms=0.0\n");
    }
    const int end = 48, chunks = 8;
    // a stage card 4x slower per layer: the balanced cut leaves it about a fifth of the layers
    {
        StageTuner t(end, 32, true);   // the shares gave it 16 layers
        double total, stage;
        measure(t, t.cut(), end, 0.07, 0.28, chunks, total, stage);
        CHECK(t.observe(t.cut(), chunks, total, stage));
        CHECK(t.cut() >= 36 && t.cut() <= 40);
        const int first = t.cut();
        measure(t, t.cut(), end, 0.07, 0.28, chunks, total, stage);
        t.observe(t.cut(), chunks, total, stage);
        CHECK(std::abs(t.cut() - first) <= 1);   // a second read of the same cards agrees
        // and the pipeline is shorter than at the shares' cut
        CHECK(t.read_ms(end - t.cut(), 0.07, 0.28, chunks) < 0.9 * t.read_ms(16, 0.07, 0.28, chunks));
    }
    // the shares' cut is already the best one: it stays
    {
        StageTuner t(end, 38, true);
        double total, stage;
        measure(t, 38, end, 0.0706, 0.26, chunks, total, stage);
        CHECK(!t.observe(38, chunks, total, stage));
        CHECK(t.cut() == 38);
    }
    // the stage card is faster than the shares thought: it never reads more than the shares gave it
    {
        StageTuner t(end, 38, true);
        double total, stage;
        measure(t, 38, end, 0.07, 0.05, chunks, total, stage);
        t.observe(38, chunks, total, stage);
        CHECK(t.cut() >= 38);
    }
    // matched cards at the half cut keep it
    {
        StageTuner t(end, 24, true);
        double total, stage;
        measure(t, 24, end, 0.07, 0.07, chunks, total, stage);
        t.observe(24, chunks, total, stage);
        CHECK(t.cut() == 24);
    }
    // a card far slower than any share: the tuner disables the split (cut == end) when main alone is shorter
    {
        StageTuner t(end, 32, true);
        double total, stage;
        measure(t, t.cut(), end, 0.05, 0.5, chunks, total, stage);
        CHECK(t.observe(t.cut(), chunks, total, stage));
        CHECK(t.cut() == end);
        CHECK(t.read_ms(0, 0.05, 0.5, chunks) < t.read_ms(1, 0.05, 0.5, chunks));
        CHECK(!t.observe(t.cut(), chunks, total, stage));
    }
    // too few chunks, or a share the user gave: nothing moves
    {
        StageTuner t(end, 32, true);
        CHECK(!t.observe(32, 3, 9000, 8000));
        CHECK(t.cut() == 32);
        StageTuner given(end, 32, false);
        double total, stage;
        measure(given, 32, end, 0.07, 0.28, chunks, total, stage);
        CHECK(!given.observe(32, chunks, total, stage));
        CHECK(given.cut() == 32);
    }
    // the run's rule: the default shares and one stage tune the cut, a given share, more stages or --reproducible keep it
    {
        CHECK(basalt::model::stage_tuning_on(false, 1, false));
        CHECK(!basalt::model::stage_tuning_on(true, 1, false));
        CHECK(!basalt::model::stage_tuning_on(false, 2, false));
        CHECK(!basalt::model::stage_tuning_on(false, 1, true));
        for (const bool repro : {false, true}) {   // the same slow-stage reads move the cut only without --reproducible
            StageTuner t(end, 32, basalt::model::stage_tuning_on(false, 1, repro));
            double total, stage;
            for (const double b : {0.28, 0.5}) {
                measure(t, t.cut(), end, 0.07, b, chunks, total, stage);
                t.observe(t.cut(), chunks, total, stage);
            }
            CHECK(repro ? t.cut() == 32 : t.cut() > 32);
        }
    }
    // link_stage_cuts: symmetric links and bandwidth-limited peers keep the bandwidth cut unchanged
    {
        const std::vector<int> bw = {0, 24};
        CHECK(link_stage_cuts(bw, {0.5, 0.5}, {26.0, 26.0}, end, 2) == bw);
        const std::vector<int> asym_bw = {0, 38};
        CHECK(link_stage_cuts(asym_bw, {0.8, 0.2}, {52.0, 26.0}, end, 2) == asym_bw);
    }
    // link_stage_cuts: failed or missing probes keep the bandwidth cut
    {
        const std::vector<int> bw = {0, 24};
        CHECK(link_stage_cuts(bw, {0.5, 0.5}, {-1.0, 14.0}, end, 2) == bw);
        CHECK(link_stage_cuts(bw, {0.5, 0.5}, {52.0, 0.0}, end, 2) == bw);
    }
    // link_stage_cuts: narrow peer link shrinks layer count proportionally
    {
        // Equal VRAM bandwidth, 4.6x narrower peer link -> ~9 of 48 layers
        const auto c = link_stage_cuts({0, 24}, {0.5, 0.5}, {14.3, 3.1}, end, 2);
        CHECK(c.size() == 2 && c[0] == 0 && c[1] == 39);
        // 10x narrower peer link -> 4 of 48 layers instead of 17
        const auto c2 = link_stage_cuts({0, 31}, {0.65, 0.35}, {52.0, 5.3}, end, 2);
        CHECK(c2.size() == 2 && c2[0] == 0 && c2[1] == 44);
    }
    // link_stage_cuts: extremely narrow peer link (< 2 layers) drops peer to 0 layers (experts-only)
    {
        const auto c = link_stage_cuts({0, 33}, {0.68, 0.32}, {56.0, 1.8}, end, 2);
        CHECK(c.size() == 2 && c[0] == 0 && c[1] == end);
    }
    // link_stage_cuts: 3-card setup drops the extreme narrow peer while keeping a faster peer active
    {
        const auto c = link_stage_cuts({0, 24, 38}, {0.5, 0.3, 0.2}, {52.0, 1.8, 26.0}, end, 2);
        CHECK(c.size() == 3 && c[0] == 0);
        CHECK(c[1] == c[2]);         // card 1 gets 0 layers
        CHECK(c[2] < end);           // card 2 keeps its layers
    }
    if (g_fail == 0) std::printf("stage_tuner_test: ok\n");
    return g_fail == 0 ? 0 : 1;
}
