// include/basalt/protocol.hpp - the engine's one way to write a protocol line to stdout.
//
// The server reads stdout line by line. A line is built whole and written with one call, so lines from different
// threads never interleave and a line is never split by another. A line made of several pieces (a token list) is
// built into a string first and passed to `emit_text`.
#pragma once

#include <cstdarg>
#include <cstdio>
#include <cstddef>
#include <cstdint>
#include <string>

#include "basalt/core/conversation_memory.hpp"
#include "basalt/log.hpp"
#include "basalt/model/short_read.hpp"
#include "basalt/platform/format_check.hpp"

namespace basalt::protocol {

/// Writes `line` (its newline included) to stdout in one call and flushes.
inline void emit_text(const std::string& line) {
    std::fwrite(line.data(), 1, line.size(), stdout);
    std::fflush(stdout);
}

inline void emit(const char* fmt, ...) BASALT_PRINTF_FORMAT(1, 2);
inline void emit(const char* fmt, ...) {
    std::va_list ap;
    va_start(ap, fmt);
    emit_text(basalt::log::detail::format(fmt, ap));
    va_end(ap);
}

/// `ERR context_overflow prompt=N max_new=M context=C[ slot=S]: <message>`: the prompt and its answer do not fit the
/// context (a slot's own, when `slot` >= 0). The fields are the facts the server reads; the message is for people.
inline std::string context_overflow_line(long long prompt, long long max_new, long long context, int slot = -1) {
    std::string l = "ERR context_overflow prompt=" + std::to_string(prompt) + " max_new=" + std::to_string(max_new) +
                    " context=" + std::to_string(context);
    if (slot >= 0) l += " slot=" + std::to_string(slot);
    l += ": prompt (" + std::to_string(prompt) + " tokens) + max_new (" + std::to_string(max_new) + ") exceeds ";
    l += slot >= 0 ? "slot " + std::to_string(slot) + "'s context (" : "the context (";
    return l + std::to_string(context) + ")\n";
}

/// `ERR context_no_room prompt=N context=C: <message>`: the prompt leaves no room to answer.
inline std::string context_no_room_line(long long prompt, long long context) {
    return "ERR context_no_room prompt=" + std::to_string(prompt) + " context=" + std::to_string(context) +
           ": prompt (" + std::to_string(prompt) + " tokens) leaves no room to answer in the context (" +
           std::to_string(context) + ")\n";
}

/// `ERR context_kv_room prompt=N: <message>`: the KV pool cannot back the prompt's cells and nothing runs that could
/// give room back. `why` is the pool's own reason (the model's, e.g. its elastic KV's figures).
inline std::string context_kv_room_line(long long prompt, const std::string& why) {
    return "ERR context_kv_room prompt=" + std::to_string(prompt) + ": prompt (" + std::to_string(prompt) +
           " tokens) exceeds the context the KV pool has room for (" + why + ")\n";
}

/// The disk tier's figures for the `CONV` line's `disk_*` tail.  `bytes` is this model's files, `counted` every file the
/// budget holds; `streamed` and `kv_in_files` are the writes and reads that took the streamed path, the only way to tell
/// them from the whole-image ones after the fact; the `refused_*` are the writes the store would not take, by gate.
struct DiskFigures {
    uint64_t files = 0, bytes = 0, counted = 0, budget = 0;
    uint64_t written = 0, written_bytes = 0, whole_bytes = 0, read_bytes = 0, restored = 0;
    uint64_t evicted = 0, dropped = 0;
    uint64_t streamed = 0, streamed_bytes = 0, kv_in_files = 0;
    uint64_t refused_budget = 0, refused_volume = 0, refused_queue = 0;
};

/// `CONV parked=N bytes=N retained=N evictions=N dropped=N refused=N[ locked_mib=N lock_skipped_mib=N][ restored=N
/// restored_ms=X][ disk_*]`:
/// the conversation cache's RAM tier and the parkings RAM admission refused since startup, after a park, a refusal or
/// (with `restored` >= 0, the tokens a request got back and the ms it took) a restore; `bytes` is what the tier's
/// budget is charged, so the `retained` K/V counted in it rides along to say how much of it is not a parked
/// conversation, and `dropped` is the `evictions` destroyed rather than handed to the tier below.  With `disk`, the
/// disk tier's own figures since the start, kept apart from the RAM tier's because a write or a restore that went to
/// disk is not the RAM tier's business.  The lock and the park path add their own when asked for: `locked_mib=`,
/// `lock_skipped_mib=` and `refused_no_telemetry=`, `refused_guard=`, `refused_short=`, `not_stored=`, `yield_short=`.
inline std::string conversation_line(size_t parked, size_t bytes, size_t retained, size_t evictions, size_t dropped,
                                     uint64_t refused, long long restored = -1, double restored_ms = 0,
                                     const DiskFigures* disk = nullptr, long long locked_mib = -1,
                                     long long lock_skipped_mib = -1, const core::ParkFigures* park = nullptr) {
    std::string l = "CONV parked=" + std::to_string(parked) + " bytes=" + std::to_string(bytes) +
                    " retained=" + std::to_string(retained) + " evictions=" + std::to_string(evictions) +
                    " dropped=" + std::to_string(dropped) + " refused=" + std::to_string(refused);
    if (locked_mib >= 0) l += " locked_mib=" + std::to_string(locked_mib);
    if (lock_skipped_mib >= 0) l += " lock_skipped_mib=" + std::to_string(lock_skipped_mib);
    if (disk) {
        const auto word = [&l](const char* name, uint64_t v) { l += " disk_"; l += name; l += "=" + std::to_string(v); };
        word("files", disk->files);
        word("bytes", disk->bytes);
        word("counted", disk->counted);
        word("budget", disk->budget);
        word("written", disk->written);
        word("written_bytes", disk->written_bytes);
        word("whole_bytes", disk->whole_bytes);
        word("read_bytes", disk->read_bytes);
        word("restored", disk->restored);
        word("evicted", disk->evicted);
        word("dropped", disk->dropped);
        word("streamed", disk->streamed);
        word("streamed_bytes", disk->streamed_bytes);
        word("kv_in_files", disk->kv_in_files);
        word("refused_budget", disk->refused_budget);
        word("refused_volume", disk->refused_volume);
        word("refused_queue", disk->refused_queue);
    }
    if (park) {
        const auto word = [&l](const char* name, uint64_t v) { l += " "; l += name; l += "=" + std::to_string(v); };
        word("refused_no_telemetry", park->refused_no_telemetry);
        word("refused_guard", park->refused_guard);
        word("refused_short", park->refused_short);
        word("not_stored", park->not_stored);
        word("yield_short", park->yield_short);
    }
    if (restored >= 0) {
        char ms[32];
        std::snprintf(ms, sizeof ms, "%.1f", restored_ms);
        l += " restored=" + std::to_string(restored) + " restored_ms=" + ms;
    }
    return l + "\n";
}

/// `SREAD mode=auto|fixed|off initial=N limit=N width=N moves=N win_n=N batch_n=N[ win_best_ms=X][ batch_best_ms=X]
/// win_reads=N win_tok=N win_ms=X batch_reads=N batch_tok=N batch_ms=X`:
/// the adaptive short-read prompt router's current cutoff, calibration samples, and per-path read totals.
inline std::string short_read_line(const basalt::model::ShortReadStats& s) {
    const char* mode = s.auto_on ? "auto" : (s.limit > 0 ? "fixed" : "off");
    std::string l = std::string("SREAD mode=") + mode + " initial=" + std::to_string(s.initial) +
                    " limit=" + std::to_string(s.limit) + " width=" + std::to_string(s.width) +
                    " moves=" + std::to_string(s.moves) + " win_n=" + std::to_string(s.win_samples) +
                    " batch_n=" + std::to_string(s.batch_samples);
    char buf[32];
    if (s.win_samples > 0) {
        std::snprintf(buf, sizeof buf, "%.2f", s.win_best_ms);
        l += std::string(" win_best_ms=") + buf;
    }
    if (s.batch_samples > 0) {
        std::snprintf(buf, sizeof buf, "%.2f", s.batch_best_ms);
        l += std::string(" batch_best_ms=") + buf;
    }
    std::snprintf(buf, sizeof buf, "%.1f", s.win_ms);
    l += " win_reads=" + std::to_string(s.win_reads) + " win_tok=" + std::to_string(s.win_tokens) + " win_ms=" + buf;
    std::snprintf(buf, sizeof buf, "%.1f", s.batch_ms);
    l += " batch_reads=" + std::to_string(s.batch_reads) + " batch_tok=" + std::to_string(s.batch_tokens) +
         " batch_ms=" + buf;
    return l + "\n";
}

}  // namespace basalt::protocol
