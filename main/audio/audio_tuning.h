// ai-robot: runtime audio knobs shared by the audio engine, the wake word detector and the
// output task (header-only, no coupling between them).
#pragma once

#include <atomic>
#include <cstdint>

#include <esp_timer.h>

namespace audio_tuning {

// Playback ducking for barge-in: while active, the output task lowers the playback level so the
// user's wake word is not buried under the robot's own voice.
inline std::atomic<int64_t> duck_until_us{0};

inline void RequestDuck(int64_t duration_us) {
    const int64_t until = esp_timer_get_time() + duration_us;
    int64_t current = duck_until_us.load(std::memory_order_relaxed);
    while (current < until &&
           !duck_until_us.compare_exchange_weak(current, until, std::memory_order_relaxed)) {
    }
}

inline bool DuckActive() {
    return esp_timer_get_time() < duck_until_us.load(std::memory_order_relaxed);
}

// Digital microphone gain before the AFE, Q8 (256 = 0 dB). Set by the board (mic sensitivity).
inline std::atomic<int32_t> mic_gain_q8{256};

}  // namespace audio_tuning
