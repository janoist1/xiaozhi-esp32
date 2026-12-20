// ai-robot: runtime audio knobs shared by the audio engine and the board (header-only).
#pragma once

#include <atomic>
#include <cstdint>

namespace audio_tuning {

// Digital microphone gain before the AFE, Q8 (256 = 0 dB). Set by the board (mic sensitivity).
inline std::atomic<int32_t> mic_gain_q8{256};

}  // namespace audio_tuning
