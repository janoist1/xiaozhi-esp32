// ai-robot: runtime audio knobs shared by the audio engine and the board (header-only).
#pragma once

#include <atomic>
#include <cstdint>

namespace audio_tuning {

// Digital microphone gain before the AFE, Q8 (256 = 0 dB). Set by the board (mic sensitivity).
inline std::atomic<int32_t> mic_gain_q8{256};

// Digital gain on the AFE output (after the AEC), Q8. Makes up for a lower analog mic gain, so
// the echo canceller sees an unclipped microphone while listening levels stay as they were.
inline std::atomic<int32_t> post_gain_q8{256};
// The same while the speaker plays (echo state). Lower, so the residual echo is not driven into
// clipping in the uplink/wake-word stream; it scales the user's voice the same way, so the
// speech-to-echo ratio does not change, only the distortion goes. Ramped, no clicks.
inline std::atomic<int32_t> post_gain_playback_q8{256};

// Last 2 s window of raw input while the speaker played (the "echo input 2s" log), for remote
// tuning. clipped_x100 = percent of mic samples >= 32000, times 100. updated_us 0 = none yet.
struct EchoInputStats {
    std::atomic<int32_t> mic_peak{0}, mic_mean{0}, clipped_x100{0}, ref_peak{0}, ref_mean{0};
    std::atomic<int64_t> updated_us{0};
};
inline EchoInputStats echo_input;

// Until when the speaker counts as playing: the AEC reference was above the echo level within
// the last ~250 ms (room reverb). Story pauses stream the microphone only after this.
inline std::atomic<int64_t> speaker_active_until_us{0};

}  // namespace audio_tuning
