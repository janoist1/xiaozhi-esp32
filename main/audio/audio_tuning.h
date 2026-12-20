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

// Uplink chain knobs (microphone -> AFE -> Opus), loaded from NVS (namespace "audio") by the board
// before the audio service starts; see the board's mic_level.cc (UplinkTuning) for keys and ranges.
// The defaults are the r28-r32 behaviour. "live" fields apply at once, "boot" fields at the next AFE
// create (reboot).
struct Uplink {
    std::atomic<int32_t> enc_complexity{0};    // live: Opus complexity 0..10 (encoder reopened)
    std::atomic<int32_t> enc_bitrate_kbps{0};  // live: 0 = auto, else 6..64 kbps
    std::atomic<int32_t> enc_dtx{1};           // live: discontinuous transmission (silence frames)
    std::atomic<int32_t> enc_vbr{1};           // live: variable bitrate
    std::atomic<int32_t> afe_gain_x10{-1};     // boot: AFE output linear gain x10 (1..100); -1 = Kconfig
    std::atomic<int32_t> ns{0};                // boot: noise suppression 0 off, 1 WebRTC
    std::atomic<int32_t> agc{0};               // boot: 0 off, 1 WebRTC AGC
    std::atomic<int32_t> agc_gain_db{9};       // boot: AGC compression gain 0..90 dB
    std::atomic<int32_t> agc_target_dbfs{3};   // boot: AGC target level, -dBFS 0..31
    std::atomic<int32_t> vad_mode{0};          // boot: AFE VAD 0 (least strict)..4
    std::atomic<int32_t> aec_listen{1};        // live: AEC while listening (no playback): 1 on, 0 bypass
    // Bumped when a live field changes; the encoder / AFE task applies it at its next frame.
    std::atomic<uint32_t> encoder_generation{0};
    std::atomic<uint32_t> afe_generation{0};
};
inline Uplink uplink;

// Until when the speaker counts as playing: the AEC reference was above the echo level within
// the last ~250 ms (room reverb). Story pauses stream the microphone only after this.
inline std::atomic<int64_t> speaker_active_until_us{0};

}  // namespace audio_tuning
