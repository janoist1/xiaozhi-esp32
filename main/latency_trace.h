#pragma once

#include <esp_log.h>
#include <esp_timer.h>
#include <atomic>
#include <charconv>
#include <cstdint>
#include <cstring>
#include <type_traits>

class LatencyTrace {
public:
    enum Event {
        kWakeDetected,
        kButtonPressed,
        kListeningResumed,
        kAudioChannelOpenStart,
        kAudioChannelOpened,
        kListenStartSent,
        kFirstUplinkPacket,
        kTtsStartReceived,
        kFirstDownlinkPacket,
        kFirstPcmToCodec,
        kTtsStop,
        kCount,
    };

    // Capture before event dispatch. Only an accepted start replaces the current turn.
    static void CaptureWake() { wake_.store(Now()); }
    static void CaptureButton() { button_.store(Now()); }

    static void Begin(Event origin) {
        Time start = 0;
        if (origin == kWakeDetected) {
            start = wake_.exchange(0);
        } else if (origin == kButtonPressed) {
            start = button_.exchange(0);
        }
        if (!start) {
            start = Now();
        }
        start_.store(0);
        // Encode an empty slot as the tick before this turn. A delayed compare/exchange
        // from the previous turn then cannot claim a freshly reset slot.
        for (auto& stamp : stamps_) {
            stamp.store(start - 1, std::memory_order_relaxed);
        }
        stamps_[origin].store(start, std::memory_order_relaxed);
        start_.store(start);
    }

    static void ResumeListening() {
        if (start_.load() == 0) {
            Begin(kListeningResumed);
        }
    }

    static void Mark(Event event) {
        const Time start = start_.load();
        Time empty = start - 1;
        if (!start || stamps_[event].load(std::memory_order_relaxed) != empty) {
            return;
        }
        // Ignore the old reply's tail after barge-in and the local listening chime.
        if (((event == kFirstDownlinkPacket || event == kTtsStop) &&
             stamps_[kTtsStartReceived].load() == empty) ||
            (event == kFirstPcmToCodec && stamps_[kFirstDownlinkPacket].load() == empty)) {
            return;
        }
        stamps_[event].compare_exchange_strong(empty, Now());
    }

    static void Report(const char* reason) {
        Time start = start_.load();
        if (!start) {
            return;
        }
        Time times[kCount];
        for (int i = 0; i < kCount; ++i) {
            times[i] = stamps_[i].load();
        }
        if (std::strcmp(reason, "turn") == 0 && times[kTtsStop] == start - 1) {
            return;
        }
        // Retire only the turn we sampled, before writing to the serial port.
        if (!start_.compare_exchange_strong(start, 0)) {
            return;
        }

        // Maximum decimal milliseconds plus the terminator for each timestamp width.
        char ms[kCount][sizeof(Time) == 4 ? 8 : 17] = {};
        for (int i = 0; i < kCount; ++i) {
            if (times[i] == start - 1) {
                ms[i][0] = '-';
            } else {
                std::to_chars(ms[i], ms[i] + sizeof(ms[i]) - 1, (times[i] - start) / 1000);
            }
        }
        // Normal logger: the ROM printf path can interleave with the USB Serial/JTAG console driver.
        ESP_LOGI("LatencyTrace",
                       "LATENCY reason=%s wake=%s button=%s resume=%s open=%s opened=%s listen=%s "
                       "up1=%s tts_start=%s down1=%s pcm1=%s tts_stop=%s",
                       reason, ms[kWakeDetected], ms[kButtonPressed], ms[kListeningResumed],
                       ms[kAudioChannelOpenStart], ms[kAudioChannelOpened], ms[kListenStartSent],
                       ms[kFirstUplinkPacket], ms[kTtsStartReceived], ms[kFirstDownlinkPacket],
                       ms[kFirstPcmToCodec], ms[kTtsStop]);
    }

private:
    // Avoid library locks for 64-bit atomics on 32-bit targets. Unsigned subtraction
    // across a timer wrap is exact for turns shorter than 2^32 us (about 71 minutes).
    using Time = std::conditional_t<std::atomic<int64_t>::is_always_lock_free, int64_t, uint32_t>;
    static Time Now() {
        const Time us = static_cast<Time>(esp_timer_get_time());
        return us == 0 ? 1 : us;  // Zero denotes an inactive trace.
    }

    inline static std::atomic<Time> stamps_[kCount]{};
    inline static std::atomic<Time> start_{0};
    inline static std::atomic<Time> wake_{0};
    inline static std::atomic<Time> button_{0};
};
