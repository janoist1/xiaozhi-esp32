#ifndef MICRO_WAKE_WORD_H
#define MICRO_WAKE_WORD_H

#include <atomic>
#include <memory>
#include <mutex>

#include "wake_word.h"

class MicroWakeWord : public WakeWord {
public:
    MicroWakeWord();
    ~MicroWakeWord() override;

    bool Initialize(AudioCodec* codec, srmodel_list_t* models_list) override;
    void Feed(const std::vector<int16_t>& data) override;
    void FeedMono(const int16_t* data, size_t samples);
    // ai-robot barge-in: while the speaker plays, each model uses min(cutoff, echo cutoff).
    // The AEC/NLP suppresses double talk, so the user's wake word scores lower then.
    void SetEchoActive(bool active) { echo_active_.store(active, std::memory_order_relaxed); }
    static void SetEchoCutoffPercent(int percent);
    static int GetEchoCutoffPercent();
    void OnWakeWordDetected(std::function<void(const std::string&)> callback) override;
    void Start() override;
    void Stop() override;
    size_t GetFeedSize() override;
    void EncodeWakeWordData() override;
    bool GetWakeWordOpus(std::vector<uint8_t>& opus) override;
    const std::string& GetLastDetectedWakeWord() const override;
    std::vector<std::string> GetWakeWords() const override;

private:
    struct State;
    std::unique_ptr<State> state_;
    std::mutex feed_mutex_;
    std::atomic<bool> running_{false};
    std::atomic<bool> echo_active_{false};
    static std::atomic<int> echo_cutoff_percent_;
    std::atomic<const std::string*> last_detected_wake_word_{nullptr};
    std::function<void(const std::string&)> wake_word_detected_callback_;

    void FeedSamples(const int16_t* data, size_t samples, size_t channels);
    void ProcessStep();
};

#endif
