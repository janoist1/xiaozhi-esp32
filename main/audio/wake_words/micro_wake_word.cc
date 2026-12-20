#include "micro_wake_word.h"
#include "audio_tuning.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <limits>
#include <new>
#include <utility>

#include <esp_heap_caps.h>
#include <esp_log.h>
#include <esp_timer.h>
#include <cJSON.h>
#include <freertos/FreeRTOS.h>
#include <freertos/task.h>
#include <frontend.h>
#include <frontend_util.h>
#include <sdkconfig.h>
#include <tensorflow/lite/micro/micro_interpreter.h>
#include <tensorflow/lite/micro/micro_mutable_op_resolver.h>
#include <tensorflow/lite/micro/micro_resource_variable.h>
// esp-tflite-micro 1.4.x moved the schema header under micro/.
#if __has_include(<tensorflow/lite/micro/schema/schema_generated.h>)
#include <tensorflow/lite/micro/schema/schema_generated.h>
#else
#include <tensorflow/lite/schema/schema_generated.h>
#endif

#include "micro_wake_word_models.h"

#if CONFIG_SEND_WAKE_WORD_DATA
#include <freertos/idf_additions.h>
#include <condition_variable>
#include <deque>

#include "audio_service.h"
#include "wake_word_audio_cache.h"
#endif

namespace {

constexpr char kTag[] = "MicroWakeWord";
constexpr int kSampleRate = 16000;
constexpr int kFeatureStepMs = 10;
constexpr int kFeatureChannels = 40;
constexpr size_t kStepSamples = kSampleRate * kFeatureStepMs / 1000;
constexpr uint32_t kPsramCaps = MALLOC_CAP_SPIRAM | MALLOC_CAP_8BIT;
constexpr size_t kArenaAlignment = 16;
// The allocator and resource-variable factories assume space for their arena metadata.
constexpr size_t kMinArenaSize = 2048;
constexpr int kResourceVariables = 20;
#if CONFIG_MICRO_WAKE_WORD_TIMING_LOG
constexpr int64_t kLogIntervalUs = 30 * 1000 * 1000;
#endif

struct HeapFree {
    void operator()(void* ptr) const { heap_caps_free(ptr); }
};

template <typename T>
using PsramBuffer = std::unique_ptr<T[], HeapFree>;

template <typename T>
struct PsramDestroy {
    void operator()(T* ptr) const {
        ptr->~T();
        heap_caps_free(ptr);
    }
};

template <typename T, typename... Args>
std::unique_ptr<T, PsramDestroy<T>> MakePsramObject(Args&&... args) {
    void* memory = heap_caps_malloc(sizeof(T), kPsramCaps);
    return std::unique_ptr<T, PsramDestroy<T>>(
        memory ? ::new (memory) T(std::forward<Args>(args)...) : nullptr);
}

using OpResolver = tflite::MicroMutableOpResolver<20>;

bool RegisterOps(OpResolver& resolver) {
    return resolver.AddCallOnce() == kTfLiteOk && resolver.AddVarHandle() == kTfLiteOk &&
           resolver.AddReshape() == kTfLiteOk && resolver.AddReadVariable() == kTfLiteOk &&
           resolver.AddStridedSlice() == kTfLiteOk && resolver.AddConcatenation() == kTfLiteOk &&
           resolver.AddAssignVariable() == kTfLiteOk && resolver.AddConv2D() == kTfLiteOk &&
           resolver.AddMul() == kTfLiteOk && resolver.AddAdd() == kTfLiteOk &&
           resolver.AddMean() == kTfLiteOk && resolver.AddFullyConnected() == kTfLiteOk &&
           resolver.AddLogistic() == kTfLiteOk && resolver.AddQuantize() == kTfLiteOk &&
           resolver.AddDepthwiseConv2D() == kTfLiteOk && resolver.AddAveragePool2D() == kTfLiteOk &&
           resolver.AddMaxPool2D() == kTfLiteOk && resolver.AddPad() == kTfLiteOk &&
           resolver.AddPack() == kTfLiteOk && resolver.AddSplitV() == kTfLiteOk;
}

bool ReadPositiveInteger(const cJSON* object, const char* field, size_t& value) {
    const auto* item = cJSON_GetObjectItemCaseSensitive(object, field);
    if (!cJSON_IsNumber(item) || item->valueint <= 0 || item->valuedouble != item->valueint) {
        return false;
    }
    value = item->valueint;
    return true;
}

struct StreamingModel {
    std::string phrase;
    float cutoff = 0;
    PsramBuffer<uint8_t> arena;
    std::unique_ptr<tflite::MicroInterpreter, PsramDestroy<tflite::MicroInterpreter>> interpreter;
    TfLiteTensor* input = nullptr;
    TfLiteTensor* output = nullptr;
    size_t stride = 0;
    size_t feature_count = 0;

    PsramBuffer<float> probabilities;
    size_t window_size = 0;
    size_t window_position = 0;
    size_t window_count = 0;
    double probability_sum = 0;
    bool invoke_error_logged = false;

#if CONFIG_MICRO_WAKE_WORD_TIMING_LOG
    struct {
        unsigned count = 0;
        int64_t total_us = 0;
        int64_t max_us = 0;
        float peak_mean = 0;
    } timing;
#endif

    bool Initialize(const MicroWakeWordModel& embedded, const OpResolver& resolver);
    bool AllocateInterpreter(const tflite::Model* model, const OpResolver& resolver,
                             size_t arena_size);
    void ClearWindow();
    bool ProcessFeatures(const int8_t* features, float& mean, float limit);
    int64_t echo_candidate_log_us = 0;  // ai-robot: rate limit for barge-in score logs
};

bool StreamingModel::Initialize(const MicroWakeWordModel& embedded, const OpResolver& resolver) {
    std::unique_ptr<cJSON, decltype(&cJSON_Delete)> manifest(
        cJSON_ParseWithLength(reinterpret_cast<const char*>(embedded.json_start),
                              embedded.json_end - embedded.json_start),
        cJSON_Delete);
    const auto* wake_word = cJSON_GetObjectItemCaseSensitive(manifest.get(), "wake_word");
    const auto* micro = cJSON_GetObjectItemCaseSensitive(manifest.get(), "micro");
    const auto* probability = cJSON_GetObjectItemCaseSensitive(micro, "probability_cutoff");
    size_t arena_size = 0;
    size_t step_ms = 0;
    if (!cJSON_IsString(wake_word) || wake_word->valuestring[0] == '\0' || !cJSON_IsObject(micro) ||
        !cJSON_IsNumber(probability) ||
        !(probability->valuedouble >= 0 && probability->valuedouble <= 1) ||
        !ReadPositiveInteger(micro, "tensor_arena_size", arena_size) ||
        !ReadPositiveInteger(micro, "sliding_window_size", window_size) ||
        !ReadPositiveInteger(micro, "feature_step_size", step_ms) || step_ms != kFeatureStepMs ||
        window_size > std::numeric_limits<size_t>::max() / sizeof(float)) {
        ESP_LOGE(kTag, "%s: invalid microWakeWord manifest (feature_step_size must be %d ms)",
                 embedded.name, kFeatureStepMs);
        return false;
    }
    phrase = wake_word->valuestring;
    cutoff = CONFIG_MICRO_WAKE_WORD_CUTOFF_OVERRIDE == 0
                 ? static_cast<float>(probability->valuedouble)
                 : CONFIG_MICRO_WAKE_WORD_CUTOFF_OVERRIDE / 100.0f;

    flatbuffers::Verifier verifier(embedded.tflite_start,
                                   embedded.tflite_end - embedded.tflite_start);
    if (!tflite::VerifyModelBuffer(verifier)) {
        ESP_LOGE(kTag, "%s: invalid TFLite FlatBuffer", embedded.name);
        return false;
    }
    const auto* model = tflite::GetModel(embedded.tflite_start);
    if (model->version() != TFLITE_SCHEMA_VERSION || model->subgraphs() == nullptr ||
        model->subgraphs()->size() == 0) {
        ESP_LOGE(kTag, "%s: unsupported TFLite schema or empty graph", embedded.name);
        return false;
    }

    if (!AllocateInterpreter(model, resolver, arena_size)) {
        ESP_LOGW(kTag, "%s: allocation failed with %zu B arena, retrying at 1.5x", embedded.name,
                 arena_size);
        arena_size += arena_size / 2;
        if (!AllocateInterpreter(model, resolver, arena_size)) {
            ESP_LOGE(kTag, "%s: could not initialize with %zu B arena", embedded.name, arena_size);
            return false;
        }
    }

    if (interpreter->inputs_size() != 1 || interpreter->outputs_size() != 1) {
        ESP_LOGE(kTag, "%s: expected one input and one output tensor", embedded.name);
        return false;
    }
    input = interpreter->input(0);
    output = interpreter->output(0);
    if (input == nullptr || input->type != kTfLiteInt8 || input->data.int8 == nullptr ||
        input->dims == nullptr || input->dims->size != 3 || input->dims->data[0] != 1 ||
        input->dims->data[1] <= 0 || input->dims->data[2] != kFeatureChannels ||
        input->bytes % kFeatureChannels != 0 ||
        input->bytes / kFeatureChannels != static_cast<size_t>(input->dims->data[1]) ||
        output == nullptr || output->bytes != 1 || output->data.raw == nullptr ||
        (output->type != kTfLiteUInt8 && output->type != kTfLiteInt8) ||
        !std::isfinite(output->params.scale) || output->params.scale <= 0) {
        ESP_LOGE(kTag, "%s: expected int8 [1, stride, 40] input and a quantized scalar output",
                 embedded.name);
        return false;
    }
    stride = input->dims->data[1];
    probabilities.reset(
        static_cast<float*>(heap_caps_malloc(window_size * sizeof(float), kPsramCaps)));
    if (!probabilities) {
        ESP_LOGE(kTag, "%s: could not allocate probability window in PSRAM", embedded.name);
        return false;
    }
    ESP_LOGI(kTag, "%s: phrase='%s', stride=%zu, window=%zu, cutoff=%.3f, arena=%zu/%zu B",
             embedded.name, phrase.c_str(), stride, window_size, cutoff,
             interpreter->arena_used_bytes(), arena_size);
    return true;
}

bool StreamingModel::AllocateInterpreter(const tflite::Model* model, const OpResolver& resolver,
                                         size_t arena_size) {
    interpreter.reset();
    arena.reset();
    if (arena_size < kMinArenaSize) {
        return false;
    }
    const size_t allocation_size = (arena_size + kArenaAlignment - 1) & ~(kArenaAlignment - 1);
    arena.reset(static_cast<uint8_t*>(
        heap_caps_aligned_alloc(kArenaAlignment, allocation_size, kPsramCaps)));
    if (!arena) {
        return false;
    }
    // Both factories construct their objects inside this PSRAM arena.
    auto* allocator = tflite::MicroAllocator::Create(arena.get(), arena_size);
    if (allocator == nullptr) {
        return false;
    }
    auto* variables = tflite::MicroResourceVariables::Create(allocator, kResourceVariables);
    if (variables == nullptr) {
        return false;
    }
    interpreter = MakePsramObject<tflite::MicroInterpreter>(model, resolver, allocator, variables);
    return interpreter && interpreter->AllocateTensors() == kTfLiteOk;
}

void StreamingModel::ClearWindow() {
    window_position = 0;
    window_count = 0;
    probability_sum = 0;
}

bool StreamingModel::ProcessFeatures(const int8_t* features, float& mean, float limit) {
    // The persistent input tensor itself buffers the stride's feature slices.
    std::memcpy(input->data.int8 + feature_count * kFeatureChannels, features, kFeatureChannels);
    if (++feature_count != stride) {
        return false;
    }
    feature_count = 0;

#if CONFIG_MICRO_WAKE_WORD_TIMING_LOG
    const int64_t start = esp_timer_get_time();
#endif
    const TfLiteStatus status = interpreter->Invoke();
#if CONFIG_MICRO_WAKE_WORD_TIMING_LOG
    const int64_t elapsed = esp_timer_get_time() - start;
    ++timing.count;
    timing.total_us += elapsed;
    timing.max_us = std::max(timing.max_us, elapsed);
#endif
    if (status != kTfLiteOk) {
        if (!invoke_error_logged) {
            ESP_LOGE(kTag, "%s: Invoke failed (%d)", phrase.c_str(), status);
            invoke_error_logged = true;
        }
        ClearWindow();
        return false;
    }

    const int32_t quantized =
        output->type == kTfLiteUInt8 ? output->data.uint8[0] : output->data.int8[0];
    const float probability = std::clamp(
        (static_cast<float>(quantized) - output->params.zero_point) * output->params.scale, 0.0f,
        1.0f);
    if (window_count == window_size) {
        probability_sum -= probabilities[window_position];
    } else {
        ++window_count;
    }
    probabilities[window_position] = probability;
    probability_sum += probability;
    window_position = (window_position + 1) % window_size;
    if (window_count != window_size) {
        return false;
    }

    mean = static_cast<float>(probability_sum / window_size);
#if CONFIG_MICRO_WAKE_WORD_TIMING_LOG
    timing.peak_mean = std::max(timing.peak_mean, mean);
#endif
    return mean > limit;
}

#if CONFIG_SEND_WAKE_WORD_DATA

constexpr size_t kCacheSamples = 2 * kSampleRate;
constexpr size_t kEncoderStackSize = 4096 * 6;

struct WakeWordUpload {
    std::mutex mutex;
    std::condition_variable cv;
    std::array<PsramBuffer<int16_t>, 2> pcm;
    size_t pending_slot = 0;
    size_t pending_samples = 0;
    uint32_t generation = 0;
    std::deque<std::vector<uint8_t>> packets;
    bool encoding = false;
    bool shutdown = false;

    bool Initialize(const std::shared_ptr<WakeWordUpload>& upload);
    void Run();
    void Encode(int16_t* samples, size_t count, uint32_t job);
};

bool WakeWordUpload::Initialize(const std::shared_ptr<WakeWordUpload>& upload) {
    for (auto& buffer : pcm) {
        buffer.reset(
            static_cast<int16_t*>(heap_caps_malloc(kCacheSamples * sizeof(int16_t), kPsramCaps)));
        if (!buffer) {
            return false;
        }
    }
    // Keep the worker's snapshot and packet queue alive until it has exited.
    auto* context = new (std::nothrow) std::shared_ptr<WakeWordUpload>(upload);
    if (context == nullptr) {
        return false;
    }
    if (xTaskCreateWithCaps(
            [](void* arg) {
                {
                    std::unique_ptr<std::shared_ptr<WakeWordUpload>> upload(
                        static_cast<std::shared_ptr<WakeWordUpload>*>(arg));
                    (*upload)->Run();
                }
                vTaskDeleteWithCaps(nullptr);
            },
            "encode_wake_word", kEncoderStackSize, context, 2, nullptr, kPsramCaps) != pdPASS) {
        delete context;
        return false;
    }
    return true;
}

void WakeWordUpload::Run() {
    std::unique_lock<std::mutex> lock(mutex);
    for (;;) {
        cv.wait(lock, [this]() { return pending_samples != 0 || shutdown; });
        if (shutdown) {
            return;
        }
        // A later wake event can replace the queued snapshot while this slot is in use.
        auto* samples = pcm[pending_slot].get();
        pending_slot = 1 - pending_slot;
        const auto count = std::exchange(pending_samples, 0);
        const auto job = generation;
        lock.unlock();
        Encode(samples, count, job);
        lock.lock();
        if (job == generation) {
            encoding = false;
        }
        cv.notify_all();
    }
}

void WakeWordUpload::Encode(int16_t* samples, size_t sample_count, uint32_t job) {
    const auto start = esp_timer_get_time();
    esp_opus_enc_config_t config = AS_OPUS_ENC_CONFIG();
    void* encoder = nullptr;
    auto status = esp_opus_enc_open(&config, sizeof(config), &encoder);
    if (encoder == nullptr) {
        ESP_LOGE(kTag, "Failed to create wake-word encoder: %d", status);
        return;
    }

    int frame_bytes = 0;
    int packet_bytes = 0;
    status = esp_opus_enc_get_frame_size(encoder, &frame_bytes, &packet_bytes);
    if (status != ESP_AUDIO_ERR_OK || frame_bytes <= 0 || packet_bytes <= 0 ||
        frame_bytes % sizeof(int16_t) != 0) {
        ESP_LOGE(kTag, "Invalid wake-word Opus frame size: %d, status=%d", frame_bytes, status);
        esp_opus_enc_close(encoder);
        return;
    }

    const size_t frame_samples = frame_bytes / sizeof(int16_t);
    std::vector<uint8_t> packet(packet_bytes);
    size_t count = 0;
    for (size_t offset = 0; offset + frame_samples <= sample_count; offset += frame_samples) {
        esp_audio_enc_in_frame_t in = {};
        in.buffer = reinterpret_cast<uint8_t*>(samples + offset);
        in.len = frame_bytes;
        esp_audio_enc_out_frame_t out = {};
        out.buffer = packet.data();
        out.len = packet.size();
        status = esp_opus_enc_process(encoder, &in, &out);
        if (status != ESP_AUDIO_ERR_OK) {
            ESP_LOGE(kTag, "Failed to encode wake-word audio: %d", status);
            continue;
        }
        std::lock_guard<std::mutex> lock(mutex);
        if (shutdown || job != generation) {
            break;
        }
        packets.emplace_back(packet.begin(), packet.begin() + out.encoded_bytes);
        ++count;
        cv.notify_all();
    }
    esp_opus_enc_close(encoder);
    ESP_LOGI(kTag, "Encoded wake word into %zu packets in %lld ms", count,
             static_cast<long long>((esp_timer_get_time() - start) / 1000));
}

#endif

}  // namespace

struct MicroWakeWord::State {
    struct FrontendBuffers {
        FrontendState frontend{};
        std::array<int16_t, kStepSamples> samples;
        std::array<int8_t, kFeatureChannels> features;
        ~FrontendBuffers() { FrontendFreeStateContents(&frontend); }
    };

    size_t channels = 1;
    size_t sample_count = 0;
    std::unique_ptr<FrontendBuffers, PsramDestroy<FrontendBuffers>> frontend;
    std::unique_ptr<OpResolver, PsramDestroy<OpResolver>> resolver;
    std::vector<StreamingModel> models;
#if CONFIG_SEND_WAKE_WORD_DATA
    WakeWordAudioCache audio_cache;
    std::shared_ptr<WakeWordUpload> upload;
#endif
#if CONFIG_MICRO_WAKE_WORD_TIMING_LOG
    int64_t frontend_us = 0;
    unsigned frontend_steps = 0;
    unsigned echo_steps = 0;
    PsramBuffer<char> log;
    size_t log_size = 0;

    void ResetTiming();
    void LogTiming();
#endif
};

MicroWakeWord::MicroWakeWord() = default;

MicroWakeWord::~MicroWakeWord() {
#if CONFIG_SEND_WAKE_WORD_DATA
    if (state_ && state_->upload) {
        auto& upload = *state_->upload;
        std::lock_guard<std::mutex> lock(upload.mutex);
        upload.shutdown = true;
        upload.cv.notify_all();
    }
#endif
}

bool MicroWakeWord::Initialize(AudioCodec* codec, srmodel_list_t*) {
    if (state_) {
        return true;
    }
    if (codec == nullptr || codec->input_channels() <= 0) {
        return false;
    }

    auto state = std::make_unique<State>();
    state->channels = codec->input_channels();
    state->frontend = MakePsramObject<State::FrontendBuffers>();
    state->resolver = MakePsramObject<OpResolver>();
    if (!state->frontend || !state->resolver || !RegisterOps(*state->resolver)) {
        ESP_LOGE(kTag, "Could not allocate frontend or register TFLite Micro ops");
        return false;
    }

    FrontendConfig config;
    FrontendFillConfigWithDefaults(&config);
    config.window.size_ms = 30;
    config.window.step_size_ms = kFeatureStepMs;
    config.filterbank.num_channels = kFeatureChannels;
    config.filterbank.lower_band_limit = 125.0f;
    config.filterbank.upper_band_limit = 7500.0f;
    config.noise_reduction.smoothing_bits = 10;
    config.noise_reduction.even_smoothing = 0.025f;
    config.noise_reduction.odd_smoothing = 0.06f;
    config.noise_reduction.min_signal_remaining = 0.05f;
    config.pcan_gain_control.enable_pcan = 1;
    config.pcan_gain_control.strength = 0.95f;
    config.pcan_gain_control.offset = 80.0f;
    config.pcan_gain_control.gain_bits = 21;
    config.log_scale.enable_log = 1;
    config.log_scale.scale_shift = 6;
    if (!FrontendPopulateState(&config, &state->frontend->frontend, kSampleRate)) {
        ESP_LOGE(kTag, "Could not initialize the microWakeWord frontend");
        return false;
    }

    state->models.resize(kMicroWakeWordModelCount);
    for (size_t i = 0; i < state->models.size(); ++i) {
        if (!state->models[i].Initialize(kMicroWakeWordModels[i], *state->resolver)) {
            return false;
        }
    }
#if CONFIG_MICRO_WAKE_WORD_TIMING_LOG
    state->log_size = 1;
    for (const auto& model : state->models) {
        state->log_size += model.phrase.size() + 128;
    }
    state->ResetTiming();
    ESP_LOGI(kTag, "Timing log enabled, every %d s of detector activity",
             static_cast<int>(kLogIntervalUs / 1000000));
    state->log.reset(static_cast<char*>(heap_caps_malloc(state->log_size, kPsramCaps)));
    if (!state->log) {
        ESP_LOGE(kTag, "Could not allocate timing log buffer");
        return false;
    }
#endif
#if CONFIG_SEND_WAKE_WORD_DATA
    if (state->audio_cache.Initialize(kCacheSamples)) {
        auto upload = std::make_shared<WakeWordUpload>();
        if (upload->Initialize(upload)) {
            state->upload = std::move(upload);
        }
    }
    if (!state->upload) {
        ESP_LOGW(kTag, "Wake-word audio upload disabled: allocation failed");
    }
#endif
    state_ = std::move(state);
    return true;
}

void MicroWakeWord::OnWakeWordDetected(std::function<void(const std::string&)> callback) {
    wake_word_detected_callback_ = std::move(callback);
}

void MicroWakeWord::Start() {
    std::lock_guard<std::mutex> lock(feed_mutex_);
    if (!state_ || running_) {
        return;
    }
    FrontendReset(&state_->frontend->frontend);
    state_->sample_count = 0;
    for (auto& model : state_->models) {
        model.feature_count = 0;
        model.ClearWindow();
        if (model.interpreter->Reset() != kTfLiteOk) {
            ESP_LOGE(kTag, "%s: failed to reset streaming state", model.phrase.c_str());
        }
    }
#if CONFIG_SEND_WAKE_WORD_DATA
    state_->audio_cache.Clear();
#endif
    // The timing window is not reset here: frequent re-enables of wake-word detection
    // could keep restarting a wall-clock window so the log never printed.
    running_ = true;
}

void MicroWakeWord::Stop() {
    running_ = false;
    std::lock_guard<std::mutex> lock(feed_mutex_);
    if (state_) {
        state_->sample_count = 0;
    }
}

void MicroWakeWord::Feed(const std::vector<int16_t>& data) {
    if (state_) {
        FeedSamples(data.data(), data.size(), state_->channels);
    }
}

void MicroWakeWord::FeedMono(const int16_t* data, size_t samples) { FeedSamples(data, samples, 1); }

void MicroWakeWord::FeedSamples(const int16_t* data, size_t samples, size_t channels) {
    if (!state_ || data == nullptr || samples < channels) {
        return;
    }
    std::lock_guard<std::mutex> lock(feed_mutex_);
    auto& count = state_->sample_count;
    auto& carry = state_->frontend->samples;
    size_t frames = samples / channels;
    while (running_ && frames > 0) {
        const size_t take = std::min(frames, carry.size() - count);
        if (channels == 1) {
            std::memcpy(carry.data() + count, data, take * sizeof(int16_t));
        } else {
            for (size_t i = 0; i < take; ++i) {
                carry[count + i] = data[i * channels];
            }
        }
        count += take;
        data += take * channels;
        frames -= take;
        if (count == carry.size()) {
            count = 0;
            ProcessStep();
        }
    }
}

void MicroWakeWord::ProcessStep() {
    auto& buffers = *state_->frontend;
#if CONFIG_SEND_WAKE_WORD_DATA
    if (state_->upload) {
        state_->audio_cache.Store(buffers.samples.data(), buffers.samples.size());
    }
#endif
#if CONFIG_MICRO_WAKE_WORD_TIMING_LOG
    const int64_t start = esp_timer_get_time();
#endif
    size_t consumed = 0;
    const auto output = FrontendProcessSamples(&buffers.frontend, buffers.samples.data(),
                                               buffers.samples.size(), &consumed);
    // Warm-up takes three steps. After that each step yields one slice.
    const bool ready = consumed == kStepSamples && output.size == kFeatureChannels;
    if (ready) {
        for (size_t i = 0; i < buffers.features.size(); ++i) {
            const int32_t feature =
                ((static_cast<int32_t>(output.values[i]) * 256) + 333) / 666 - 128;
            buffers.features[i] = static_cast<int8_t>(std::clamp<int32_t>(feature, -128, 127));
        }
    }
#if CONFIG_MICRO_WAKE_WORD_TIMING_LOG
    state_->frontend_us += esp_timer_get_time() - start;
    ++state_->frontend_steps;
#endif
    if (ready) {
        const std::string* detected = nullptr;
        float detected_mean = 0.0f;
        const bool echo = echo_active_.load(std::memory_order_relaxed);
        const float echo_cutoff = echo_cutoff_percent_.load(std::memory_order_relaxed) / 100.0f;
#if CONFIG_MICRO_WAKE_WORD_TIMING_LOG
        state_->echo_steps += echo ? 1 : 0;
#endif
        for (auto& model : state_->models) {
            float mean = 0;
            const float limit =
                echo && echo_cutoff > 0.0f ? std::min(model.cutoff, echo_cutoff) : model.cutoff;
            const bool hit = model.ProcessFeatures(buffers.features.data(), mean, limit);
            if (echo && mean >= 0.10f) {
                // The wake word is starting under the robot's voice: duck playback so the
                // rest of it (or the next try) gets through. Also barge-in tuning data in the log.
                audio_tuning::RequestDuck(2500000);
                const int64_t now = esp_timer_get_time();
                if (hit || now - model.echo_candidate_log_us >= 500000) {
                    model.echo_candidate_log_us = now;
                    ESP_LOGI(kTag, "echo score '%s' mean=%.3f limit=%.3f", model.phrase.c_str(),
                             mean, limit);
                }
            }
            if (hit && mean > detected_mean) {
                detected = &model.phrase;
                detected_mean = mean;
            }
        }
        if (detected && running_.exchange(false)) {
            for (auto& model : state_->models) {
                model.ClearWindow();
            }
            last_detected_wake_word_ = detected;
            ESP_LOGI(kTag, "Detected '%s', window mean=%.3f%s", detected->c_str(), detected_mean,
                     echo ? " (during playback)" : "");
            if (wake_word_detected_callback_) {
                wake_word_detected_callback_(*detected);
            }
        }
    }
#if CONFIG_MICRO_WAKE_WORD_TIMING_LOG
    state_->LogTiming();
#endif
}

#if CONFIG_MICRO_WAKE_WORD_TIMING_LOG
void MicroWakeWord::State::ResetTiming() {
    frontend_us = 0;
    frontend_steps = 0;
    echo_steps = 0;
    for (auto& model : models) {
        model.timing = {};
    }
}

void MicroWakeWord::State::LogTiming() {
    // 100 frontend steps per second of fed audio; wall time would also count idle gaps.
    if (static_cast<int64_t>(frontend_steps) < kLogIntervalUs / (kFeatureStepMs * 1000)) {
        return;
    }
    size_t offset = 0;
    log[0] = '\0';
    for (const auto& model : models) {
        const auto& timing = model.timing;
        const double average =
            timing.count ? static_cast<double>(timing.total_us) / timing.count : 0;
        const int length = std::snprintf(
            log.get() + offset, log_size - offset, " | %s avg=%.1f us max=%lld us n=%u peak=%.3f",
            model.phrase.c_str(), average, static_cast<long long>(timing.max_us), timing.count,
            timing.peak_mean);
        if (length < 0 || static_cast<size_t>(length) >= log_size - offset) {
            break;
        }
        offset += length;
    }
    const double average = frontend_steps ? static_cast<double>(frontend_us) / frontend_steps : 0;
    ESP_LOGI(kTag,
             "Frontend %.1f us/10 ms, echo=%u%%, audio_afe stack HWM=%u B, internal heap=%zu/%zu B "
             "free/min%s",
             average, frontend_steps ? echo_steps * 100 / frontend_steps : 0,
             static_cast<unsigned>(uxTaskGetStackHighWaterMark(nullptr)),
             heap_caps_get_free_size(MALLOC_CAP_INTERNAL),
             heap_caps_get_minimum_free_size(MALLOC_CAP_INTERNAL), log.get());
    ResetTiming();
}
#endif

size_t MicroWakeWord::GetFeedSize() { return kStepSamples; }

std::atomic<int> MicroWakeWord::echo_cutoff_percent_{CONFIG_MICRO_WAKE_WORD_ECHO_CUTOFF};

void MicroWakeWord::SetEchoCutoffPercent(int percent) {
    echo_cutoff_percent_.store(std::clamp(percent, 0, 99), std::memory_order_relaxed);
    ESP_LOGI(kTag, "echo (barge-in) cutoff: %d%%", GetEchoCutoffPercent());
}

int MicroWakeWord::GetEchoCutoffPercent() {
    return echo_cutoff_percent_.load(std::memory_order_relaxed);
}

const std::string& MicroWakeWord::GetLastDetectedWakeWord() const {
    static const std::string empty;
    const auto* phrase = last_detected_wake_word_.load();
    return phrase ? *phrase : empty;
}

std::vector<std::string> MicroWakeWord::GetWakeWords() const {
    std::vector<std::string> words;
    if (state_) {
        words.reserve(state_->models.size());
        for (const auto& model : state_->models) {
            words.push_back(model.phrase);
        }
    }
    return words;
}

void MicroWakeWord::EncodeWakeWordData() {
#if CONFIG_SEND_WAKE_WORD_DATA
    if (!state_ || !state_->upload) {
        return;
    }
    auto& upload = *state_->upload;
    std::lock_guard<std::mutex> lock(upload.mutex);
    ++upload.generation;
    upload.packets.clear();
    {
        std::lock_guard<std::mutex> feed_lock(feed_mutex_);
        upload.pending_samples =
            state_->audio_cache.Read(0, upload.pcm[upload.pending_slot].get(), kCacheSamples);
        state_->audio_cache.Clear();
    }
    upload.encoding = upload.pending_samples != 0;
    upload.cv.notify_all();
#endif
}

bool MicroWakeWord::GetWakeWordOpus(std::vector<uint8_t>& opus) {
#if CONFIG_SEND_WAKE_WORD_DATA
    if (state_ && state_->upload) {
        auto& upload = *state_->upload;
        std::unique_lock<std::mutex> lock(upload.mutex);
        upload.cv.wait(lock, [&upload]() { return !upload.packets.empty() || !upload.encoding; });
        if (!upload.packets.empty()) {
            opus.swap(upload.packets.front());
            upload.packets.pop_front();
            return true;
        }
    }
#endif
    opus.clear();
    return false;
}
