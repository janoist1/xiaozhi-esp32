#include "afe_audio_engine.h"

#include <algorithm>
#include <cassert>
#include <cstring>
#include <string_view>
#include <vector>

#include <esp_heap_caps.h>
#include <esp_log.h>
#include <esp_timer.h>
#include <esp_vadn_models.h>

#include "audio_service.h"
#include "audio_tuning.h"
#include "wake_words/custom_wake_word.h"
#if CONFIG_USE_MICRO_WAKE_WORD
#include <freertos/idf_additions.h>

#include "wake_words/micro_wake_word.h"
#endif

#define TAG "AfeAudioEngine"

#if CONFIG_USE_AUDIO_PROCESSOR
static constexpr bool kUseAfeForVoiceProcessing = true;
#else
static constexpr bool kUseAfeForVoiceProcessing = false;
#endif

AfeAudioEngine::AfeAudioEngine() { event_group_ = xEventGroupCreate(); }

AfeAudioEngine::~AfeAudioEngine() {
#if CONFIG_USE_MICRO_WAKE_WORD
    if (wake_detector_ == WakeDetector::kMicro && processing_task_ != nullptr) {
        xEventGroupSetBits(event_group_, kMicroProcessingStop);
        xEventGroupWaitBits(event_group_, kMicroProcessingStopped, pdFALSE, pdTRUE, portMAX_DELAY);
        // Wait for the worker to finish signaling before freeing its event group.
        std::lock_guard<std::mutex> lock(input_buffer_mutex_);
    }
    micro_wake_word_.reset();
#endif
    custom_wake_word_.reset();
    if (afe_data_ != nullptr) {
        afe_iface_->destroy(afe_data_);
    }
    if (processing_task_stack_ != nullptr) {
        heap_caps_free(processing_task_stack_);
    }
    if (processing_task_buffer_ != nullptr) {
        heap_caps_free(processing_task_buffer_);
    }
    if (wake_word_encode_task_stack_ != nullptr) {
        heap_caps_free(wake_word_encode_task_stack_);
    }
    if (wake_word_encode_task_buffer_ != nullptr) {
        heap_caps_free(wake_word_encode_task_buffer_);
    }
    if (owns_models_ && models_ != nullptr) {
        esp_srmodel_deinit(models_);
    }
    if (event_group_ != nullptr) {
        vEventGroupDelete(event_group_);
    }
}

bool AfeAudioEngine::Initialize(AudioCodec* codec, int frame_duration_ms,
                                srmodel_list_t* models_list) {
    if (afe_data_ != nullptr || (codec_ != nullptr && !kUseAfeForVoiceProcessing &&
                                 wake_detector_ == WakeDetector::kNone)) {
        return true;
    }
    if (codec == nullptr) {
        ESP_LOGE(TAG, "Codec is null");
        return false;
    }

    codec_ = codec;
    frame_samples_ = frame_duration_ms * 16000 / 1000;
    output_buffer_.reserve(frame_samples_);

    if (models_list == nullptr) {
        models_ = esp_srmodel_init("model");
        owns_models_ = models_ != nullptr;
    } else {
        models_ = models_list;
    }

    char* wakenet_model_name = nullptr;
    char* wakenet_model_name_2 = nullptr;
#if CONFIG_USE_MICRO_WAKE_WORD
    if (!micro_wake_word_) {
        auto detector = std::make_unique<MicroWakeWord>();
        if (detector->Initialize(codec_, models_)) {
            for (const auto& phrase : detector->GetWakeWords()) {
                if (phrase.size() > last_detected_wake_word_.capacity()) {
                    last_detected_wake_word_.reserve(phrase.size());
                }
            }
            detector->OnWakeWordDetected([this](const std::string& wake_word) {
                last_detected_wake_word_ = wake_word;
                xEventGroupClearBits(event_group_, kWakeWordEnabled);
                UpdateActiveState();
                if (wake_word_detected_callback_) {
                    wake_word_detected_callback_(wake_word);
                }
            });
            micro_wake_word_ = std::move(detector);
            wake_detector_ = WakeDetector::kMicro;
        } else {
            ESP_LOGE(TAG, "Failed to initialize microWakeWord, trying ESP-SR models");
        }
    }
#endif
    char* multinet_model_name = nullptr;
    if (
#if CONFIG_USE_MICRO_WAKE_WORD
        wake_detector_ != WakeDetector::kMicro &&
#endif
        models_ != nullptr && models_->num > 0) {
        multinet_model_name = esp_srmodel_filter(models_, ESP_MN_PREFIX, nullptr);
        for (int i = 0; i < models_->num; ++i) {
            char* name = models_->model_name[i];
            if (name == nullptr) {
                continue;
            }
            if (strncmp(name, ESP_WN_PREFIX, strlen(ESP_WN_PREFIX)) != 0) {
                ESP_LOGI(TAG, "Model %d: %s", i, name);
                continue;
            }
#if defined(CONFIG_AFE_SINGLE_WAKENET_MODEL) && CONFIG_AFE_SINGLE_WAKENET_MODEL
            // Keep the first WakeNet as a fallback until we find an exact match.
            if (wakenet_model_name == nullptr || strcmp(name, CONFIG_WAKE_WORD_MODEL_ID) == 0) {
                wakenet_model_name = name;
            }
#else
            if (wakenet_model_name == nullptr) {
                wakenet_model_name = name;
            } else if (wakenet_model_name_2 == nullptr) {
                wakenet_model_name_2 = name;
            }
#endif
        }
    }

#if defined(CONFIG_AFE_SINGLE_WAKENET_MODEL) && CONFIG_AFE_SINGLE_WAKENET_MODEL
    if (multinet_model_name == nullptr) {
        if (wakenet_model_name == nullptr) {
            ESP_LOGW(TAG, "No WakeNet model available");
        } else if (strcmp(wakenet_model_name, CONFIG_WAKE_WORD_MODEL_ID) != 0) {
            ESP_LOGW(TAG, "WakeNet model '%s' not found, using the first available model",
                     CONFIG_WAKE_WORD_MODEL_ID);
        }
    }
#endif

    if (multinet_model_name != nullptr) {
        wake_detector_ = WakeDetector::kMultiNet;
        custom_wake_word_ = std::make_unique<CustomWakeWord>();
        custom_wake_word_->OnWakeWordDetected([this](const std::string& wake_word) {
            last_detected_wake_word_ = wake_word;
            xEventGroupClearBits(event_group_, kWakeWordEnabled);
            UpdateActiveState();
            if (wake_word_detected_callback_) {
                wake_word_detected_callback_(wake_word);
            }
        });
        if (!custom_wake_word_->Initialize(codec_, models_)) {
            ESP_LOGE(TAG, "Failed to initialize MultiNet wake-word detector");
            custom_wake_word_.reset();
            wake_detector_ = WakeDetector::kNone;
            return false;
        }
    } else if (wakenet_model_name != nullptr) {
        wake_detector_ = WakeDetector::kWakeNet;
#if CONFIG_SEND_WAKE_WORD_DATA
        if (!wake_word_audio_cache_.Initialize(16000 * 2)) {
            ESP_LOGW(TAG, "Wake-word audio upload disabled: PSRAM cache allocation failed");
        }
#endif
    }

    const bool needs_afe = kUseAfeForVoiceProcessing || wake_detector_ != WakeDetector::kNone;
    if (!needs_afe) {
        ESP_LOGI(TAG, "Initialized as raw engine because AFE features are disabled");
        return true;
    }

    int ref_num = codec_->input_reference() ? 1 : 0;
    std::string input_format;
    for (int i = 0; i < codec_->input_channels() - ref_num; ++i) {
        input_format.push_back('M');
    }
    for (int i = 0; i < ref_num; ++i) {
        input_format.push_back('R');
    }

    char* vad_model_name =
        models_ == nullptr ? nullptr : esp_srmodel_filter(models_, ESP_VADN_PREFIX, nullptr);
#if CONFIG_AFE_AEC_SPEECH_RECOGNITION
    // ai-robot: speech-recognition AEC (linear, no NLP). The full-duplex NLP also wiped out
    // the user's voice during playback, so the wake word could not interrupt the robot.
    constexpr afe_type_t kAfeType = AFE_TYPE_SR;
#if CONFIG_AFE_AEC_SR_HIGH_PERF
    // Longer adaptive filter: less residual echo for the server-side barge-in stream, more CPU.
    constexpr aec_mode_t kAecMode = AEC_MODE_SR_HIGH_PERF;
    constexpr const char* kAfeLabel = "SR (high-perf AEC)";
#else
    constexpr aec_mode_t kAecMode = AEC_MODE_SR_LOW_COST;
    constexpr const char* kAfeLabel = "SR";
#endif
#else
    constexpr afe_type_t kAfeType = AFE_TYPE_FD;
    constexpr aec_mode_t kAecMode = AEC_MODE_FD_LOW_COST;
    constexpr const char* kAfeLabel = "FD";
#endif
    afe_config_t* afe_config =
        afe_config_init(input_format.c_str(), models_, kAfeType, AFE_MODE_LOW_COST);
    if (afe_config == nullptr) {
        ESP_LOGE(TAG, "Failed to create AFE configuration");
        return false;
    }

    afe_config->aec_init = codec_->input_reference();
    afe_config->aec_mode = kAecMode;
#if defined(CONFIG_AFE_AEC_NLP_LEVEL_NORMAL) && CONFIG_AFE_AEC_NLP_LEVEL_NORMAL
    afe_config->aec_nlp_level = AEC_NLP_LEVEL_NORMAL;
#elif defined(CONFIG_AFE_AEC_NLP_LEVEL_AGGR) && CONFIG_AFE_AEC_NLP_LEVEL_AGGR
    afe_config->aec_nlp_level = AEC_NLP_LEVEL_AGGR;
#else
    afe_config->aec_nlp_level = AEC_NLP_LEVEL_VERYAGGR;
#endif
    // ai-robot: NS/AGC/VAD/gain come from audio_tuning::uplink (NVS, remote tuning; the Kconfig
    // values are the fallback), applied here at AFE create (boot).
    auto& uplink = audio_tuning::uplink;
#if defined(CONFIG_AFE_NS_WEBRTC) && CONFIG_AFE_NS_WEBRTC
    afe_config->ns_init = true;
#else
    afe_config->ns_init = uplink.ns.load() == 1;
#endif
    if (afe_config->ns_init) {
        afe_config->afe_ns_mode = AFE_NS_MODE_WEBRTC;
    }
    afe_config->vad_init = kUseAfeForVoiceProcessing;
    afe_config->vad_mode = static_cast<vad_mode_t>(std::clamp(static_cast<int>(uplink.vad_mode.load()), 0, 4));
    afe_config->vad_min_noise_ms = 100;
    if (vad_model_name != nullptr) {
        afe_config->vad_model_name = vad_model_name;
    }
    afe_config->wakenet_init = wake_detector_ == WakeDetector::kWakeNet;
    afe_config->wakenet_model_name = afe_config->wakenet_init ? wakenet_model_name : nullptr;
    afe_config->wakenet_model_name_2 = afe_config->wakenet_init ? wakenet_model_name_2 : nullptr;
    if (afe_config->wakenet_model_name != nullptr) {
        wake_word_model_name_ = afe_config->wakenet_model_name;
        ESP_LOGI(TAG, "Selected WakeNet models: %s, %s", wakenet_model_name,
                 wakenet_model_name_2 ? wakenet_model_name_2 : "none");
        // Keep the phrase list in AFE slot order, excluding unselected models.
        wake_words_.clear();
        for (auto name : {afe_config->wakenet_model_name, afe_config->wakenet_model_name_2}) {
            if (name == nullptr) {
                continue;
            }
            auto words = esp_srmodel_get_wake_words(models_, name);
            if (words == nullptr) {
                continue;
            }
            std::string_view remaining(words);
            while (!remaining.empty()) {
                const auto end = remaining.find(';');
                const auto word = remaining.substr(0, end);
                if (!word.empty()) {
                    wake_words_.emplace_back(word);
                }
                if (end == std::string_view::npos) {
                    break;
                }
                remaining.remove_prefix(end + 1);
            }
        }
    }
#ifdef CONFIG_AFE_LINEAR_GAIN_X10
    // Scales only the AFE output (uplink audio, wake-word upload, external detectors).
    // WakeNet runs inside the AFE before this gain and is not affected.
    afe_config->afe_linear_gain = CONFIG_AFE_LINEAR_GAIN_X10 / 10.0f;
#endif
    if (uplink.afe_gain_x10.load() > 0) {
        afe_config->afe_linear_gain = std::clamp(static_cast<int>(uplink.afe_gain_x10.load()), 1, 100) / 10.0f;
    }
#if CONFIG_AFE_AGC_WEBRTC
    afe_config->agc_init = true;
    afe_config->agc_compression_gain_db = CONFIG_AFE_AGC_COMPRESSION_GAIN_DB;
    afe_config->agc_target_level_dbfs = CONFIG_AFE_AGC_TARGET_LEVEL_DBFS;
#else
    afe_config->agc_init = uplink.agc.load() == 1;
    afe_config->agc_compression_gain_db = std::clamp(static_cast<int>(uplink.agc_gain_db.load()), 0, 90);
    afe_config->agc_target_level_dbfs = std::clamp(static_cast<int>(uplink.agc_target_dbfs.load()), 0, 31);
#endif
    if (afe_config->agc_init) {
        afe_config->agc_mode = AFE_AGC_MODE_WEBRTC;
    }
    afe_config->memory_alloc_mode = AFE_MEMORY_ALLOC_MORE_PSRAM;

    ESP_LOGI(TAG, "Before AFE create: free=%u min=%u largest=%u",
             heap_caps_get_free_size(MALLOC_CAP_INTERNAL),
             heap_caps_get_minimum_free_size(MALLOC_CAP_INTERNAL),
             heap_caps_get_largest_free_block(MALLOC_CAP_INTERNAL));
    afe_iface_ = esp_afe_handle_from_config(afe_config);
    if (afe_iface_ != nullptr) {
        afe_data_ = afe_iface_->create_from_config(afe_config);
    }
    const auto aec_nlp_level = afe_config->aec_nlp_level;
    const float linear_gain = afe_config->afe_linear_gain;
    const bool agc = afe_config->agc_init;
    const char* ns_mode = "off";
    if (afe_config->ns_init) {
        ns_mode = afe_config->afe_ns_mode == AFE_NS_MODE_WEBRTC ? "WebRTC" : "NSNet";
    }
    afe_config_free(afe_config);

    if (afe_iface_ == nullptr || afe_data_ == nullptr) {
        ESP_LOGE(TAG, "Failed to create FD AFE instance");
        afe_iface_ = nullptr;
        afe_data_ = nullptr;
        return false;
    }

    if (wake_detector_ == WakeDetector::kWakeNet) {
        afe_iface_->disable_wakenet(afe_data_);
    }
    if (codec_->input_reference()) {
        afe_iface_->disable_aec(afe_data_);
    }
    afe_iface_->print_pipeline(afe_data_);

#if CONFIG_USE_MICRO_WAKE_WORD
    if (wake_detector_ == WakeDetector::kMicro) {
        const auto status = xTaskCreateWithCaps(
            [](void* arg) {
                auto* engine = static_cast<AfeAudioEngine*>(arg);
                engine->ProcessingTask();
                {
                    std::lock_guard<std::mutex> lock(engine->input_buffer_mutex_);
                    xEventGroupSetBits(engine->event_group_, kMicroProcessingStopped);
                }
                vTaskDeleteWithCaps(nullptr);
            },
            "audio_afe", kMicroProcessingTaskStackSize, this, 3, &processing_task_,
            MALLOC_CAP_SPIRAM | MALLOC_CAP_8BIT);
        if (status != pdPASS) {
            processing_task_ = nullptr;
        }
    } else
#endif
    {
        if (processing_task_stack_ == nullptr) {
            processing_task_stack_ = static_cast<StackType_t*>(
                heap_caps_malloc(kProcessingTaskStackSize, MALLOC_CAP_SPIRAM));
        }
        if (processing_task_buffer_ == nullptr) {
            processing_task_buffer_ = static_cast<StaticTask_t*>(
                heap_caps_malloc(sizeof(StaticTask_t), MALLOC_CAP_INTERNAL));
        }
        if (processing_task_stack_ == nullptr || processing_task_buffer_ == nullptr) {
            ESP_LOGE(TAG, "Failed to allocate AFE processing task memory");
            afe_iface_->destroy(afe_data_);
            afe_data_ = nullptr;
            afe_iface_ = nullptr;
            return false;
        }

        processing_task_ = xTaskCreateStatic(
            [](void* arg) {
                auto* engine = static_cast<AfeAudioEngine*>(arg);
                engine->ProcessingTask();
                vTaskDelete(nullptr);
            },
            "audio_afe", kProcessingTaskStackSize, this, 3, processing_task_stack_,
            processing_task_buffer_);
    }
    if (processing_task_ == nullptr) {
        ESP_LOGE(TAG, "Failed to create AFE processing task, internal free=%u largest=%u",
                 heap_caps_get_free_size(MALLOC_CAP_INTERNAL),
                 heap_caps_get_largest_free_block(MALLOC_CAP_INTERNAL));
        afe_iface_->destroy(afe_data_);
        afe_data_ = nullptr;
        afe_iface_ = nullptr;
        return false;
    }

    const char* detector = wake_detector_ == WakeDetector::kWakeNet
                               ? "WakeNet"
                               : (wake_detector_ == WakeDetector::kMultiNet ? "MultiNet" : "none");
#if CONFIG_USE_MICRO_WAKE_WORD
    if (wake_detector_ == WakeDetector::kMicro) {
        detector = "microWakeWord";
    }
#endif
    ESP_LOGI(TAG, "Initialized %s AFE, detector: %s, AEC NLP: %s, NS: %s, gain: %.1f, AGC: %s, feed: %d, fetch: %d",
             kAfeLabel, detector, aec_get_nlp_string(aec_nlp_level), ns_mode, linear_gain, agc ? "WebRTC" : "off",
             afe_iface_->get_feed_chunksize(afe_data_), afe_iface_->get_fetch_chunksize(afe_data_));
    ESP_LOGI(TAG, "After AFE create: free=%u min=%u largest=%u",
             heap_caps_get_free_size(MALLOC_CAP_INTERNAL),
             heap_caps_get_minimum_free_size(MALLOC_CAP_INTERNAL),
             heap_caps_get_largest_free_block(MALLOC_CAP_INTERNAL));
    return true;
}

#if CONFIG_USE_MICRO_WAKE_WORD
// ai-robot: the last input channel is the AEC reference (what the speaker plays). Its mean
// absolute level marks echo; the hangover bridges gaps between words.
void AfeAudioEngine::UpdateEchoState(const std::vector<int16_t>& data) {
    const int channels = codec_->input_channels();
    if (channels < 2 || data.size() < static_cast<size_t>(channels)) {
        return;
    }
    constexpr int32_t kEchoRefLevel = 60;         // mean |sample|, about -55 dBFS
    constexpr int64_t kEchoHangoverUs = 600000;
    int64_t sum = 0;
    size_t count = 0;
    for (size_t i = channels - 1; i < data.size(); i += channels) {
        sum += data[i] < 0 ? -static_cast<int32_t>(data[i]) : data[i];
        ++count;
    }
    if (count > 0 && sum / static_cast<int64_t>(count) > kEchoRefLevel) {
        const int64_t now_us = esp_timer_get_time();
        echo_until_us_.store(now_us + kEchoHangoverUs, std::memory_order_relaxed);
        constexpr int64_t kSpeakerTailUs = 250000;
        audio_tuning::speaker_active_until_us.store(now_us + kSpeakerTailUs, std::memory_order_relaxed);
    }

    // ai-robot diagnostics: raw input levels while the speaker plays. A clipped mic (ADC at full
    // scale) makes the echo non-linear, and no AEC mode can cancel it. Feed runs on one task.
    static int64_t window_start_us = 0;
    static int32_t mic_peak = 0, ref_peak = 0;
    static int64_t mic_sum = 0, ref_sum = 0;
    static uint32_t mic_clipped = 0, samples = 0;
    const int64_t now = esp_timer_get_time();
    if (now >= echo_until_us_.load(std::memory_order_relaxed)) {
        samples = 0;  // only playback time counts
        window_start_us = now;
        return;
    }
    for (size_t i = 0; i + channels - 1 < data.size(); i += channels) {
        const int32_t mic = data[i] < 0 ? -static_cast<int32_t>(data[i]) : data[i];
        const int32_t ref = data[i + channels - 1] < 0 ? -static_cast<int32_t>(data[i + channels - 1])
                                                        : data[i + channels - 1];
        mic_peak = mic > mic_peak ? mic : mic_peak;
        ref_peak = ref > ref_peak ? ref : ref_peak;
        mic_sum += mic;
        ref_sum += ref;
        mic_clipped += mic >= 32000;
        ++samples;
    }
    if (samples > 0 && now - window_start_us >= 2000000) {
        ESP_LOGI(TAG, "echo input 2s: mic peak=%ld mean=%ld clipped=%lu (%.2f%%) | ref peak=%ld mean=%ld",
                 (long)mic_peak, (long)(mic_sum / samples), (unsigned long)mic_clipped,
                 100.0f * mic_clipped / samples, (long)ref_peak, (long)(ref_sum / samples));
        auto& stats = audio_tuning::echo_input;
        stats.mic_peak.store(mic_peak, std::memory_order_relaxed);
        stats.mic_mean.store(static_cast<int32_t>(mic_sum / samples), std::memory_order_relaxed);
        stats.clipped_x100.store(static_cast<int32_t>(10000ULL * mic_clipped / samples), std::memory_order_relaxed);
        stats.ref_peak.store(ref_peak, std::memory_order_relaxed);
        stats.ref_mean.store(static_cast<int32_t>(ref_sum / samples), std::memory_order_relaxed);
        stats.updated_us.store(now, std::memory_order_relaxed);
        mic_peak = ref_peak = 0;
        mic_sum = ref_sum = 0;
        mic_clipped = samples = 0;
        window_start_us = now;
    }
}
#endif

void AfeAudioEngine::Feed(std::vector<int16_t>&& data) {
    // ai-robot: digital mic sensitivity (board setting) on the microphone channels only.
    if (const int32_t gain = audio_tuning::mic_gain_q8.load(std::memory_order_relaxed); gain != 256) {
        const int channels = codec_->input_channels();
        const int mics = channels - (codec_->input_reference() ? 1 : 0);
        for (size_t i = 0; i < data.size(); ++i) {
            if (static_cast<int>(i % channels) >= mics) continue;
            const int32_t v = (static_cast<int32_t>(data[i]) * gain) >> 8;
            data[i] = static_cast<int16_t>(v > 32767 ? 32767 : (v < -32768 ? -32768 : v));
        }
    }
#if CONFIG_USE_MICRO_WAKE_WORD
    if (wake_detector_ == WakeDetector::kMicro && codec_->input_reference()) {
        UpdateEchoState(data);
    }
#endif
    EventBits_t bits = xEventGroupGetBits(event_group_);
    if ((bits & kVoiceProcessingEnabled) && !kUseAfeForVoiceProcessing) {
        OutputRawAudio(data);
    }
    if (afe_data_ == nullptr || (bits & kAfeActive) == 0) {
        return;
    }

    std::lock_guard<std::mutex> lock(input_buffer_mutex_);
    if ((xEventGroupGetBits(event_group_) & kAfeActive) == 0) {
        return;
    }
    input_buffer_.insert(input_buffer_.end(), data.begin(), data.end());
    size_t chunk_size = afe_iface_->get_feed_chunksize(afe_data_) * codec_->input_channels();
    while (input_buffer_.size() >= chunk_size) {
        afe_iface_->feed(afe_data_, input_buffer_.data());
        input_buffer_.erase(input_buffer_.begin(), input_buffer_.begin() + chunk_size);
    }
}

void AfeAudioEngine::EnableWakeWordDetection(bool enable) {
    if (!HasWakeWord()) {
        return;
    }

    // WakeNet enable/disable on the AFE instance is applied by ProcessingTask
    // (see ApplyAfeControls), driven by the kWakeWordEnabled bit.
    if (enable) {
#if CONFIG_USE_MICRO_WAKE_WORD
        if (wake_detector_ == WakeDetector::kMicro) {
            micro_wake_word_->Start();
        }
#endif
        if (wake_detector_ == WakeDetector::kMultiNet) {
            custom_wake_word_->Start();
        }
        xEventGroupSetBits(event_group_, kWakeWordEnabled);
    } else {
        xEventGroupClearBits(event_group_, kWakeWordEnabled);
#if CONFIG_USE_MICRO_WAKE_WORD
        if (wake_detector_ == WakeDetector::kMicro) {
            micro_wake_word_->Stop();
        }
#endif
        if (wake_detector_ == WakeDetector::kMultiNet) {
            custom_wake_word_->Stop();
        }
    }
    UpdateActiveState();
}

void AfeAudioEngine::EnableVoiceProcessing(bool enable) {
    if (enable) {
        xEventGroupSetBits(event_group_, kVoiceProcessingEnabled);
    } else {
        xEventGroupClearBits(event_group_, kVoiceProcessingEnabled);
        is_speaking_ = false;
    }
    UpdateActiveState();
}

void AfeAudioEngine::EnableDeviceAec(bool enable) {
    device_aec_enabled_.store(enable);
    if (enable && (codec_ == nullptr || !codec_->input_reference())) {
        ESP_LOGW(TAG, "Device AEC requires a playback reference channel");
    }
    UpdateAecState();
}

bool AfeAudioEngine::HasWakeWord() const { return wake_detector_ != WakeDetector::kNone; }

std::vector<std::string> AfeAudioEngine::GetWakeWords() const {
#if CONFIG_USE_MICRO_WAKE_WORD
    if (wake_detector_ == WakeDetector::kMicro) {
        return micro_wake_word_->GetWakeWords();
    }
#endif
    return custom_wake_word_ ? custom_wake_word_->GetWakeWords() : wake_words_;
}

std::string AfeAudioEngine::GetWakeWordModelName() const {
    // Expose the WakeNet id only when WakeNet is the active detector. When the
    // model list carries a MultiNet model it takes precedence, and the startup
    // hint must fall back to the phrases MultiNet reports instead of
    // advertising a WakeNet phrase the device does not answer to.
    return wake_detector_ == WakeDetector::kWakeNet ? wake_word_model_name_ : std::string{};
}

bool AfeAudioEngine::IsWakeWordDetectionEnabled() const {
    return event_group_ != nullptr && (xEventGroupGetBits(event_group_) & kWakeWordEnabled) != 0;
}

bool AfeAudioEngine::IsVoiceProcessingEnabled() const {
    return event_group_ != nullptr &&
           (xEventGroupGetBits(event_group_) & kVoiceProcessingEnabled) != 0;
}

size_t AfeAudioEngine::GetFeedSize() const {
    return afe_data_ == nullptr ? frame_samples_ : afe_iface_->get_feed_chunksize(afe_data_);
}

void AfeAudioEngine::OnWakeWordDetected(
    std::function<void(const std::string& wake_word)> callback) {
    wake_word_detected_callback_ = std::move(callback);
}

void AfeAudioEngine::OnOutput(std::function<void(std::vector<int16_t>&& data)> callback) {
    output_callback_ = std::move(callback);
}

void AfeAudioEngine::OnVadStateChange(std::function<void(bool speaking)> callback) {
    vad_state_change_callback_ = std::move(callback);
}

void AfeAudioEngine::UpdateActiveState() {
    EventBits_t bits = xEventGroupGetBits(event_group_);
    const bool afe_active =
        afe_data_ != nullptr && ((bits & kWakeWordEnabled) ||
                                 (kUseAfeForVoiceProcessing && (bits & kVoiceProcessingEnabled)));
    if (afe_active) {
        xEventGroupSetBits(event_group_, kAfeActive);
    } else {
        xEventGroupClearBits(event_group_, kAfeActive);
        control_generation_.fetch_add(1);
        std::lock_guard<std::mutex> lock(input_buffer_mutex_);
        input_buffer_.clear();
        if (afe_data_ != nullptr) {
            // Don't call reset_buffer() here: this runs in the main task while
            // ProcessingTask may be inside fetch_with_delay() on the same AFE
            // instance, and a concurrent reset corrupts the ring buffer state.
            // Defer the reset to ProcessingTask, which owns the fetch side.
            reset_pending_ = true;
        }
    }
    if ((bits & kVoiceProcessingEnabled) == 0) {
        // output_buffer_ is owned by the task that produces output frames,
        // so let that task clear it instead of racing with it here.
        output_reset_pending_ = true;
    }
    afe_control_dirty_ = true;
}

void AfeAudioEngine::UpdateAecState() {
    if (afe_data_ == nullptr || codec_ == nullptr || !codec_->input_reference()) {
        return;
    }
    afe_control_dirty_ = true;
}

void AfeAudioEngine::ApplyAfeControls() {
    EventBits_t bits = xEventGroupGetBits(event_group_);
    if (wake_detector_ == WakeDetector::kWakeNet) {
        if (bits & kWakeWordEnabled) {
            afe_iface_->enable_wakenet(afe_data_);
        } else {
            afe_iface_->disable_wakenet(afe_data_);
        }
    }
    if (codec_->input_reference()) {
        bool enable_aec = (bits & kWakeWordEnabled) ||
                          (device_aec_enabled_.load() && (bits & kVoiceProcessingEnabled));
        // ai-robot: no barge-in, so the microphone is not sent while the speaker plays; while
        // listening the AEC only sees a silent reference and can be bypassed (aec_listen 0).
        if ((bits & kVoiceProcessingEnabled) && audio_tuning::uplink.aec_listen.load() == 0) {
            enable_aec = false;
        }
        if (enable_aec) {
            afe_iface_->enable_aec(afe_data_);
        } else {
            afe_iface_->disable_aec(afe_data_);
        }
    }
}

void AfeAudioEngine::ApplyPendingReset() {
    if (!reset_pending_.exchange(false)) {
        return;
    }
    // Discard audio recorded before (re)activation. Holding input_buffer_mutex_
    // serializes the reset against Feed(); fetch/reset both run in this task.
    std::lock_guard<std::mutex> lock(input_buffer_mutex_);
    input_buffer_.clear();
    afe_iface_->reset_buffer(afe_data_);
}

void AfeAudioEngine::ProcessingTask() {
#if CONFIG_USE_MICRO_WAKE_WORD
    const bool micro = wake_detector_ == WakeDetector::kMicro;
    // Bound the fetch wait so destruction can stop and join the microWakeWord task.
    const TickType_t fetch_wait = micro ? pdMS_TO_TICKS(250) : portMAX_DELAY;
#endif
    while (true) {
#if CONFIG_USE_MICRO_WAKE_WORD
        if (micro) {
            const auto bits = xEventGroupWaitBits(event_group_, kAfeActive | kMicroProcessingStop,
                                                  pdFALSE, pdFALSE, portMAX_DELAY);
            if (bits & kMicroProcessingStop) {
                return;
            }
        } else
#endif
        {
            xEventGroupWaitBits(event_group_, kAfeActive, pdFALSE, pdTRUE, portMAX_DELAY);
        }
        ApplyPendingReset();
        if ((xEventGroupGetBits(event_group_) & kAfeActive) == 0) {
            continue;
        }
        const uint32_t tuning_generation = audio_tuning::uplink.afe_generation.load();
        if (afe_control_dirty_.exchange(false) || tuning_generation != applied_tuning_generation_) {
            applied_tuning_generation_ = tuning_generation;
            // WakeNet/AEC toggles are not safe against a concurrent fetch,
            // so they are applied here, in the task that owns the fetch side.
            ApplyAfeControls();
        }
        const uint32_t generation = control_generation_.load();
#if CONFIG_USE_MICRO_WAKE_WORD
        auto* result = afe_iface_->fetch_with_delay(afe_data_, fetch_wait);
#else
        auto* result = afe_iface_->fetch_with_delay(afe_data_, portMAX_DELAY);
#endif
        if (generation != control_generation_.load() ||
            (xEventGroupGetBits(event_group_) & kAfeActive) == 0) {
            // A disable/re-enable may make an old blocked fetch return after the
            // AFE is active again. Reset immediately and never process that frame.
            ApplyPendingReset();
            continue;
        }
        if (result == nullptr || result->ret_value == ESP_FAIL) {
            if (result != nullptr) {
                ESP_LOGW(TAG, "AFE fetch failed: %d", result->ret_value);
            }
            continue;
        }

        // ai-robot: make-up gain after the AEC (board setting, see audio_tuning.h), lower while
        // the speaker plays; ramped over one fetch (~32 ms) when it changes.
        {
            bool playing = false;
#if CONFIG_USE_MICRO_WAKE_WORD
            playing = esp_timer_get_time() < echo_until_us_.load(std::memory_order_relaxed);
#endif
            const int32_t target = (playing ? audio_tuning::post_gain_playback_q8 : audio_tuning::post_gain_q8)
                                       .load(std::memory_order_relaxed);
            static int32_t current = 256;
            if (target != 256 || current != 256) {
                auto* pcm = reinterpret_cast<int16_t*>(result->data);
                const size_t count = result->data_size / sizeof(int16_t);
                const int32_t start = current;
                for (size_t i = 0; i < count; ++i) {
                    const int32_t gain = start + static_cast<int32_t>((int64_t)(target - start) * (int64_t)(i + 1) / (int64_t)count);
                    const int32_t v = (static_cast<int32_t>(pcm[i]) * gain) >> 8;
                    pcm[i] = static_cast<int16_t>(v > 32767 ? 32767 : (v < -32768 ? -32768 : v));
                }
                current = target;
            }
        }

        EventBits_t bits = xEventGroupGetBits(event_group_);
        if (bits & kWakeWordEnabled) {
            HandleWakeWordResult(result);
        }
        if (kUseAfeForVoiceProcessing && (bits & kVoiceProcessingEnabled)) {
            HandleVoiceResult(result);
        }
    }
}

void AfeAudioEngine::HandleWakeWordResult(const afe_fetch_result_t* result) {
#if CONFIG_USE_MICRO_WAKE_WORD
    if (wake_detector_ == WakeDetector::kMicro) {
        const bool echo = esp_timer_get_time() < echo_until_us_.load(std::memory_order_relaxed);
        micro_wake_word_->SetEchoActive(echo);
        micro_wake_word_->FeedMono(result->data, result->data_size / sizeof(int16_t));
        return;
    }
#endif
    if (wake_detector_ == WakeDetector::kMultiNet) {
        custom_wake_word_->FeedMono(result->data, result->data_size / sizeof(int16_t));
        return;
    }

#if CONFIG_SEND_WAKE_WORD_DATA
    wake_word_audio_cache_.Store(result->data, result->data_size / sizeof(int16_t));
#endif
    if (result->wakeup_state != WAKENET_DETECTED) {
        return;
    }

#if defined(CONFIG_AFE_SINGLE_WAKENET_MODEL) && CONFIG_AFE_SINGLE_WAKENET_MODEL
    // A single model can contain multiple phrases. ESP-SR numbers them from one.
    const int index = result->wake_word_index;
#else
    const int index = result->wakenet_model_index;
#endif
    if (index < 1 || index > static_cast<int>(wake_words_.size())) {
        ESP_LOGE(TAG, "Invalid WakeNet index: %d", index);
        return;
    }

    last_detected_wake_word_ = wake_words_[index - 1];
    xEventGroupClearBits(event_group_, kWakeWordEnabled);
    // UpdateActiveState marks the AFE controls dirty; the next loop iteration
    // of ProcessingTask disables WakeNet via ApplyAfeControls.
    UpdateActiveState();
    if (wake_word_detected_callback_) {
        wake_word_detected_callback_(last_detected_wake_word_);
    }
}

void AfeAudioEngine::HandleVoiceResult(const afe_fetch_result_t* result) {
    if (output_reset_pending_.exchange(false)) {
        output_buffer_.clear();
    }
    if (vad_state_change_callback_) {
        if (result->vad_state == VAD_SPEECH && !is_speaking_) {
            is_speaking_ = true;
            vad_state_change_callback_(true);
        } else if (result->vad_state == VAD_SILENCE && is_speaking_) {
            is_speaking_ = false;
            vad_state_change_callback_(false);
        }
    }
    if (!output_callback_) {
        return;
    }

    size_t samples = result->data_size / sizeof(int16_t);
    output_buffer_.insert(output_buffer_.end(), result->data, result->data + samples);
    while (output_buffer_.size() >= static_cast<size_t>(frame_samples_)) {
        if (output_buffer_.size() == static_cast<size_t>(frame_samples_)) {
            output_callback_(std::move(output_buffer_));
            output_buffer_.clear();
            output_buffer_.reserve(frame_samples_);
        } else {
            output_callback_(std::vector<int16_t>(output_buffer_.begin(),
                                                  output_buffer_.begin() + frame_samples_));
            output_buffer_.erase(output_buffer_.begin(), output_buffer_.begin() + frame_samples_);
        }
    }
}

void AfeAudioEngine::OutputRawAudio(const std::vector<int16_t>& data) {
    if (!output_callback_ || codec_ == nullptr) {
        return;
    }
    if (output_reset_pending_.exchange(false)) {
        output_buffer_.clear();
    }
    const size_t channels = codec_->input_channels();
    if (channels <= 1) {
        output_buffer_.insert(output_buffer_.end(), data.begin(), data.end());
    } else {
        for (size_t i = 0; i < data.size(); i += channels) {
            output_buffer_.push_back(data[i]);
        }
    }
    while (output_buffer_.size() >= static_cast<size_t>(frame_samples_)) {
        output_callback_(
            std::vector<int16_t>(output_buffer_.begin(), output_buffer_.begin() + frame_samples_));
        output_buffer_.erase(output_buffer_.begin(), output_buffer_.begin() + frame_samples_);
    }
}

void AfeAudioEngine::EncodeWakeWordData() {
#if CONFIG_USE_MICRO_WAKE_WORD
    if (wake_detector_ == WakeDetector::kMicro) {
        micro_wake_word_->EncodeWakeWordData();
        return;
    }
#endif
    if (wake_detector_ == WakeDetector::kMultiNet) {
        custom_wake_word_->EncodeWakeWordData();
        return;
    }
    if (wake_detector_ != WakeDetector::kWakeNet) {
        return;
    }

    const size_t stack_size = 4096 * 6;
    wake_word_opus_.clear();
    if (wake_word_encode_task_stack_ == nullptr) {
        wake_word_encode_task_stack_ =
            static_cast<StackType_t*>(heap_caps_malloc(stack_size, MALLOC_CAP_SPIRAM));
        assert(wake_word_encode_task_stack_ != nullptr);
    }
    if (wake_word_encode_task_buffer_ == nullptr) {
        wake_word_encode_task_buffer_ =
            static_cast<StaticTask_t*>(heap_caps_malloc(sizeof(StaticTask_t), MALLOC_CAP_INTERNAL));
        assert(wake_word_encode_task_buffer_ != nullptr);
    }

    wake_word_encode_task_ = xTaskCreateStatic(
        [](void* arg) {
            auto* engine = static_cast<AfeAudioEngine*>(arg);
            auto start_time = esp_timer_get_time();
            esp_opus_enc_config_t opus_enc_cfg = AS_OPUS_ENC_CONFIG();
            void* encoder_handle = nullptr;
            auto ret =
                esp_opus_enc_open(&opus_enc_cfg, sizeof(esp_opus_enc_config_t), &encoder_handle);
            if (encoder_handle == nullptr) {
                ESP_LOGE(TAG, "Failed to create wake-word encoder: %d", ret);
            } else {
                int frame_size = 0;
                int outbuf_size = 0;
                ret = esp_opus_enc_get_frame_size(encoder_handle, &frame_size, &outbuf_size);
                frame_size /= static_cast<int>(sizeof(int16_t));
                if (ret != ESP_AUDIO_ERR_OK || frame_size <= 0 || outbuf_size <= 0) {
                    ESP_LOGE(TAG, "Invalid wake-word frame size: ret=%d, samples=%d, output=%d",
                             ret, frame_size, outbuf_size);
                } else {
                    int packets = 0;
                    std::vector<int16_t> input(frame_size);
                    esp_audio_enc_in_frame_t in = {};
                    esp_audio_enc_out_frame_t out = {};

                    const size_t cached_samples = engine->wake_word_audio_cache_.Size();
                    for (size_t offset = 0;
                         offset + static_cast<size_t>(frame_size) <= cached_samples;
                         offset += frame_size) {
                        if (engine->wake_word_audio_cache_.Read(offset, input.data(), frame_size) !=
                            static_cast<size_t>(frame_size)) {
                            break;
                        }
                        std::vector<uint8_t> opus_buf(outbuf_size);
                        in.buffer = reinterpret_cast<uint8_t*>(input.data());
                        in.len = frame_size * sizeof(int16_t);
                        out.buffer = opus_buf.data();
                        out.len = outbuf_size;
                        out.encoded_bytes = 0;
                        ret = esp_opus_enc_process(encoder_handle, &in, &out);
                        if (ret == ESP_AUDIO_ERR_OK) {
                            std::lock_guard<std::mutex> lock(engine->wake_word_mutex_);
                            engine->wake_word_opus_.emplace_back(
                                opus_buf.data(), opus_buf.data() + out.encoded_bytes);
                            engine->wake_word_cv_.notify_all();
                            ++packets;
                        } else {
                            ESP_LOGE(TAG, "Failed to encode wake-word audio: %d", ret);
                        }
                    }
                    ESP_LOGI(TAG, "Encoded wake word into %d packets in %ld ms", packets,
                             static_cast<long>((esp_timer_get_time() - start_time) / 1000));
                }
            }

            engine->wake_word_audio_cache_.Clear();
            if (encoder_handle != nullptr) {
                esp_opus_enc_close(encoder_handle);
            }
            {
                std::lock_guard<std::mutex> lock(engine->wake_word_mutex_);
                engine->wake_word_opus_.emplace_back();
                engine->wake_word_cv_.notify_all();
            }
            vTaskDelete(nullptr);
        },
        "encode_wake_word", stack_size, this, 2, wake_word_encode_task_stack_,
        wake_word_encode_task_buffer_);
}

bool AfeAudioEngine::GetWakeWordOpus(std::vector<uint8_t>& opus) {
#if CONFIG_USE_MICRO_WAKE_WORD
    if (wake_detector_ == WakeDetector::kMicro) {
        return micro_wake_word_->GetWakeWordOpus(opus);
    }
#endif
    if (wake_detector_ == WakeDetector::kMultiNet) {
        return custom_wake_word_->GetWakeWordOpus(opus);
    }
    if (wake_detector_ != WakeDetector::kWakeNet) {
        return false;
    }
    std::unique_lock<std::mutex> lock(wake_word_mutex_);
    wake_word_cv_.wait(lock, [this]() { return !wake_word_opus_.empty(); });
    opus.swap(wake_word_opus_.front());
    wake_word_opus_.pop_front();
    return !opus.empty();
}
