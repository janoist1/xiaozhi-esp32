#ifndef MICRO_WAKE_WORD_MODELS_H
#define MICRO_WAKE_WORD_MODELS_H

#include <cstddef>
#include <cstdint>

struct MicroWakeWordModel {
    const char* name;
    const uint8_t* tflite_start;
    const uint8_t* tflite_end;
    const uint8_t* json_start;
    const uint8_t* json_end;
};

extern const MicroWakeWordModel kMicroWakeWordModels[];
extern const size_t kMicroWakeWordModelCount;

#endif
