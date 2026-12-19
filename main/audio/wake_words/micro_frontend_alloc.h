#ifndef MICRO_FRONTEND_ALLOC_H
#define MICRO_FRONTEND_ALLOC_H

#include <esp_heap_caps.h>
#include <stdlib.h>

// Force-included only by the microWakeWord frontend's C sources. IDF's free()
// can release memory from any heap, including buffers allocated by these calls.
static inline void* micro_frontend_malloc(size_t size) {
    return heap_caps_malloc(size, MALLOC_CAP_SPIRAM | MALLOC_CAP_8BIT);
}

static inline void* micro_frontend_calloc(size_t count, size_t size) {
    return heap_caps_calloc(count, size, MALLOC_CAP_SPIRAM | MALLOC_CAP_8BIT);
}

#define malloc micro_frontend_malloc
#define calloc micro_frontend_calloc

#endif
