#include <stdint.h>
#include <omp.h>
#include <string.h>
#include <sys/mman.h>
#include <unistd.h>
#include "weights.h"

// Store 32 blocks of 32 weights as sixteen planes of packed FP16 pairs.
void citron_bf16_planes(const ggml_bf16_t *src, ggml_fp16_t *dest, size_t count) {
    float block[1024];
    ggml_fp16_t half[1024];
    for (size_t i = 0; i < count; i += 1024) {
        ggml_bf16_to_fp32_row(src + i, block, 1024);
        ggml_fp32_to_fp16_row(block, half, 1024);
        for (int lane = 0; lane < 32; lane++)
            for (int pair = 0; pair < 16; pair++)
                memcpy(dest + i + (pair * 32 + lane) * 2, half + lane * 32 + pair * 2, 2 * sizeof(*half));
    }
}

// File-backed embedding rows share the OS page cache with the model loader.
void *citron_map_weights(int fd, size_t bytes) {
    void *base = mmap(NULL, bytes, PROT_READ, MAP_PRIVATE, fd, 0);
    return base == MAP_FAILED ? NULL : base;
}
void citron_unmap_weights(void *base, size_t bytes) { munmap(base, bytes); }

// Start reading rows that are not in the page cache. File reads overlap
// across rows; large batches also spread the system calls over threads.
static void advise_rows(const uint8_t *table, size_t stride, const uint32_t *ids, int count) {
    size_t page_size = (size_t)getpagesize();
    #pragma omp parallel for schedule(static) num_threads(8) if(count >= 256)
    for (int i = 0; i < count; ++i) {
        uintptr_t row = (uintptr_t)(table + ids[i] * stride);
        uintptr_t page = row - row % page_size;
        madvise((void *)page, row - page + stride, MADV_WILLNEED);
    }
}

int citron_prefetch_rows(const uint8_t *table, int type, int cols, uint32_t rows, const uint32_t *ids, int count) {
    for (int i = 0; i < count; ++i) if (ids[i] >= rows) return -1;
    advise_rows(table, ggml_row_size(type, cols), ids, count);
    return 0;
}

int citron_gather_rows(const uint8_t *table, int type, int cols, uint32_t rows,
                   const uint32_t *ids, int count, int copies, float *out, int prefetch) {
    ggml_to_float_t decode = ggml_get_type_traits(type)->to_float;
    if (!decode && type != GGML_TYPE_F32) return -1;
    size_t stride = ggml_row_size(type, cols);
    for (int i = 0; i < count; ++i) if (ids[i] >= rows) return -1;
    // Let independent file reads overlap before consuming a speculative block.
    if (prefetch && count > 1) advise_rows(table, stride, ids, count);
    int threads = omp_get_max_threads();
    if (threads > 8) threads = 8;
    #pragma omp parallel for schedule(static) num_threads(threads) if(count >= 256 && (size_t)count*cols >= 262144)
    for (int i = 0; i < count; ++i) {
        float *row = out + (size_t)i * copies * cols;
        const uint8_t *src = table + ids[i] * stride;
        if (decode) decode(src, row, cols);
        else memcpy(row, src, cols * sizeof(float));
        for (int j = 1; j < copies; ++j)
            memcpy(row + (size_t)j * cols, row, cols * sizeof(float));
    }
    return 0;
}

// Construct the per-ngram indices directly in the format consumed by gather.
// Unsigned arithmetic implements the model's modulo-2^64 hash.
void citron_ple_rows(const uint32_t *ids, size_t count, uint32_t *history, size_t depth,
                 const uint64_t *multipliers, const uint32_t *offsets, const uint32_t *sizes,
                 size_t per_gram, uint32_t eos, uint32_t *rows) {
    for (size_t t = 0; t < count; t++) {
        uint64_t mixed = ids[t] * multipliers[0];
        for (size_t d = 0; d < depth; d++) {
            mixed ^= history[d] * multipliers[d+1];
            for (size_t j = 0; j < per_gram; j++) {
                size_t head = d * per_gram + j;
                *rows++ = offsets[head] + mixed % sizes[head];
            }
        }
        for (size_t d = depth; d > 1; d--) history[d-1] = ids[t] == eos ? eos : history[d-2];
        history[0] = ids[t];
    }
}
