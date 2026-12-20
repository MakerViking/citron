#include <stdint.h>
#include <omp.h>
#include <pthread.h>
#include <stdlib.h>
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
static void advise_pending(const uint8_t *base, size_t bytes);

// Also called from the GC's free function, so it waits only on the worker,
// which never needs the Ruby VM.
void citron_unmap_weights(void *base, size_t bytes) {
    advise_pending(base, bytes);
    munmap(base, bytes);
}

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

/* One background thread issues the read requests of a decode or verification
 * window's PLE rows (16 per token, each in its own page of a table far larger
 * than the page cache). Each request is a system call of a few microseconds
 * that starts a file read. Off the calling thread, the trunk input can be
 * gathered and the first groups submitted while the requests go out. */
static pthread_mutex_t advise_lock = PTHREAD_MUTEX_INITIALIZER;
static pthread_cond_t advise_wake = PTHREAD_COND_INITIALIZER, advise_idle = PTHREAD_COND_INITIALIZER;
static const uint8_t *advise_table;
static size_t advise_stride;
static uint32_t *advise_ids;
// advise_started: 0 not yet, 1 running, -1 could not start (stay synchronous).
static int advise_count, advise_busy, advise_started, advise_forks;

/* A forked child has no worker. Hold the lock across fork so the child copies
 * a consistent state, then reset it there: the next request starts a fresh
 * worker, and nothing waits for requests the child never sent. */
static void advise_prepare(void) { pthread_mutex_lock(&advise_lock); }
static void advise_parent(void) { pthread_mutex_unlock(&advise_lock); }
static void advise_child(void) {
    // Only a request no worker has claimed yet: the child owns it.
    free(advise_ids);
    advise_ids = NULL;
    advise_busy = advise_started = 0;
    pthread_mutex_init(&advise_lock, NULL);
    pthread_cond_init(&advise_wake, NULL);
    pthread_cond_init(&advise_idle, NULL);
}

// Wait while a request into [base, base+bytes) is still being issued.
static void advise_pending(const uint8_t *base, size_t bytes) {
    uintptr_t start = (uintptr_t)base;
    pthread_mutex_lock(&advise_lock);
    while (advise_busy && (uintptr_t)advise_table - start < bytes)
        pthread_cond_wait(&advise_idle, &advise_lock);
    pthread_mutex_unlock(&advise_lock);
}

static void *advise_worker(void *unused) {
    (void)unused;
    pthread_mutex_lock(&advise_lock);
    for (;;) {
        while (!advise_ids) pthread_cond_wait(&advise_wake, &advise_lock);
        const uint8_t *table = advise_table;
        size_t stride = advise_stride;
        uint32_t *ids = advise_ids;
        int count = advise_count;
        // Claim the request under the lock: a fork while it is being issued
        // must not leave the child a pointer this thread frees.
        advise_ids = NULL;
        pthread_mutex_unlock(&advise_lock);
        advise_rows(table, stride, ids, count);
        free(ids);
        pthread_mutex_lock(&advise_lock);
        advise_busy = 0;
        pthread_cond_broadcast(&advise_idle);
    }
    return NULL;
}

// Wait until the read requests of the last asynchronous prefetch are issued.
// Rows read afterwards are cached or in flight, never faulted in on their own.
void citron_prefetch_wait(void) {
    pthread_mutex_lock(&advise_lock);
    while (advise_busy) pthread_cond_wait(&advise_idle, &advise_lock);
    pthread_mutex_unlock(&advise_lock);
}

// citron_prefetch_rows on the background thread. Falls back to the calling
// thread when the thread cannot start or the window is large.
int citron_prefetch_rows_async(const uint8_t *table, int type, int cols, uint32_t rows, const uint32_t *ids, int count) {
    for (int i = 0; i < count; ++i) if (ids[i] >= rows) return -1;
    if (count <= 0) return 0;
    size_t stride = ggml_row_size(type, cols);
    uint32_t *copy = count < 256 ? malloc((size_t)count * sizeof(*ids)) : NULL;
    if (!copy) { advise_rows(table, stride, ids, count); return 0; }
    memcpy(copy, ids, (size_t)count * sizeof(*ids));
    pthread_mutex_lock(&advise_lock);
    while (advise_busy) pthread_cond_wait(&advise_idle, &advise_lock);
    if (!advise_forks) advise_forks = pthread_atfork(advise_prepare, advise_parent, advise_child) == 0 ? 1 : -1;
    if (advise_started <= 0) {
        if (!advise_started && advise_forks > 0) {
            pthread_t thread;
            pthread_attr_t attr;
            pthread_attr_init(&attr);
            pthread_attr_setdetachstate(&attr, PTHREAD_CREATE_DETACHED);
            pthread_attr_setstacksize(&attr, 1 << 16);
            advise_started = pthread_create(&thread, &attr, advise_worker, NULL) == 0 ? 1 : -1;
            pthread_attr_destroy(&attr);
        }
        if (advise_started <= 0) {
            pthread_mutex_unlock(&advise_lock);
            advise_rows(table, stride, copy, count);
            free(copy);
            return 0;
        }
    }
    advise_table = table;
    advise_stride = stride;
    advise_ids = copy;
    advise_count = count;
    advise_busy = 1;
    pthread_cond_signal(&advise_wake);
    pthread_mutex_unlock(&advise_lock);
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
