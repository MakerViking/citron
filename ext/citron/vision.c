// CPU vision encoder: Qwen4 mmproj through libmtmd (design (a) in runs/vision).
//
// Decoding: PNG, JPEG, GIF (first frame) and BMP go through libmtmd's own stb decoder
// (mtmd_helper_bitmap_init_from_buf), which is exactly what llama.cpp does. WebP goes through
// libwebp (WebPDecodeRGB), because libmtmd can only decode WebP with an ffmpeg subprocess.
// Alpha is dropped, never composited, in both paths.
//
// Layout: the merged token grid (nx, ny) comes from the image header alone, with a float32 copy
// of mtmd's img_tool::calc_size_preserved_ratio. Every encode asserts that mtmd's own grid equals
// that prediction, so the prompt's slot count can never disagree with the embedding rows.

// A private copy of stb_image, used only for header parsing (stbi_info_from_memory). It is
// static, so it cannot clash with the stb inside libmtmd's helper.
#define STB_IMAGE_STATIC
#define STB_IMAGE_IMPLEMENTATION
#define STBI_ONLY_PNG
#define STBI_ONLY_JPEG
#define STBI_ONLY_GIF
#define STBI_ONLY_BMP
#define STBI_NO_STDIO
#define STBI_NO_LINEAR
#define STBI_NO_HDR
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wunused-function"
#pragma GCC diagnostic ignored "-Wunused-parameter"
#pragma GCC diagnostic ignored "-Wsign-compare"
#include "stb/stb_image.h"
#pragma GCC diagnostic pop

#include "bindings.h"
#include <ruby/thread.h>
#include <ruby/util.h>
#include <math.h>
#include <stdarg.h>
#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#undef DEPRECATED
#include "ggml-backend.h"
#include "gguf.h"
#include "llama.h"
#include "mtmd.h"
#include "mtmd-helper.h"
#include "hash/sha256/sha256.h"
#include <webp/decode.h>

// Request limits (CONTRACT.md decision 7).
#define MAX_IMAGE_BYTES (20L * 1024 * 1024)
#define MAX_IMAGE_SIDE 16384
#define MAX_IMAGE_PIXELS 50000000LL

// Qwen3-VL geometry: 16 px patches, 2x2 merge, so one LLM token covers 32x32 pixels.
#define ALIGN 32
#define PATCH_AREA (ALIGN * ALIGN)

enum format { FORMAT_PNG, FORMAT_JPEG, FORMAT_GIF, FORMAT_BMP, FORMAT_WEBP };
static const char *const format_names[] = {"png", "jpeg", "gif", "bmp", "webp"};

typedef struct {
    mtmd_context *ctx;
    struct llama_model *text;  // vocab-only synthetic model: mtmd needs n_embd and the rope type
    int threads, min_tokens, max_tokens, n_embd;
    atomic_int busy;           // an encode is running without the GVL
    // preprocess(): capture inp_raw through the eval callback, then stop the graph.
    int capture, captured;
    float *pixels;
    size_t pixel_bytes;
} Vision;

static VALUE context_class;

// ---------------------------------------------------------------------------------------------
// Logging: libmtmd is chatty at INFO and WARN. Keep only errors unless CITRON_VISION_LOG is set.

static int log_verbose = -1;

static void filtered_log(enum ggml_log_level level, const char *text, void *data) {
    static enum ggml_log_level last = GGML_LOG_LEVEL_INFO;
    (void)data;
    if (level == GGML_LOG_LEVEL_CONT) level = last;
    else last = level;
    if (log_verbose < 0) log_verbose = getenv("CITRON_VISION_LOG") != NULL;
    if (log_verbose || level >= GGML_LOG_LEVEL_ERROR) fputs(text, stderr);
}

static void quiet_log(enum ggml_log_level level, const char *text, void *data) {
    (void)data;
    if (level == GGML_LOG_LEVEL_ERROR) fputs(text, stderr);
}

// ---------------------------------------------------------------------------------------------
// Layout: a verbatim float32 port of img_tool::calc_size_preserved_ratio
// (tools/mtmd/mtmd-image.cpp) with align 32, round_half_even = true and no longest_edge, as
// mtmd_image_preprocessor_dyn_size::get_target_size calls it for Qwen3-VL still images.
// The float32 arithmetic matters: a double version gives a different grid for some sizes
// (runs/vision/spec-critic.md R2), so never port this to Ruby.

static int round_by_factor(float x) { return (int)nearbyintf(x / (float)ALIGN) * ALIGN; }
static int ceil_by_factor(float x) { return (int)ceilf(x / (float)ALIGN) * ALIGN; }
static int floor_by_factor(float x) { return (int)floorf(x / (float)ALIGN) * ALIGN; }
static int max_int(int a, int b) { return a > b ? a : b; }

static void resized_size(int width, int height, int min_pixels, int max_pixels, int *w_out, int *h_out) {
    int w_bar = max_int(ALIGN, round_by_factor((float)width));
    int h_bar = max_int(ALIGN, round_by_factor((float)height));
    if (max_pixels > 0 && h_bar * w_bar > max_pixels) {
        const float beta = sqrtf((float)height * (float)width / (float)max_pixels);
        h_bar = max_int(ALIGN, floor_by_factor((float)height / beta));
        w_bar = max_int(ALIGN, floor_by_factor((float)width / beta));
    } else if (min_pixels > 0 && h_bar * w_bar < min_pixels) {
        const float beta = sqrtf((float)min_pixels / ((float)height * (float)width));
        h_bar = ceil_by_factor((float)height * beta);
        w_bar = ceil_by_factor((float)width * beta);
    }
    *w_out = w_bar;
    *h_out = h_bar;
}

static void token_grid(int width, int height, int min_tokens, int max_tokens, int *nx, int *ny) {
    int w, h;
    // mtmd: image_min_pixels = min(min_tokens, max_tokens) * patch_area (set_default_max_tokens)
    int min_pixels = (min_tokens < max_tokens ? min_tokens : max_tokens) * PATCH_AREA;
    resized_size(width, height, min_pixels, max_tokens * PATCH_AREA, &w, &h);
    *nx = w / ALIGN;
    *ny = h / ALIGN;
}

// ---------------------------------------------------------------------------------------------
// Header parsing and limits. Everything here raises ArgumentError with a client-facing message.

typedef struct {
    enum format format;
    int width, height;
} Header;

static int sniff(const unsigned char *p, size_t n, enum format *format) {
    if (n >= 8 && memcmp(p, "\x89PNG\r\n\x1a\n", 8) == 0) *format = FORMAT_PNG;
    else if (n >= 3 && p[0] == 0xFF && p[1] == 0xD8 && p[2] == 0xFF) *format = FORMAT_JPEG;
    else if (n >= 6 && (memcmp(p, "GIF87a", 6) == 0 || memcmp(p, "GIF89a", 6) == 0)) *format = FORMAT_GIF;
    else if (n >= 2 && p[0] == 'B' && p[1] == 'M') *format = FORMAT_BMP;
    else if (n >= 12 && memcmp(p, "RIFF", 4) == 0 && memcmp(p + 8, "WEBP", 4) == 0) *format = FORMAT_WEBP;
    else return 0;
    return 1;
}

// bytes must already be a String (callers run StringValue on their own variable).
static Header read_header(VALUE bytes) {
    const unsigned char *p = (const unsigned char *)RSTRING_PTR(bytes);
    long n = RSTRING_LEN(bytes);
    Header h = {0};
    if (n == 0) rb_raise(rb_eArgError, "image is empty");
    if (n > MAX_IMAGE_BYTES)
        rb_raise(rb_eArgError, "image is %ld bytes; the limit is %ld bytes (20 MiB)", n, MAX_IMAGE_BYTES);
    if (!sniff(p, (size_t)n, &h.format))
        rb_raise(rb_eArgError, "unsupported image format (png, jpeg, gif, bmp, webp)");
    int ok;
    if (h.format == FORMAT_WEBP) {
        ok = WebPGetInfo(p, (size_t)n, &h.width, &h.height);
    } else {
        int channels;
        ok = stbi_info_from_memory(p, (int)n, &h.width, &h.height, &channels);
    }
    if (!ok || h.width <= 0 || h.height <= 0)
        rb_raise(rb_eArgError, "invalid %s image: unreadable header", format_names[h.format]);
    if (h.width > MAX_IMAGE_SIDE || h.height > MAX_IMAGE_SIDE)
        rb_raise(rb_eArgError, "image is %dx%d px; the limit is %d px per side", h.width, h.height, MAX_IMAGE_SIDE);
    if ((long long)h.width * h.height > MAX_IMAGE_PIXELS)
        rb_raise(rb_eArgError, "image is %dx%d px (%lld pixels); the limit is %lld pixels (50 MP)",
                 h.width, h.height, (long long)h.width * h.height, MAX_IMAGE_PIXELS);
    return h;
}

static void check_tokens(int min_tokens, int max_tokens) {
    if (min_tokens < 1 || max_tokens < min_tokens || max_tokens > 16384)
        rb_raise(rb_eArgError, "image tokens must satisfy 1 <= min (%d) <= max (%d) <= 16384", min_tokens, max_tokens);
}

// Citron::Vision.grid(bytes, min_tokens, max_tokens) -> [nx, ny], from the header alone.
static VALUE vision_grid(VALUE self, VALUE bytes, VALUE min_tokens, VALUE max_tokens) {
    (void)self;
    int lo = NUM2INT(min_tokens), hi = NUM2INT(max_tokens), nx, ny;
    check_tokens(lo, hi);
    StringValue(bytes);
    Header h = read_header(bytes);
    token_grid(h.width, h.height, lo, hi, &nx, &ny);
    return rb_ary_new_from_args(2, INT2NUM(nx), INT2NUM(ny));
}

// Citron::Vision.info(bytes) -> [format, width, height], from the header alone.
static VALUE vision_info(VALUE self, VALUE bytes) {
    (void)self;
    StringValue(bytes);
    Header h = read_header(bytes);
    return rb_ary_new_from_args(3, ID2SYM(rb_intern(format_names[h.format])), INT2NUM(h.width), INT2NUM(h.height));
}

// Citron::Vision.grid_for_size(width, height, min_tokens, max_tokens) -> [nx, ny] (tests, tools).
static VALUE vision_grid_for_size(VALUE self, VALUE width, VALUE height, VALUE min_tokens, VALUE max_tokens) {
    (void)self;
    int w = NUM2INT(width), h = NUM2INT(height), lo = NUM2INT(min_tokens), hi = NUM2INT(max_tokens), nx, ny;
    check_tokens(lo, hi);
    if (w <= 0 || h <= 0 || w > MAX_IMAGE_SIDE || h > MAX_IMAGE_SIDE) rb_raise(rb_eArgError, "invalid image size");
    token_grid(w, h, lo, hi, &nx, &ny);
    return rb_ary_new_from_args(2, INT2NUM(nx), INT2NUM(ny));
}

// ---------------------------------------------------------------------------------------------
// The context.

static void close_vision(Vision *v) {
    if (v->ctx) mtmd_free(v->ctx);
    if (v->text) llama_model_free(v->text);
    v->ctx = NULL;
    v->text = NULL;
}

static void free_vision(void *ptr) {
    close_vision(ptr);
    xfree(ptr);
}

static size_t vision_size(const void *ptr) {
    (void)ptr;
    return sizeof(Vision);
}

static const rb_data_type_t vision_type = {
    "Citron::Vision::Context", {NULL, free_vision, vision_size}, NULL, NULL, RUBY_TYPED_FREE_IMMEDIATELY
};

static Vision *get_vision(VALUE self) {
    Vision *v;
    TypedData_Get_Struct(self, Vision, &vision_type, v);
    return v;
}

static Vision *open_vision(VALUE self) {
    Vision *v = get_vision(self);
    if (!v->ctx) rb_raise(rb_eIOError, "vision context is closed");
    return v;
}

static VALUE vision_alloc(VALUE klass) {
    Vision *v;
    VALUE result = TypedData_Make_Struct(klass, Vision, &vision_type, v);
    atomic_init(&v->busy, 0);
    return result;
}

// mtmd needs a text model for its M-RoPE rope type (and a vocab to tokenize the marker text,
// whose chunks Citron discards); the embeddings do not depend on it. A vocab-only qwen2vl model
// built from metadata provides that without opening the 15 GB text GGUF. The golden harness
// used the same metadata, with tensors.
static struct llama_model *make_text_model(void) {
    struct gguf_context *g = gguf_init_empty();
    const char *arch = "qwen2vl";
    const uint32_t n_embd = 2048, n_vocab = 8;
    gguf_set_val_str(g, "general.architecture", arch);
    gguf_set_val_u32(g, "qwen2vl.context_length", 256);
    gguf_set_val_u32(g, "qwen2vl.embedding_length", n_embd);
    gguf_set_val_u32(g, "qwen2vl.feed_forward_length", n_embd);
    gguf_set_val_u32(g, "qwen2vl.block_count", 1);
    gguf_set_val_u32(g, "qwen2vl.attention.head_count", 2);
    gguf_set_val_f32(g, "qwen2vl.attention.layer_norm_rms_epsilon", 1e-5f);
    const int32_t n_rot = (int32_t)n_embd / 2;
    const int32_t sections[4] = {n_rot / 4, n_rot / 8, n_rot / 8, 0};
    gguf_set_arr_data(g, "qwen2vl.rope.dimension_sections", GGUF_TYPE_INT32, sections, 4);
    gguf_set_val_str(g, "tokenizer.ggml.model", "test");
    char names[8][8];
    const char *tokens[8];
    float scores[8];
    int32_t types[8];
    for (uint32_t i = 0; i < n_vocab; ++i) {
        snprintf(names[i], sizeof(names[i]), i ? "t%u" : "<s>", i);
        tokens[i] = names[i];
        scores[i] = 0.0f;
        types[i] = i ? LLAMA_TOKEN_TYPE_NORMAL : LLAMA_TOKEN_TYPE_CONTROL;
    }
    gguf_set_arr_str(g, "tokenizer.ggml.tokens", tokens, n_vocab);
    gguf_set_arr_data(g, "tokenizer.ggml.scores", GGUF_TYPE_FLOAT32, scores, n_vocab);
    gguf_set_arr_data(g, "tokenizer.ggml.token_type", GGUF_TYPE_INT32, types, n_vocab);
    gguf_set_val_u32(g, "tokenizer.ggml.bos_token_id", 0);
    struct llama_model_params params = llama_model_default_params();
    params.vocab_only = true;
    params.n_gpu_layers = 0;
    ggml_log_callback saved;
    void *saved_data;
    llama_log_get(&saved, &saved_data);
    llama_log_set(quiet_log, NULL);
    struct llama_model *model = llama_model_init_from_user(g, NULL, NULL, params);
    llama_log_set(saved, saved_data);
    gguf_free(g);
    return model;
}

static const char *inp_raw_name = "inp_raw";

static struct ggml_tensor *inp_raw_source(struct ggml_tensor *t) {
    for (int i = 0; i < GGML_MAX_SRC; ++i) {
        struct ggml_tensor *s = t->src[i];
        if (!s) continue;
        if (strcmp(ggml_get_name(s), inp_raw_name) == 0) return s;
        if (s->view_src && strcmp(ggml_get_name(s->view_src), inp_raw_name) == 0) return s->view_src;
    }
    return NULL;
}

// Normal encodes never ask for a tensor, so the scheduler computes the whole graph in one call,
// exactly as without a callback. preprocess() asks for the first node that reads inp_raw, copies
// inp_raw (the normalized f32 image, set by mtmd before compute) and stops the graph there.
static bool eval_callback(struct ggml_tensor *t, bool ask, void *data) {
    Vision *v = data;
    if (!v->capture) return ask ? false : true;
    struct ggml_tensor *src = inp_raw_source(t);
    if (ask) return src != NULL;
    if (src && src->type == GGML_TYPE_F32 && ggml_nbytes(src) == v->pixel_bytes && ggml_is_contiguous(src)) {
        ggml_backend_tensor_get(src, v->pixels, 0, v->pixel_bytes);
        v->captured = 1;
    }
    return false;
}

typedef struct {
    Vision *v;
    const char *path;
} OpenJob;

static void *open_without_gvl(void *ptr) {
    OpenJob *job = ptr;
    Vision *v = job->v;
    struct mtmd_context_params p = mtmd_context_params_default();
    p.use_gpu = false;
    p.device = NULL;
    p.print_timings = false;
    p.n_threads = v->threads;
    p.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
    p.warmup = false;
    p.image_min_tokens = v->min_tokens;
    p.image_max_tokens = v->max_tokens;
    p.cb_eval = eval_callback;
    p.cb_eval_user_data = v;
    v->ctx = mtmd_init_from_file(job->path, v->text, p);
    return NULL;
}

static void placeholder_grid(Vision *v, int width, int height, int *nx, int *ny);

// Citron::Vision::Context.new(mmproj_path, threads, min_tokens, max_tokens)
static VALUE vision_initialize(VALUE self, VALUE path, VALUE threads, VALUE min_tokens, VALUE max_tokens) {
    Vision *v = get_vision(self);
    if (v->ctx) rb_raise(rb_eRuntimeError, "vision context is already open");
    v->threads = NUM2INT(threads);
    v->min_tokens = NUM2INT(min_tokens);
    v->max_tokens = NUM2INT(max_tokens);
    if (v->threads < 1 || v->threads > 256) rb_raise(rb_eArgError, "threads must be in 1..256");
    check_tokens(v->min_tokens, v->max_tokens);
    if (log_verbose < 0) log_verbose = getenv("CITRON_VISION_LOG") != NULL;
    mtmd_helper_log_set(filtered_log, NULL);
    v->text = make_text_model();
    if (!v->text) rb_raise(rb_eRuntimeError, "could not create the vision text-model stub");
    const char *file = StringValueCStr(path);
    // The output row size. mtmd cannot check it against the vocab-only stub (its n_embd is 0),
    // so read the projector's own metadata; Vision checks it against the text model's 2048.
    struct gguf_init_params gp = {.no_alloc = true, .ctx = NULL};
    struct gguf_context *g = gguf_init_from_file(file, gp);
    // A Qwen3-VL deepstack projector emits rows of projection_dim * (1 + deepstack layers), so
    // projection_dim would not be the row size: reject it rather than slice its rows wrongly.
    int deepstack = 0;
    if (g) {
        int64_t key = gguf_find_key(g, "clip.vision.projection_dim");
        if (key >= 0 && gguf_get_kv_type(g, key) == GGUF_TYPE_UINT32) v->n_embd = (int)gguf_get_val_u32(g, key);
        for (int64_t i = 0; i < gguf_get_n_tensors(g); ++i)
            if (strncmp(gguf_get_tensor_name(g, i), "v.deepstack.", 12) == 0) deepstack = 1;
        gguf_free(g);
    }
    if (v->n_embd <= 0) {
        close_vision(v);
        rb_raise(rb_eIOError, "%s is not a vision projector (no clip.vision.projection_dim)", file);
    }
    if (deepstack) {
        close_vision(v);
        rb_raise(rb_eArgError, "%s has deepstack layers, which Qwen4 does not use", file);
    }
    // The path is read without the GVL, so it must not be a Ruby string another thread can change.
    char *copy = ruby_strdup(file);
    OpenJob job = {v, copy};
    rb_thread_call_without_gvl(open_without_gvl, &job, NULL, NULL);
    ruby_xfree(copy);
    RB_GC_GUARD(path);
    if (!v->ctx) {
        close_vision(v);
        rb_raise(rb_eIOError, "could not load the vision projector %s", RSTRING_PTR(path));
    }
    if (!mtmd_support_vision(v->ctx) || !mtmd_decode_use_mrope(v->ctx)) {
        close_vision(v);
        rb_raise(rb_eArgError, "%s is not an M-RoPE vision projector", RSTRING_PTR(path));
    }
    // Cheap guard that mtmd's resize limits are the ones the layout assumes (an mmproj may carry
    // its own min/max pixel keys): compare a few sizes through placeholder bitmaps.
    static const int probes[][2] = {{640, 488}, {3, 150}, {604, 3775}, {1920, 1080}, {16384, 16384}, {1, 1}};
    for (size_t i = 0; i < sizeof(probes) / sizeof(probes[0]); ++i) {
        int nx, ny, px, py;
        token_grid(probes[i][0], probes[i][1], v->min_tokens, v->max_tokens, &px, &py);
        placeholder_grid(v, probes[i][0], probes[i][1], &nx, &ny);
        if (nx != px || ny != py) {
            close_vision(v);
            rb_raise(rb_eRuntimeError, "vision layout mismatch at %dx%d: mtmd %dx%d, Citron %dx%d",
                     probes[i][0], probes[i][1], nx, ny, px, py);
        }
    }
    return self;
}

// ---------------------------------------------------------------------------------------------
// Tokenize one bitmap and find its image chunk. mtmd also emits text chunks for
// <|vision_start|>/<|vision_end|>; Citron renders those itself, so they are ignored.

typedef struct {
    const mtmd_input_chunk *chunk;
    int nx, ny;
    size_t n_tokens;
} ImageChunk;

static const char *find_image_chunk(mtmd_context *ctx, mtmd_input_chunks *chunks, mtmd_bitmap *bitmap, ImageChunk *out) {
    const char *marker = mtmd_default_marker();
    mtmd_input_text text = {marker, strlen(marker), false, true};
    const mtmd_bitmap *bitmaps[1] = {bitmap};
    int32_t r = mtmd_tokenize(ctx, chunks, &text, bitmaps, 1);
    if (r != 0) return r == 2 ? "image preprocessing failed" : "image tokenization failed";
    out->chunk = NULL;
    for (size_t i = 0; i < mtmd_input_chunks_size(chunks); ++i) {
        const mtmd_input_chunk *c = mtmd_input_chunks_get(chunks, i);
        if (mtmd_input_chunk_get_type(c) != MTMD_INPUT_CHUNK_TYPE_IMAGE) continue;
        if (out->chunk) return "mtmd produced more than one image chunk";
        out->chunk = c;
    }
    if (!out->chunk) return "mtmd produced no image chunk";
    const mtmd_image_tokens *tokens = mtmd_input_chunk_get_tokens_image(out->chunk);
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wdeprecated-declarations"
    out->nx = (int)mtmd_image_tokens_get_nx(tokens);
    out->ny = (int)mtmd_image_tokens_get_ny(tokens);
#pragma GCC diagnostic pop
    out->n_tokens = mtmd_input_chunk_get_n_tokens(out->chunk);
    if (out->nx <= 0 || out->ny <= 0 || out->n_tokens != (size_t)out->nx * out->ny)
        return "mtmd image chunk has an inconsistent token grid";
    // Raster order: the last token sits at (nx-1, ny-1); M-RoPE advances by max(nx, ny).
    struct mtmd_decoder_pos last = mtmd_image_tokens_get_decoder_pos(tokens, 0, out->n_tokens - 1);
    if ((int)last.x != out->nx - 1 || (int)last.y != out->ny - 1 ||
        mtmd_input_chunk_get_n_pos(out->chunk) != (out->nx > out->ny ? out->nx : out->ny))
        return "mtmd image chunk positions do not match its grid";
    return NULL;
}

static void placeholder_grid(Vision *v, int width, int height, int *nx, int *ny) {
    mtmd_bitmap *bitmap = mtmd_bitmap_init((uint32_t)width, (uint32_t)height, NULL);
    mtmd_input_chunks *chunks = mtmd_input_chunks_init();
    ImageChunk image;
    const char *error = find_image_chunk(v->ctx, chunks, bitmap, &image);
    mtmd_input_chunks_free(chunks);
    mtmd_bitmap_free(bitmap);
    if (error) rb_raise(rb_eRuntimeError, "%s (%dx%d placeholder)", error, width, height);
    *nx = image.nx;
    *ny = image.ny;
}

// #mtmd_grid(width, height) -> [nx, ny] as mtmd computes it (placeholder bitmap, no pixels).
static VALUE vision_mtmd_grid(VALUE self, VALUE width, VALUE height) {
    Vision *v = open_vision(self);
    int w = NUM2INT(width), h = NUM2INT(height), nx, ny;
    if (w <= 0 || h <= 0 || w > MAX_IMAGE_SIDE || h > MAX_IMAGE_SIDE) rb_raise(rb_eArgError, "invalid image size");
    if (atomic_load(&v->busy)) rb_raise(rb_eRuntimeError, "vision context is busy (calls must be serialized)");
    placeholder_grid(v, w, h, &nx, &ny);
    return rb_ary_new_from_args(2, INT2NUM(nx), INT2NUM(ny));
}

// ---------------------------------------------------------------------------------------------
// Encode / preprocess. The work runs without the GVL on a private copy of the bytes.

enum { KIND_NONE, KIND_ARGUMENT, KIND_RUNTIME };

typedef struct {
    Vision *v;
    unsigned char *bytes;
    size_t length;
    Header header;
    int predicted_nx, predicted_ny, preprocess;
    // results
    int nx, ny;
    size_t n_tokens;
    char digest[65];
    const float *embeddings;
    int error_kind;
    char message[256];
} Job;

static void fail(Job *job, int kind, const char *format, ...) {
    va_list args;
    va_start(args, format);
    vsnprintf(job->message, sizeof(job->message), format, args);
    va_end(args);
    job->error_kind = kind;
}

static void sha256_hex(const unsigned char *bytes, size_t length, char out[65]) {
    unsigned char digest[32];
    sha256_hash(digest, bytes, length);
    for (int i = 0; i < 32; ++i) snprintf(out + 2 * i, 3, "%02x", digest[i]);
}

static mtmd_bitmap *decode(Job *job) {
    mtmd_bitmap *bitmap = NULL;
    if (job->header.format == FORMAT_WEBP) {
        int w = 0, h = 0;
        uint8_t *rgb = WebPDecodeRGB(job->bytes, job->length, &w, &h);
        if (!rgb) {
            fail(job, KIND_ARGUMENT, "webp image could not be decoded");
            return NULL;
        }
        bitmap = mtmd_bitmap_init((uint32_t)w, (uint32_t)h, rgb);
        WebPFree(rgb);
        sha256_hex(job->bytes, job->length, job->digest);
        mtmd_bitmap_set_id(bitmap, job->digest);
    } else {
        // libmtmd's stb path; it also sets the id to the SHA-256 of the file bytes.
        struct mtmd_helper_bitmap_wrapper w =
            mtmd_helper_bitmap_init_from_buf(job->v->ctx, job->bytes, job->length, false, mtmd_helper_init_opt_default());
        bitmap = w.bitmap;
        if (!bitmap || mtmd_bitmap_is_audio(bitmap)) {
            if (bitmap) mtmd_bitmap_free(bitmap);
            fail(job, KIND_ARGUMENT, "%s image could not be decoded", format_names[job->header.format]);
            return NULL;
        }
        const char *id = mtmd_bitmap_get_id(bitmap);
        if (!id || strlen(id) != 64) {
            mtmd_bitmap_free(bitmap);
            fail(job, KIND_RUNTIME, "mtmd did not set the image digest");
            return NULL;
        }
        memcpy(job->digest, id, 65);
    }
    if ((int)mtmd_bitmap_get_nx(bitmap) != job->header.width || (int)mtmd_bitmap_get_ny(bitmap) != job->header.height) {
        fail(job, KIND_ARGUMENT, "%s image decodes to %ux%u px but its header says %dx%d",
             format_names[job->header.format], mtmd_bitmap_get_nx(bitmap), mtmd_bitmap_get_ny(bitmap),
             job->header.width, job->header.height);
        mtmd_bitmap_free(bitmap);
        return NULL;
    }
    return bitmap;
}

static void *encode_without_gvl(void *ptr) {
    Job *job = ptr;
    Vision *v = job->v;
    mtmd_bitmap *bitmap = decode(job);
    if (!bitmap) return NULL;
    mtmd_input_chunks *chunks = mtmd_input_chunks_init();
    ImageChunk image;
    const char *error = find_image_chunk(v->ctx, chunks, bitmap, &image);
    if (error) {
        fail(job, KIND_RUNTIME, "%s", error);
    } else if (image.nx != job->predicted_nx || image.ny != job->predicted_ny) {
        fail(job, KIND_RUNTIME, "vision layout mismatch for a %dx%d image: mtmd %dx%d, Citron %dx%d",
             job->header.width, job->header.height, image.nx, image.ny, job->predicted_nx, job->predicted_ny);
    } else {
        job->nx = image.nx;
        job->ny = image.ny;
        job->n_tokens = image.n_tokens;
        if (job->preprocess) {
            v->captured = 0;
            v->capture = 1;
            mtmd_encode_chunk(v->ctx, image.chunk);  // stopped by the callback after inp_raw is set
            v->capture = 0;
            if (!v->captured) fail(job, KIND_RUNTIME, "could not capture the preprocessed image");
        } else if (mtmd_encode_chunk(v->ctx, image.chunk) != 0) {
            fail(job, KIND_RUNTIME, "image encode failed");
        } else {
            job->embeddings = mtmd_get_output_embd(v->ctx);
            if (!job->embeddings) fail(job, KIND_RUNTIME, "image encode produced no embeddings");
        }
    }
    mtmd_input_chunks_free(chunks);
    mtmd_bitmap_free(bitmap);
    return NULL;
}

typedef struct {
    VALUE self, bytes;
    Job *job;
} Call;

static VALUE run_job(VALUE arg) {
    Call *call = (Call *)arg;
    Job *job = call->job;
    Vision *v = job->v;
    if (job->preprocess) {
        // inp_raw: f32, planar [3][H][W] with W = 32*nx and H = 32*ny.
        job->v->pixel_bytes = (size_t)3 * (ALIGN * job->predicted_nx) * (ALIGN * job->predicted_ny) * sizeof(float);
        job->v->pixels = ruby_xmalloc(job->v->pixel_bytes);
    }
    rb_thread_call_without_gvl(encode_without_gvl, job, NULL, NULL);
    if (job->error_kind)
        rb_raise(job->error_kind == KIND_ARGUMENT ? rb_eArgError : rb_eRuntimeError, "%s", job->message);
    VALUE digest = rb_usascii_str_new(job->digest, 64);
    if (job->preprocess) {
        VALUE pixels = rb_str_new((const char *)v->pixels, (long)v->pixel_bytes);
        return rb_ary_new_from_args(4, pixels, INT2NUM(job->nx), INT2NUM(job->ny), digest);
    }
    VALUE embeddings = rb_str_new((const char *)job->embeddings, (long)(job->n_tokens * v->n_embd * sizeof(float)));
    return rb_ary_new_from_args(4, INT2NUM(job->nx), INT2NUM(job->ny), digest, embeddings);
}

static VALUE finish_job(VALUE arg) {
    Call *call = (Call *)arg;
    Job *job = call->job;
    free(job->bytes);
    job->bytes = NULL;
    if (job->v->pixels) ruby_xfree(job->v->pixels);
    job->v->pixels = NULL;
    job->v->pixel_bytes = 0;
    atomic_store(&job->v->busy, 0);
    return Qnil;
}

static VALUE start_job(VALUE self, VALUE bytes, int preprocess) {
    Vision *v = open_vision(self);
    StringValue(bytes);
    Header header = read_header(bytes);
    int expected = 0;
    if (!atomic_compare_exchange_strong(&v->busy, &expected, 1))
        rb_raise(rb_eRuntimeError, "vision context is busy (calls must be serialized)");
    Job job = {.v = v, .header = header, .preprocess = preprocess};
    token_grid(header.width, header.height, v->min_tokens, v->max_tokens, &job.predicted_nx, &job.predicted_ny);
    job.length = (size_t)RSTRING_LEN(bytes);
    job.bytes = malloc(job.length);  // the Ruby string may move or change while the GVL is released
    if (!job.bytes) {
        atomic_store(&v->busy, 0);
        rb_raise(rb_eNoMemError, "could not copy the image");
    }
    memcpy(job.bytes, RSTRING_PTR(bytes), job.length);
    Call call = {self, bytes, &job};
    return rb_ensure(run_job, (VALUE)&call, finish_job, (VALUE)&call);
}

// #encode(bytes) -> [nx, ny, digest, embeddings (nx*ny*n_embd f32 LE, raster order)]
static VALUE vision_encode(VALUE self, VALUE bytes) { return start_job(self, bytes, 0); }

// #preprocess(bytes) -> [pixels (f32 planar [3][32*ny][32*nx]), nx, ny, digest]
static VALUE vision_preprocess(VALUE self, VALUE bytes) { return start_job(self, bytes, 1); }

static VALUE vision_close(VALUE self) {
    Vision *v = get_vision(self);
    if (atomic_load(&v->busy)) rb_raise(rb_eRuntimeError, "vision context is busy");
    close_vision(v);
    return Qnil;
}

static VALUE vision_embedding_size(VALUE self) { return INT2NUM(open_vision(self)->n_embd); }
static VALUE vision_threads(VALUE self) { return INT2NUM(get_vision(self)->threads); }

void citron_init_vision(VALUE citron) {
    VALUE vision = rb_define_class_under(citron, "Vision", rb_cObject);
    rb_define_const(vision, "MAX_BYTES", LONG2NUM(MAX_IMAGE_BYTES));
    rb_define_const(vision, "MAX_SIDE", INT2NUM(MAX_IMAGE_SIDE));
    rb_define_const(vision, "MAX_PIXELS", LL2NUM(MAX_IMAGE_PIXELS));
    rb_define_singleton_method(vision, "grid", vision_grid, 3);
    rb_define_singleton_method(vision, "grid_for_size", vision_grid_for_size, 4);
    rb_define_singleton_method(vision, "info", vision_info, 1);
    context_class = rb_define_class_under(vision, "Context", rb_cObject);
    rb_define_alloc_func(context_class, vision_alloc);
    rb_define_method(context_class, "initialize", vision_initialize, 4);
    rb_define_method(context_class, "encode", vision_encode, 1);
    rb_define_method(context_class, "preprocess", vision_preprocess, 1);
    rb_define_method(context_class, "mtmd_grid", vision_mtmd_grid, 2);
    rb_define_method(context_class, "embedding_size", vision_embedding_size, 0);
    rb_define_method(context_class, "threads", vision_threads, 0);
    rb_define_method(context_class, "close", vision_close, 0);
}
