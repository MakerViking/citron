#include "llama.h"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <limits>
#include <regex>
#include <string>
#include "ggml-backend.h"
#include <vector>

struct Capture {
    std::string directory;
    std::regex pattern;
    int pos = 0;
    bool ok = true;
};

static bool capture_tensor(ggml_tensor *tensor, bool ask, void *opaque) {
    auto &capture = *static_cast<Capture *>(opaque);
    if (ask) return std::regex_match(tensor->name, capture.pattern);
    if (!ggml_is_contiguous(tensor)) {
        std::fprintf(stderr, "cannot capture strided tensor %s\n", tensor->name);
        return capture.ok = false;
    }
    std::vector<char> data(ggml_nbytes(tensor));
    ggml_backend_tensor_get(tensor, data.data(), 0, data.size());
    std::ofstream file(capture.directory + "/" + std::to_string(capture.pos) + "-" + tensor->name + ".bin", std::ios::binary);
    file.write(data.data(), data.size());
    file.close();
    if (!file) capture.ok = false;
    return capture.ok;
}

// Consume llama-debug's little-endian int32 token stream, emit one float32
// vocabulary vector per token. Both local reference backends are little-endian.
int main(int argc, char **argv) {
    if (argc != 3 && argc != 5) {
        std::fprintf(stderr, "usage: %s MODEL.gguf TOKENS.bin [CAPTURE_DIR TENSOR_REGEX] > LOGITS.f32\n", argv[0]);
        return 1;
    }
    std::ifstream file(argv[2], std::ios::binary | std::ios::ate);
    auto size = static_cast<std::streamoff>(file.tellg());
    if (size <= 0 || size % sizeof(llama_token) || size / sizeof(llama_token) > std::numeric_limits<int32_t>::max()) {
        std::fprintf(stderr, "invalid token file\n");
        return 1;
    }
    std::vector<llama_token> ids(size / sizeof(llama_token));
    file.seekg(0);
    if (!file.read(reinterpret_cast<char *>(ids.data()), size)) return 1;

    llama_backend_init();
    auto mp = llama_model_default_params();
    mp.n_gpu_layers = 0;
    ggml_backend_dev_t devices[2] = {};
    if (std::getenv("CITRON_REFERENCE_VULKAN")) {
        ggml_backend_load_all();
        devices[0] = ggml_backend_dev_by_name("Vulkan0");
        if (!devices[0] || !std::strstr(ggml_backend_dev_description(devices[0]), "7900 XTX")) {
            std::fprintf(stderr, "reference requires an RX 7900 XTX as Vulkan0\n");
            return 1;
        }
        mp.devices = devices;
        mp.n_gpu_layers = -1;
    }
    auto *model = llama_model_load_from_file(argv[1], mp);
    if (!model) return 1;
    auto cp = llama_context_default_params();
    cp.n_ctx = ids.size();
    // Perturbation controls for noise-floor measurements:
    // CITRON_REFERENCE_UBATCH=N processes positions before FROM N at a time,
    // CITRON_REFERENCE_KV=f16 replaces the Q8_0 KV cache.
    const char *ubatch_env = std::getenv("CITRON_REFERENCE_UBATCH");
    const int ubatch = ubatch_env ? std::max(1, std::atoi(ubatch_env)) : 1;
    const char *kv_env = std::getenv("CITRON_REFERENCE_KV");
    cp.n_batch = cp.n_ubatch = ubatch;
    cp.n_threads = cp.n_threads_batch = 8;
    cp.type_k = cp.type_v = kv_env && !std::strcmp(kv_env, "f16") ? GGML_TYPE_F16 : GGML_TYPE_Q8_0;
    Capture capture{argc == 5 ? argv[3] : "", std::regex(argc == 5 ? argv[4] : "")};
    if (argc == 5) {
        cp.cb_eval = capture_tensor;
        cp.cb_eval_user_data = &capture;
    }
    auto *ctx = llama_init_from_model(model, cp);
    if (!ctx) return 1;
    auto *batch = llama_batch_ext_init(ctx);
    if (!batch) return 1;
    const int vocab = llama_vocab_n_tokens(llama_model_get_vocab(model));
    // CITRON_REFERENCE_FROM=N writes only the positions >= N.
    const char *from_env = std::getenv("CITRON_REFERENCE_FROM");
    const llama_pos from = from_env ? std::atoi(from_env) : 0;
    bool ok = true;
    const llama_pos n = static_cast<llama_pos>(ids.size());
    for (llama_pos pos = 0; ok && pos < n;) {
        capture.pos = pos;
        llama_batch_ext_clear(batch);
        // Positions before FROM run in chunks, each later position alone.
        const llama_pos end = pos < from ? std::min<llama_pos>({pos + ubatch, from, n}) : pos + 1;
        for (llama_pos p = pos; p < end; ++p) {
            const int32_t idx = ids[p] < 0 || ids[p] >= vocab ? -1 : llama_batch_ext_add_token(batch, 0, ids[p]);
            if (idx != p - pos || !llama_batch_ext_set_pos(batch, idx, &p) ||
                !llama_batch_ext_set_output_logits(batch, idx, p >= from)) {
                ok = false;
                break;
            }
        }
        if (!ok || llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch) != 0) {
            ok = false;
            break;
        }
        const bool emit = pos >= from;
        pos = end;
        if (!emit) continue;
        const float *logits = llama_get_logits_ith(ctx, -1);
        if (!logits || std::fwrite(logits, sizeof(float), vocab, stdout) != static_cast<size_t>(vocab)) {
            ok = false;
            break;
        }
    }
    llama_batch_ext_free(batch);
    llama_free(ctx);
    llama_model_free(model);
    llama_backend_free();
    return ok && capture.ok && std::fflush(stdout) == 0 ? 0 : 1;
}
