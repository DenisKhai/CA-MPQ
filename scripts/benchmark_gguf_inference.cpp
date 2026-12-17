// Native llama.cpp benchmark worker. Input is a stream of 512 pre-tokenized IDs
// per prompt. Output is one JSON record per request, including warm-ups.
#include "llama.h"
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <stdexcept>

namespace {
constexpr int N = 512, K = 64;

llama_token predict(llama_context *ctx, llama_batch_ext *batch, int vocab) {
    if (llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch))
        throw std::runtime_error("llama_process failed");
    // Collecting the logits also synchronizes the device, as required for
    // autoregressive greedy generation with a CPU-side argmax.
    const float *logits = llama_get_logits_ith(ctx, -1);
    if (!logits) throw std::runtime_error("missing logits");
    auto best = std::max_element(logits, logits + vocab);
    if (!std::isfinite(*best)) throw std::runtime_error("invalid logits");
    return static_cast<llama_token>(best - logits);
}

void add(llama_batch_ext *batch, llama_token token, llama_pos pos, bool output) {
    int idx = llama_batch_ext_add_token(batch, 0, token);
    if (idx < 0 || !llama_batch_ext_set_pos(batch, idx, &pos) ||
        !llama_batch_ext_set_output_logits(batch, idx, output))
        throw std::runtime_error("invalid token or position");
}
}

int main(int argc, char **argv) {
    if (argc != 2) return 2;
    llama_backend_init();
    auto gpu = ggml_backend_dev_by_name("CUDA0");
    if (!gpu || ggml_backend_dev_by_name("CUDA1")) return 3;
    ggml_backend_dev_props prop{};
    ggml_backend_dev_get_props(gpu, &prop);
    if (!prop.device_id) return 4;
    std::printf("{\"device_id\":\"%s\"}\n", prop.device_id);
    ggml_backend_dev_t devices[] = {gpu, nullptr};
    auto mp = llama_model_default_params();
    mp.devices = devices;
    mp.n_gpu_layers = 99;
    mp.split_mode = LLAMA_SPLIT_MODE_NONE;
    auto model = llama_model_load_from_file(argv[1], mp);
    if (!model || llama_model_n_layer(model) != 32 || llama_model_n_params(model) != 6738415616ULL)
        return 5;
    int vocab = llama_vocab_n_tokens(llama_model_get_vocab(model));
    if (vocab != 32000) return 6;
    auto cp = llama_context_default_params();
    cp.n_ctx = N + K;
    cp.n_batch = cp.n_ubatch = N;
    cp.n_seq_max = 1;
    cp.n_threads = cp.n_threads_batch = 4;
    cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
    cp.offload_kqv = true;
    cp.type_k = cp.type_v = GGML_TYPE_F16;
    auto ctx = llama_init_from_model(model, cp);
    if (!ctx) return 7;
    auto batch = llama_batch_ext_init(ctx);
    auto memory = llama_get_memory(ctx);
    using Clock = std::chrono::steady_clock;
    using Millis = std::chrono::duration<double, std::milli>;
    std::array<llama_token, K + 1> output{};
    int row;
    while (std::scanf("%d", &row) == 1) {
        llama_memory_clear(memory, true);
        llama_batch_ext_clear(batch);
        for (int i = 0; i < N; i++) {
            int token;
            if (std::scanf("%d", &token) != 1 || token < 0 || token >= vocab) return 8;
            add(batch, token, i, i == N - 1);
        }
        llama_synchronize(ctx);
        if (llama_memory_seq_pos_max(memory, 0) != -1) return 9;
        const auto start = Clock::now();
        output[0] = predict(ctx, batch, vocab);
        llama_synchronize(ctx);
        const auto first = Clock::now();
        for (int i = 0; i < K; i++) {
            llama_batch_ext_clear(batch);
            add(batch, output[i], N + i, true);
            output[i + 1] = predict(ctx, batch, vocab);
        }
        llama_synchronize(ctx);
        const auto last = Clock::now();
        if (llama_memory_seq_pos_max(memory, 0) != N + K - 1) return 10;
        std::printf("{\"row\":%d,\"prefill_ms\":%.6f,\"decode_ms\":%.6f,\"generated\":[",
                    row, Millis(first - start).count(), Millis(last - first).count());
        for (int i = 0; i <= K; i++) std::printf("%s%d", i ? "," : "", output[i]);
        std::puts("]}");
    }
    llama_batch_ext_free(batch);
    llama_free(ctx);
    llama_model_free(model);
    llama_backend_free();
}
