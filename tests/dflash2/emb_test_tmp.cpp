// Minimal NativeEmbed gather test: load the pack's token_embd (via the virtual GGUF view, as production does),
// gather a few tokens, print values.
#include "basalt/core/model_file.hpp"
#include "basalt/core/native_head.hpp"

#include <cuda_runtime.h>

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

int main(int argc, char** argv) {
    if (argc != 2) { std::fprintf(stderr, "usage: emb_test <pack>\n"); return 2; }
    std::string err;
    basalt::core::ModelFile mf;
    if (!mf.open(argv[1], err) || !mf.load_meta(err) || !mf.register_gguf_view(err)) {
        std::fprintf(stderr, "model file: %s\n", err.c_str());
        return 1;
    }
    basalt::core::NativeEmbed emb;
    if (!emb.load({argv[1]}, 2560, 248320, err)) { std::fprintf(stderr, "load: %s\n", err.c_str()); return 1; }
    int32_t toks[3] = {102022, 248077, 0};
    float* out = nullptr;
    if (cudaMalloc(&out, 3 * 2560 * 4) != cudaSuccess) { std::fprintf(stderr, "alloc\n"); return 1; }
    emb.gather_dev(toks, 3, out, 0);
    float h[3 * 2560];
    if (cudaMemcpy(h, out, 3 * 2560 * 4, cudaMemcpyDeviceToHost) != cudaSuccess) { std::fprintf(stderr, "copy\n"); return 1; }
    for (int t = 0; t < 3; ++t)
        std::printf("tok %d: %.4f %.4f %.4f %.4f %.4f %.4f %.4f %.4f\n", toks[t], h[t * 2560 + 0], h[t * 2560 + 1],
                    h[t * 2560 + 2], h[t * 2560 + 3], h[t * 2560 + 4], h[t * 2560 + 5], h[t * 2560 + 6],
                    h[t * 2560 + 7]);
    return 0;
}
