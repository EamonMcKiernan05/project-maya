// src/minicpm5/main.cu - maya-minicpm5: a resident MiniCPM5-15B-A2.5B process speaking the Maya engine subprocess
// protocol.
//
//   maya-minicpm5 --model PATH --ctx-size N [--kv f16|q8] [--batch N] [--device I]
//
// stdout: "READY\n" once the weights are resident and the KV cache exists, then, for every stdin line of decimal
// token ids, exactly n_vocab (130560) little-endian float32 logits of the LAST appended position, flushed each time.
// stdin:  a line "RESET" empties the KV cache silently; EOF exits. Diagnostics go to stderr only.
#include "m5.h"

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <string>
#include <vector>

namespace {

void usage() {
    std::fprintf(stderr,
                 "usage: maya-minicpm5 --model PATH [--ctx-size N] [--kv f16|q8|f32] [--batch N] [--device I]\n");
}

bool parse_kv(const char* s, int* out) {
    if (!std::strcmp(s, "f16")) { *out = m5::KV_F16; return true; }
    if (!std::strcmp(s, "q8"))  { *out = m5::KV_Q8;  return true; }
    if (!std::strcmp(s, "f32")) { *out = m5::KV_F32; return true; }
    return false;
}

}  // namespace

int main(int argc, char** argv) {
    std::string path;
    int ctx = 8192, kv = m5::KV_F16, batch = 256, dev = 0;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        auto next = [&](const char* what) -> const char* {
            if (i + 1 >= argc) {
                std::fprintf(stderr, "maya-minicpm5: %s needs a value\n", what);
                std::exit(2);
            }
            return argv[++i];
        };
        if (a == "--model") path = next("--model");
        else if (a == "--ctx-size" || a == "--ctx") ctx = std::atoi(next("--ctx-size"));
        else if (a == "--batch") batch = std::atoi(next("--batch"));
        else if (a == "--device") dev = std::atoi(next("--device"));
        else if (a == "--kv") {
            if (!parse_kv(next("--kv"), &kv)) {
                std::fprintf(stderr, "maya-minicpm5: unknown --kv value\n");
                return 2;
            }
        } else if (a == "-h" || a == "--help") {
            usage();
            return 0;
        } else {
            std::fprintf(stderr, "maya-minicpm5: unknown argument %s\n", a.c_str());
            usage();
            return 2;
        }
    }
    if (path.empty()) {
        usage();
        return 2;
    }

    auto t0 = std::chrono::steady_clock::now();
    m5::Model model;
    std::string err;
    if (!m5::load_model(path, dev, model, err)) {
        std::fprintf(stderr, "maya-minicpm5: load failed: %s\n", err.c_str());
        return 1;
    }
    if (model.hp.n_vocab != 130560) {
        std::fprintf(stderr, "maya-minicpm5: vocabulary is %d, this protocol fixes it at 130560\n", model.hp.n_vocab);
        return 1;
    }

    m5::Engine engine;
    if (!m5::engine_init(model, ctx, kv, batch, dev, engine, err)) {
        std::fprintf(stderr, "maya-minicpm5: init failed: %s\n", err.c_str());
        return 1;
    }
    const double load_s =
        std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    std::fprintf(stderr, "maya-minicpm5: loaded in %.1f s (%s, ctx %d, kv %s)\n", load_s, path.c_str(), ctx,
                 kv == m5::KV_Q8 ? "q8" : kv == m5::KV_F16 ? "f16" : "f32");

    std::printf("READY\n");
    std::fflush(stdout);

    const size_t vocab = (size_t) model.hp.n_vocab;
    std::string line;
    std::vector<int32_t> ids;
    while (std::getline(std::cin, line)) {
        while (!line.empty() && (line.back() == '\r' || line.back() == ' ' || line.back() == '\t')) line.pop_back();
        size_t lead = 0;
        while (lead < line.size() && (line[lead] == ' ' || line[lead] == '\t')) ++lead;
        if (lead) line.erase(0, lead);
        if (line.empty()) continue;

        if (line == "RESET") {
            m5::engine_reset(engine);
            std::fprintf(stderr, "maya-minicpm5: KV reset\n");
            std::fflush(stderr);
            continue;
        }

        ids.clear();
        {
            const char* p = line.c_str();
            char* end = nullptr;
            while (true) {
                const long v = std::strtol(p, &end, 10);
                if (end == p) break;
                if (v < 0 || v >= (long) vocab) {
                    std::fprintf(stderr, "maya-minicpm5: token id %ld out of range\n", v);
                    ids.clear();
                    break;
                }
                ids.push_back((int32_t) v);
                p = end;
                while (*p == ' ' || *p == '\t') ++p;
                if (!*p) break;
            }
        }
        if (ids.empty()) {
            std::fprintf(stderr, "maya-minicpm5: no token ids on the line\n");
            continue;
        }

        const auto ta = std::chrono::steady_clock::now();
        if (!m5::engine_append(engine, ids.data(), (int) ids.size())) {
            std::fprintf(stderr, "maya-minicpm5: forward failed, KV left at %d\n", engine.pos);
            std::fflush(stderr);
            std::fflush(stdout);
            return 1;
        }
        const double dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - ta).count();
        std::fprintf(stderr, "maya-minicpm5: %zu token(s) in %.3f s (%.2f tok/s), pos %d\n", ids.size(), dt,
                     dt > 0 ? ids.size() / dt : 0.0, engine.pos);

        // Little-endian float32 by construction on every host Maya builds for; a byte order check would cost a copy.
        const size_t wrote = std::fwrite(engine.h_logits, sizeof(float), vocab, stdout);
        std::fflush(stdout);
        std::fflush(stderr);
        if (wrote != vocab) {
            std::fprintf(stderr, "maya-minicpm5: short write\n");
            return 1;
        }
    }
    return 0;
}
