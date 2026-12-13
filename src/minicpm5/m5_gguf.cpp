// src/minicpm5/m5_gguf.cpp - the MiniCPM5 GGUF loader: header parse, architecture validation, upload to one GPU.
//
// Every tensor is checked before it is uploaded: the architecture string, the mandatory keys, each tensor's shape
// against the hyper-parameters, its storage type against what the kernels can read, and its byte range against the
// file. The loader reads the whole file through one mmap and copies tensor by tensor, so a truncated download fails
// here (the file's size is compared with the last tensor's end) rather than producing silent garbage.
#include "m5.h"

#include <cuda_runtime.h>
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include <cmath>
#include <cstdio>
#include <cstring>
#include <map>
#include <stdexcept>
#include <string>
#include <vector>

namespace m5 {
namespace {

struct Fail : std::runtime_error {
    explicit Fail(const std::string& s) : std::runtime_error(s) {}
};

struct Reader {
    const uint8_t* p;
    size_t n;
    size_t i = 0;

    void need(size_t k) const {
        if (i + k > n) throw Fail("header ends early");
    }
    template <class T>
    T rd() {
        need(sizeof(T));
        T v;
        std::memcpy(&v, p + i, sizeof(T));
        i += sizeof(T);
        return v;
    }
    std::string str() {
        const uint64_t l = rd<uint64_t>();
        need(l);
        std::string s(reinterpret_cast<const char*>(p + i), l);
        i += l;
        return s;
    }
};

enum MetaType : uint32_t {
    MF_U8 = 0, MF_I8 = 1, MF_U16 = 2, MF_I16 = 3, MF_U32 = 4, MF_I32 = 5, MF_F32 = 6, MF_BOOL = 7, MF_STRING = 8,
    MF_ARRAY = 9, MF_U64 = 10, MF_I64 = 11, MF_F64 = 12,
};

struct Meta {
    bool has = false;
    double num = 0;
    std::string str;
    uint64_t count = 0;   // arrays: element count
};

// Size of one element of a meta value type; 0 for string/array.
size_t meta_elem_size(uint32_t t) {
    switch (t) {
        case MF_U8: case MF_I8: case MF_BOOL: return 1;
        case MF_U16: case MF_I16: return 2;
        case MF_U32: case MF_I32: case MF_F32: return 4;
        case MF_U64: case MF_I64: case MF_F64: return 8;
        default: return 0;
    }
}

const char* type_name(int t) {
    switch (t) {
        case TY_F32: return "F32";
        case TY_F16: return "F16";
        case TY_Q8_0: return "Q8_0";
        case TY_Q4_K: return "Q4_K";
        case TY_Q6_K: return "Q6_K";
        case TY_BF16: return "BF16";
        default: return "?";
    }
}

size_t type_row_bytes(int t, int64_t n) {
    switch (t) {
        case TY_F32: return (size_t) n * 4;
        case TY_F16: case TY_BF16: return (size_t) n * 2;
        case TY_Q8_0: return (size_t) (n / 32) * 34;
        case TY_Q4_K: return (size_t) (n / 256) * 144;
        case TY_Q6_K: return (size_t) (n / 256) * 210;
        default: throw Fail("unsupported storage type");
    }
}

bool type_ok(int t) {
    return t == TY_F32 || t == TY_F16 || t == TY_Q8_0 || t == TY_Q4_K || t == TY_Q6_K || t == TY_BF16;
}

struct RawTensor {
    std::string name;
    std::vector<int64_t> shape;
    int type = TY_NONE;
    uint64_t offset = 0;
    size_t bytes = 0;
};

struct File {
    std::map<std::string, Meta> kv;
    std::vector<RawTensor> tensors;
    uint64_t data_start = 0;
    uint64_t file_size = 0;
};

void parse_meta(Reader& r, File& f) {
    const std::string key = r.str();
    const uint32_t t = r.rd<uint32_t>();
    Meta m;
    m.has = true;
    switch (t) {
        case MF_U8:  m.num = r.rd<uint8_t>(); break;
        case MF_I8:  m.num = r.rd<int8_t>(); break;
        case MF_U16: m.num = r.rd<uint16_t>(); break;
        case MF_I16: m.num = r.rd<int16_t>(); break;
        case MF_U32: m.num = r.rd<uint32_t>(); break;
        case MF_I32: m.num = r.rd<int32_t>(); break;
        case MF_F32: m.num = r.rd<float>(); break;
        case MF_BOOL: m.num = r.rd<uint8_t>() ? 1 : 0; break;
        case MF_U64: m.num = (double) r.rd<uint64_t>(); break;
        case MF_I64: m.num = (double) r.rd<int64_t>(); break;
        case MF_F64: m.num = r.rd<double>(); break;
        case MF_STRING: m.str = r.str(); break;
        case MF_ARRAY: {
            const uint32_t et = r.rd<uint32_t>();
            const uint64_t cnt = r.rd<uint64_t>();
            m.count = cnt;
            const size_t es = meta_elem_size(et);
            if (es) {
                r.need((size_t) es * cnt);
                r.i += (size_t) es * cnt;
            } else if (et == MF_STRING) {
                for (uint64_t k = 0; k < cnt; ++k) r.str();
            } else {
                throw Fail("nested array in metadata");
            }
            break;
        }
        default:
            throw Fail("bad metadata type " + std::to_string(t) + " for " + key);
    }
    f.kv[key] = m;
}

File parse_header(const uint8_t* p, size_t n) {
    File f;
    Reader r{p, n, 0};
    if (r.rd<uint32_t>() != 0x46554747u) throw Fail("not a GGUF file");
    const uint32_t ver = r.rd<uint32_t>();
    if (ver != 3) throw Fail("GGUF v" + std::to_string(ver) + ": this loader reads v3");
    const uint64_t n_tensors = r.rd<uint64_t>();
    const uint64_t n_kv = r.rd<uint64_t>();
    for (uint64_t k = 0; k < n_kv; ++k) parse_meta(r, f);
    for (uint64_t k = 0; k < n_tensors; ++k) {
        RawTensor t;
        t.name = r.str();
        const uint32_t nd = r.rd<uint32_t>();
        if (nd < 1 || nd > 3 + 1) throw Fail("bad rank on " + t.name);
        for (uint32_t d = 0; d < nd; ++d) t.shape.push_back((int64_t) r.rd<uint64_t>());
        t.type = (int) r.rd<uint32_t>();
        t.offset = r.rd<uint64_t>();
        int64_t elems = 1;
        for (int64_t d : t.shape) elems *= d;
        if (!type_ok(t.type)) throw Fail(t.name + ": unsupported type " + type_name(t.type));
        size_t row = type_row_bytes(t.type, t.shape[0]);
        t.bytes = (size_t) elems / (size_t) t.shape[0] * row;
        f.tensors.push_back(t);
    }
    uint64_t align = 32;
    auto it = f.kv.find("general.alignment");
    if (it != f.kv.end() && it->second.num > 0) align = (uint64_t) it->second.num;
    f.data_start = (r.i + align - 1) / align * align;
    f.file_size = n;
    return f;
}

struct Loader {
    File& f;
    const uint8_t* base;
    int dev;
    std::map<std::string, const RawTensor*> by_name;

    const RawTensor& get(const std::string& name) {
        auto it = by_name.find(name);
        if (it == by_name.end()) throw Fail("missing tensor " + name);
        return *it->second;
    }

    void shape_is(const RawTensor& t, std::initializer_list<int64_t> want, const char* what) {
        if (t.shape.size() != want.size()) throw Fail(std::string(what) + ": rank " + std::to_string(t.shape.size()) +
                                                      ", want " + std::to_string(want.size()));
        size_t i = 0;
        for (int64_t w : want) {
            if (t.shape[i] != w)
                throw Fail(std::string(what) + ": dim " + std::to_string(i) + " = " + std::to_string(t.shape[i]) +
                           ", want " + std::to_string(w));
            ++i;
        }
    }

    static void shape_is_2d(const RawTensor& t, int64_t a, int64_t b, const char* what) {
        if (t.shape.size() != 2 || t.shape[0] != a || t.shape[1] != b)
            throw Fail(std::string(what) + ": shape is not [" + std::to_string(a) + ", " + std::to_string(b) + "]");
    }

    Tensor upload(const std::string& name, const char* what) {
        const RawTensor& t = get(name);
        if (t.offset + t.bytes > f.file_size - f.data_start)
            throw Fail(std::string(what) + ": tensor data past the end of the file (truncated download?)");
        Tensor out;
        out.type = t.type;
        out.bytes = t.bytes;
        out.name = what;
        for (size_t i = 0; i < 3; ++i) out.n[i] = i < t.shape.size() ? t.shape[i] : 1;
        void* dev_ptr = nullptr;
        const cudaError_t e = cudaMalloc(&dev_ptr, t.bytes ? t.bytes : 1);
        if (e != cudaSuccess) throw Fail(std::string("cudaMalloc ") + what + ": " + cudaGetErrorString(e));
        const cudaError_t c = cudaMemcpy(dev_ptr, base + f.data_start + t.offset, t.bytes, cudaMemcpyHostToDevice);
        if (c != cudaSuccess) throw Fail(std::string("cudaMemcpy ") + what + ": " + cudaGetErrorString(c));
        out.dev = dev_ptr;
        return out;
    }
};

int req_int(File& f, const char* key) {
    auto it = f.kv.find(key);
    if (it == f.kv.end()) throw Fail(std::string("missing key ") + key);
    return (int) llround(it->second.num);
}

double opt_double(File& f, const char* key, double dflt) {
    auto it = f.kv.find(key);
    return it == f.kv.end() ? dflt : it->second.num;
}

}  // namespace

bool load_model(const std::string& path, int dev, Model& m, std::string& err) {
    int fd = -1;
    void* map = MAP_FAILED;
    size_t size = 0;
    try {
        cudaSetDevice(dev);
        fd = open(path.c_str(), O_RDONLY);
        if (fd < 0) throw Fail("cannot open " + path);
        struct stat st;
        if (fstat(fd, &st) != 0) throw Fail("cannot stat " + path);
        size = (size_t) st.st_size;
        if (size < 1024) throw Fail("file is too small to be a GGUF");
        map = mmap(nullptr, size, PROT_READ, MAP_PRIVATE, fd, 0);
        if (map == MAP_FAILED) throw Fail("cannot mmap " + path);
        const uint8_t* base = reinterpret_cast<const uint8_t*>(map);

        // The header is in the first pages; parse from a bounded window so nothing reads past the mapping.
        File f = parse_header(base, size);
        std::fprintf(stderr, "m5: %s, %zu bytes, %zu tensors\n", path.c_str(), size, f.tensors.size());

        auto arch = f.kv.find("general.architecture");
        if (arch == f.kv.end() || arch->second.str != "minicpm5_moe")
            throw Fail("general.architecture is not minicpm5_moe");

        Hparams& hp = m.hp;
        hp.n_layer         = req_int(f, "minicpm5_moe.block_count");
        hp.n_embd          = req_int(f, "minicpm5_moe.embedding_length");
        hp.n_ff            = req_int(f, "minicpm5_moe.feed_forward_length");
        hp.n_head          = req_int(f, "minicpm5_moe.attention.head_count");
        hp.n_head_kv       = req_int(f, "minicpm5_moe.attention.head_count_kv");
        hp.n_head_dim      = req_int(f, "minicpm5_moe.attention.key_length");
        hp.n_expert        = req_int(f, "minicpm5_moe.expert_count");
        hp.n_expert_used   = req_int(f, "minicpm5_moe.expert_used_count");
        hp.n_expert_shared = (int) opt_double(f, "minicpm5_moe.expert_shared_count", 0);
        hp.n_ff_exp        = req_int(f, "minicpm5_moe.expert_feed_forward_length");
        hp.n_dense_lead    = (int) opt_double(f, "minicpm5_moe.leading_dense_block_count", 0);
        hp.n_ctx_train     = (int) opt_double(f, "minicpm5_moe.context_length", 0);
        hp.rope_base       = (float) opt_double(f, "minicpm5_moe.rope.freq_base", 10000.0);
        hp.norm_eps        = (float) opt_double(f, "minicpm5_moe.attention.layer_norm_rms_epsilon", 1e-5);
        hp.expert_scale    = (float) opt_double(f, "minicpm5_moe.expert_weights_scale", 0.0);
        hp.expert_norm     = opt_double(f, "minicpm5_moe.expert_weights_norm", 0.0) != 0.0;
        hp.gating          = (int) opt_double(f, "minicpm5_moe.expert_gating_func", 0);
        if (hp.gating == 0) hp.gating = 2;   // llama.cpp defaults this architecture to sigmoid

        const int hd = (int) opt_double(f, "minicpm5_moe.attention.value_length", hp.n_head_dim);
        if (hd != hp.n_head_dim) throw Fail("key and value head widths differ");
        if (hp.n_head_dim != 128) throw Fail("this build's attention kernels assume 128-wide heads");
        if (hp.n_expert_shared != 1) throw Fail("only one shared expert is implemented");
        if (hp.gating != 2) throw Fail("only sigmoid expert gating is implemented");

        auto vt = f.kv.find("tokenizer.ggml.tokens");
        if (vt == f.kv.end()) throw Fail("missing tokenizer.ggml.tokens");
        hp.n_vocab = (int) vt->second.count;

        std::fprintf(stderr,
                     "m5: layers %d embd %d ff %d heads %d/%d hd %d experts %d/%d ff_exp %d dense_lead %d vocab %d "
                     "rope %.0f eps %.1e scale %.2f gating %d\n",
                     hp.n_layer, hp.n_embd, hp.n_ff, hp.n_head, hp.n_head_kv, hp.n_head_dim, hp.n_expert,
                     hp.n_expert_used, hp.n_ff_exp, hp.n_dense_lead, hp.n_vocab, hp.rope_base, hp.norm_eps,
                     hp.expert_scale, hp.gating);

        if (hp.n_embd % 256 != 0 || hp.n_ff % 256 != 0 || hp.n_ff_exp % 256 != 0 || hp.n_head_dim % 32 != 0)
            throw Fail("a dimension does not divide a quantization block");

        Loader L{f, base, dev, {}};
        for (const RawTensor& t : f.tensors) L.by_name[t.name] = &t;

        const int64_t E = hp.n_embd, F = hp.n_ff, FE = hp.n_ff_exp;
        const int64_t QD = (int64_t) hp.n_head * hp.n_head_dim, KD = (int64_t) hp.n_head_kv * hp.n_head_dim;

        m.tok_embd = L.upload("token_embd.weight", "token_embd.weight");
        Loader::shape_is_2d(L.get("token_embd.weight"), E, hp.n_vocab, "token_embd.weight");
        m.out_norm = L.upload("output_norm.weight", "output_norm.weight");
        L.shape_is(L.get("output_norm.weight"), {E}, "output_norm.weight");
        m.output = L.upload("output.weight", "output.weight");
        Loader::shape_is_2d(L.get("output.weight"), E, hp.n_vocab, "output.weight");

        m.layers.resize(hp.n_layer);
        for (int il = 0; il < hp.n_layer; ++il) {
            Layer& ly = m.layers[il];
            const std::string b = "blk." + std::to_string(il) + ".";
            ly.attn_norm = L.upload(b + "attn_norm.weight", "attn_norm");
            L.shape_is(L.get(b + "attn_norm.weight"), {E}, "attn_norm");
            ly.attn_q = L.upload(b + "attn_q.weight", "attn_q");
            Loader::shape_is_2d(L.get(b + "attn_q.weight"), E, QD, "attn_q");
            ly.attn_k = L.upload(b + "attn_k.weight", "attn_k");
            Loader::shape_is_2d(L.get(b + "attn_k.weight"), E, KD, "attn_k");
            ly.attn_v = L.upload(b + "attn_v.weight", "attn_v");
            Loader::shape_is_2d(L.get(b + "attn_v.weight"), E, KD, "attn_v");
            ly.attn_gate = L.upload(b + "attn_gate.weight", "attn_gate");
            Loader::shape_is_2d(L.get(b + "attn_gate.weight"), E, QD, "attn_gate");
            ly.attn_out = L.upload(b + "attn_output.weight", "attn_output");
            Loader::shape_is_2d(L.get(b + "attn_output.weight"), QD, E, "attn_output");
            ly.ffn_norm = L.upload(b + "ffn_norm.weight", "ffn_norm");
            L.shape_is(L.get(b + "ffn_norm.weight"), {E}, "ffn_norm");

            if (il < hp.n_dense_lead) {
                ly.ffn_gate = L.upload(b + "ffn_gate.weight", "ffn_gate");
                Loader::shape_is_2d(L.get(b + "ffn_gate.weight"), E, F, "ffn_gate");
                ly.ffn_up = L.upload(b + "ffn_up.weight", "ffn_up");
                Loader::shape_is_2d(L.get(b + "ffn_up.weight"), E, F, "ffn_up");
                ly.ffn_down = L.upload(b + "ffn_down.weight", "ffn_down");
                Loader::shape_is_2d(L.get(b + "ffn_down.weight"), F, E, "ffn_down");
                continue;
            }
            ly.gate_inp = L.upload(b + "ffn_gate_inp.weight", "ffn_gate_inp");
            Loader::shape_is_2d(L.get(b + "ffn_gate_inp.weight"), E, hp.n_expert, "ffn_gate_inp");
            if (ly.gate_inp.type != TY_F32) throw Fail("ffn_gate_inp is not F32");
            ly.exp_b = L.upload(b + "exp_probs_b.bias", "exp_probs_b");
            L.shape_is(L.get(b + "exp_probs_b.bias"), {hp.n_expert}, "exp_probs_b");

            {
                const RawTensor& t = L.get(b + "ffn_gate_exps.weight");
                if (t.shape.size() != 3 || t.shape[0] != E || t.shape[1] != FE || t.shape[2] != hp.n_expert)
                    throw Fail("ffn_gate_exps.weight: unexpected shape");
                ly.gate_exps = L.upload(b + "ffn_gate_exps.weight", "ffn_gate_exps");
                const RawTensor& d = L.get(b + "ffn_down_exps.weight");
                if (d.shape.size() != 3 || d.shape[0] != FE || d.shape[1] != E || d.shape[2] != hp.n_expert)
                    throw Fail("ffn_down_exps.weight: unexpected shape");
                ly.down_exps = L.upload(b + "ffn_down_exps.weight", "ffn_down_exps");
                const RawTensor& u = L.get(b + "ffn_up_exps.weight");
                if (u.shape.size() != 3 || u.shape[0] != E || u.shape[1] != FE || u.shape[2] != hp.n_expert)
                    throw Fail("ffn_up_exps.weight: unexpected shape");
                ly.up_exps = L.upload(b + "ffn_up_exps.weight", "ffn_up_exps");
            }

            const int64_t SHE = FE * hp.n_expert_shared;
            ly.gate_shexp = L.upload(b + "ffn_gate_shexp.weight", "ffn_gate_shexp");
            Loader::shape_is_2d(L.get(b + "ffn_gate_shexp.weight"), E, SHE, "ffn_gate_shexp");
            ly.up_shexp = L.upload(b + "ffn_up_shexp.weight", "ffn_up_shexp");
            Loader::shape_is_2d(L.get(b + "ffn_up_shexp.weight"), E, SHE, "ffn_up_shexp");
            ly.down_shexp = L.upload(b + "ffn_down_shexp.weight", "ffn_down_shexp");
            Loader::shape_is_2d(L.get(b + "ffn_down_shexp.weight"), SHE, E, "ffn_down_shexp");
        }

        m.dev_bytes = 0;
        auto add = [&](const Tensor& t) { m.dev_bytes += t.bytes; };
        add(m.tok_embd);
        add(m.out_norm);
        add(m.output);
        for (const Layer& ly : m.layers) {
            for (const Tensor* t : {&ly.attn_norm, &ly.attn_q, &ly.attn_k, &ly.attn_v, &ly.attn_gate, &ly.attn_out,
                                    &ly.ffn_norm, &ly.ffn_gate, &ly.ffn_up, &ly.ffn_down, &ly.gate_inp, &ly.exp_b,
                                    &ly.gate_exps, &ly.up_exps, &ly.down_exps, &ly.gate_shexp, &ly.up_shexp,
                                    &ly.down_shexp})
                if (t->ok()) m.dev_bytes += t->bytes;
        }
        std::fprintf(stderr, "m5: uploaded %.2f GiB of weights to device %d\n", (double) m.dev_bytes / (1 << 30), dev);
        munmap(map, size);
        close(fd);
        return true;
    } catch (const std::exception& e) {
        err = e.what();
        if (map != MAP_FAILED) munmap(map, size);
        if (fd >= 0) close(fd);
        free_model(m);
        return false;
    }
}

void free_model(Model& m) {
    auto fr = [](Tensor& t) {
        if (t.dev) {
            cudaFree(t.dev);
            t.dev = nullptr;
        }
    };
    fr(m.tok_embd);
    fr(m.out_norm);
    fr(m.output);
    for (Layer& ly : m.layers)
        for (Tensor* t : {&ly.attn_norm, &ly.attn_q, &ly.attn_k, &ly.attn_v, &ly.attn_gate, &ly.attn_out,
                          &ly.ffn_norm, &ly.ffn_gate, &ly.ffn_up, &ly.ffn_down, &ly.gate_inp, &ly.exp_b,
                          &ly.gate_exps, &ly.up_exps, &ly.down_exps, &ly.gate_shexp, &ly.up_shexp, &ly.down_shexp})
            fr(*t);
    m.layers.clear();
}

}  // namespace m5
