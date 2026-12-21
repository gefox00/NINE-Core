// NINE-Core Model Analyzer (nine-analyze)
// Pure C++20 read-only GGUF parser & architectural analyzer.
// Extracts architecture, layer/tensor breakdown, uniform-subblock Q4_K audit,
// Hybrid SWA/Global KV cache memory estimates (8K..1M), and DFlash-2 compatibility.

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <map>
#include <sstream>
#include <string>
#include <variant>
#include <vector>

namespace {

enum GgufType : uint32_t {
    GGUF_UINT8 = 0, GGUF_INT8 = 1, GGUF_UINT16 = 2, GGUF_INT16 = 3,
    GGUF_UINT32 = 4, GGUF_INT32 = 5, GGUF_FLOAT32 = 6, GGUF_BOOL = 7,
    GGUF_STRING = 8, GGUF_ARRAY = 9, GGUF_UINT64 = 10, GGUF_INT64 = 11,
    GGUF_FLOAT64 = 12
};

struct GgmlTypeInfo {
    const char* name;
    uint64_t block_size;
    uint64_t type_size;
};

GgmlTypeInfo get_ggml_type_info(uint32_t t) {
    switch (t) {
        case 0:  return {"F32",     1,   4};
        case 1:  return {"F16",     1,   2};
        case 2:  return {"Q4_0",   32,  18};
        case 3:  return {"Q4_1",   32,  20};
        case 6:  return {"Q5_0",   32,  22};
        case 7:  return {"Q5_1",   32,  24};
        case 8:  return {"Q8_0",   32,  34};
        case 9:  return {"Q8_1",   32,  36};
        case 10: return {"Q2_K",  256,  84};
        case 11: return {"Q3_K",  256, 110};
        case 12: return {"Q4_K",  256, 144};
        case 13: return {"Q5_K",  256, 176};
        case 14: return {"Q6_K",  256, 210};
        case 15: return {"Q8_K",  256, 292};
        case 16: return {"IQ2_XXS",256, 66};
        case 17: return {"IQ2_XS",256,  74};
        case 18: return {"IQ3_XXS",256, 98};
        case 19: return {"IQ1_S", 256,  50};
        case 20: return {"IQ4_NL", 32,  18};
        case 21: return {"IQ3_S", 256, 110};
        case 22: return {"IQ2_S", 256,  82};
        case 23: return {"IQ4_XS",256, 136};
        case 29: return {"IQ1_M", 256,  56};
        case 30: return {"BF16",    1,   2};
        case 39: return {"MXFP4",  32,  17};
        default: return {"UNKNOWN", 1,   0};
    }
}

template <typename T>
T read_pod(std::ifstream& f) {
    T v{};
    f.read(reinterpret_cast<char*>(&v), sizeof(T));
    return v;
}

std::string read_string(std::ifstream& f) {
    uint64_t n = read_pod<uint64_t>(f);
    std::string s(n, '\0');
    if (n > 0) f.read(&s[0], (std::streamsize)n);
    return s;
}

struct KvVal {
    std::string str;
    int64_t i64 = 0;
    double f64 = 0.0;
    bool b = false;
    std::vector<bool> bool_arr;
    bool is_str = false, is_int = false, is_float = false, is_bool = false, is_bool_arr = false;
};

void skip_scalar(std::ifstream& f, uint32_t t) {
    switch (t) {
        case GGUF_UINT8: case GGUF_INT8: case GGUF_BOOL: f.seekg(1, std::ios::cur); break;
        case GGUF_UINT16: case GGUF_INT16: f.seekg(2, std::ios::cur); break;
        case GGUF_UINT32: case GGUF_INT32: case GGUF_FLOAT32: f.seekg(4, std::ios::cur); break;
        case GGUF_UINT64: case GGUF_INT64: case GGUF_FLOAT64: f.seekg(8, std::ios::cur); break;
        case GGUF_STRING: { uint64_t n = read_pod<uint64_t>(f); f.seekg((std::streamoff)n, std::ios::cur); break; }
        default: break;
    }
}

KvVal read_kv_val(std::ifstream& f, uint32_t t, bool keep_bool_arr) {
    KvVal v;
    switch (t) {
        case GGUF_UINT8:   v.i64 = read_pod<uint8_t>(f);  v.is_int = true; break;
        case GGUF_INT8:    v.i64 = read_pod<int8_t>(f);   v.is_int = true; break;
        case GGUF_UINT16:  v.i64 = read_pod<uint16_t>(f); v.is_int = true; break;
        case GGUF_INT16:   v.i64 = read_pod<int16_t>(f);  v.is_int = true; break;
        case GGUF_UINT32:  v.i64 = read_pod<uint32_t>(f); v.is_int = true; break;
        case GGUF_INT32:   v.i64 = read_pod<int32_t>(f);  v.is_int = true; break;
        case GGUF_UINT64:  v.i64 = (int64_t)read_pod<uint64_t>(f); v.is_int = true; break;
        case GGUF_INT64:   v.i64 = read_pod<int64_t>(f);  v.is_int = true; break;
        case GGUF_FLOAT32: v.f64 = read_pod<float>(f);    v.is_float = true; break;
        case GGUF_FLOAT64: v.f64 = read_pod<double>(f);   v.is_float = true; break;
        case GGUF_BOOL:    v.b = (read_pod<uint8_t>(f) != 0); v.is_bool = true; break;
        case GGUF_STRING:  v.str = read_string(f); v.is_str = true; break;
        case GGUF_ARRAY: {
            uint32_t et = read_pod<uint32_t>(f);
            uint64_t cnt = read_pod<uint64_t>(f);
            if (keep_bool_arr && et == GGUF_BOOL && cnt <= 256) {
                v.is_bool_arr = true;
                v.bool_arr.reserve((size_t)cnt);
                for (uint64_t i = 0; i < cnt; ++i) v.bool_arr.push_back(read_pod<uint8_t>(f) != 0);
            } else {
                if (et == GGUF_STRING) {
                    for (uint64_t i = 0; i < cnt; ++i) skip_scalar(f, GGUF_STRING);
                } else {
                    size_t esz = 0;
                    switch (et) {
                        case GGUF_UINT8: case GGUF_INT8: case GGUF_BOOL: esz = 1; break;
                        case GGUF_UINT16: case GGUF_INT16: esz = 2; break;
                        case GGUF_UINT32: case GGUF_INT32: case GGUF_FLOAT32: esz = 4; break;
                        case GGUF_UINT64: case GGUF_INT64: case GGUF_FLOAT64: esz = 8; break;
                    }
                    f.seekg((std::streamoff)(esz * cnt), std::ios::cur);
                }
            }
            break;
        }
        default: break;
    }
    return v;
}

struct TensorInfo {
    std::string name;
    std::vector<uint64_t> dims;
    uint32_t type = 0;
    std::string type_name;
    uint64_t offset = 0;
    uint64_t n_elements = 0;
    uint64_t n_bytes = 0;
    int layer_idx = -1; // -1 for non-layer (embed/output)
    std::string category;
};

int parse_layer_idx(const std::string& name) {
    const std::string prefix = "blk.";
    if (name.rfind(prefix, 0) != 0) return -1;
    size_t dot = name.find('.', prefix.size());
    if (dot == std::string::npos) return -1;
    try {
        return std::stoi(name.substr(prefix.size(), dot - prefix.size()));
    } catch (...) {
        return -1;
    }
}

std::string classify_tensor(const std::string& name) {
    if (name.find("token_embd") != std::string::npos) return "embed";
    if (name.rfind("output.", 0) == 0) return "lm_head";
    if (name.find("ffn_") != std::string::npos) {
        if (name.find("norm") != std::string::npos) return "norm";
        if (name.find("exps") != std::string::npos || name.find("gate_inp") != std::string::npos) return "moe_ffn";
        return "ffn";
    }
    if (name.find("attn_") != std::string::npos) {
        if (name.find("norm") != std::string::npos) return "norm";
        return "attn";
    }
    if (name.find("norm") != std::string::npos) return "norm";
    return "other";
}

std::string json_escape(const std::string& s) {
    std::ostringstream o;
    for (char c : s) {
        if (c == '"') o << "\\\"";
        else if (c == '\\') o << "\\\\";
        else if (c == '\n') o << "\\n";
        else o << c;
    }
    return o.str();
}

double kv_bytes_per_elem(const std::string& kv_type) {
    if (kv_type == "f16" || kv_type == "bf16") return 2.0;
    if (kv_type == "q8_0") return 34.0 / 32.0;
    if (kv_type == "q4_1") return 20.0 / 32.0;
    if (kv_type == "q4_0") return 18.0 / 32.0;
    return 2.0;
}

} // namespace

int main(int argc, char** argv) {
    std::string model_path;
    std::string out_path;
    bool full_q4k_audit = false;

    for (int i = 1; i < argc; ++i) {
        if ((std::strcmp(argv[i], "--model") == 0 || std::strcmp(argv[i], "-m") == 0) && i + 1 < argc) {
            model_path = argv[++i];
        } else if ((std::strcmp(argv[i], "--output") == 0 || std::strcmp(argv[i], "-o") == 0) && i + 1 < argc) {
            out_path = argv[++i];
        } else if (std::strcmp(argv[i], "--full-q4k-audit") == 0) {
            full_q4k_audit = true;
        }
    }

    if (model_path.empty()) {
        std::fprintf(stderr, "Usage: nine-analyze --model <path.gguf> [--output <out.json>] [--full-q4k-audit]\n");
        return 1;
    }

    std::ifstream f(model_path, std::ios::binary);
    if (!f) {
        std::fprintf(stderr, "[nine-analyze] Cannot open %s\n", model_path.c_str());
        return 1;
    }

    char magic[4] = {};
    f.read(magic, 4);
    if (std::memcmp(magic, "GGUF", 4) != 0) {
        std::fprintf(stderr, "[nine-analyze] Invalid GGUF magic\n");
        return 1;
    }

    uint32_t version = read_pod<uint32_t>(f);
    uint64_t n_tensors = read_pod<uint64_t>(f);
    uint64_t n_kv = read_pod<uint64_t>(f);

    std::map<std::string, KvVal> kv;
    for (uint64_t i = 0; i < n_kv; ++i) {
        std::string key = read_string(f);
        uint32_t vt = read_pod<uint32_t>(f);
        bool keep_bool = (key.find("sliding_window_pattern") != std::string::npos);
        kv[key] = read_kv_val(f, vt, keep_bool);
    }

    std::string arch = kv.count("general.architecture") ? kv["general.architecture"].str : "unknown";
    auto get_i = [&](const std::string& suffix, int64_t def = 0) -> int64_t {
        std::string k = arch + "." + suffix;
        if (kv.count(k) && kv[k].is_int) return kv[k].i64;
        return def;
    };
    auto get_f = [&](const std::string& suffix, double def = 0.0) -> double {
        std::string k = arch + "." + suffix;
        if (kv.count(k) && kv[k].is_float) return kv[k].f64;
        return def;
    };

    int64_t n_layers = get_i("block_count", 0);
    int64_t n_embd   = get_i("embedding_length", 0);
    int64_t n_ff     = get_i("feed_forward_length", 0);
    int64_t n_head   = get_i("attention.head_count", 0);
    int64_t n_kv_head= get_i("attention.head_count_kv", n_head);
    int64_t head_dim = get_i("attention.key_length", (n_head > 0 ? n_embd / n_head : 0));
    int64_t swa_len  = get_i("attention.sliding_window", 0);
    int64_t ctx_len  = get_i("context_length", 0);
    int64_t vocab    = get_i("vocab_size", 0);
    int64_t n_experts = get_i("expert_count", 0);
    int64_t n_active_experts = get_i("expert_used_count", 0);
    double rope_base = get_f("rope.freq_base", 0.0);

    std::vector<bool> swa_pattern;
    if (kv.count(arch + ".attention.sliding_window_pattern")) {
        swa_pattern = kv[arch + ".attention.sliding_window_pattern"].bool_arr;
    }
    int n_swa_layers = 0, n_global_layers = 0;
    if (!swa_pattern.empty()) {
        for (bool is_swa : swa_pattern) {
            if (is_swa) ++n_swa_layers; else ++n_global_layers;
        }
    } else if (swa_len > 0) {
        n_swa_layers = (int)n_layers;
    } else {
        n_global_layers = (int)n_layers;
    }

    std::vector<TensorInfo> tensors;
    tensors.reserve((size_t)n_tensors);

    std::map<std::string, uint64_t> bytes_by_type;
    std::map<std::string, uint64_t> count_by_type;
    std::map<std::string, uint64_t> bytes_by_cat;
    std::vector<uint64_t> layer_bytes((size_t)std::max<int64_t>(n_layers, 0), 0);
    std::vector<uint64_t> layer_ffn_bytes((size_t)std::max<int64_t>(n_layers, 0), 0);
    std::vector<uint64_t> layer_attn_bytes((size_t)std::max<int64_t>(n_layers, 0), 0);

    uint64_t total_weight_bytes = 0;
    uint64_t total_params = 0;

    for (uint64_t i = 0; i < n_tensors; ++i) {
        TensorInfo ti;
        ti.name = read_string(f);
        uint32_t nd = read_pod<uint32_t>(f);
        ti.dims.resize(nd);
        ti.n_elements = 1;
        for (uint32_t d = 0; d < nd; ++d) {
            ti.dims[d] = read_pod<uint64_t>(f);
            ti.n_elements *= ti.dims[d];
        }
        ti.type = read_pod<uint32_t>(f);
        ti.offset = read_pod<uint64_t>(f);
        auto info = get_ggml_type_info(ti.type);
        ti.type_name = info.name;
        ti.n_bytes = (info.block_size > 0) ? (ti.n_elements / info.block_size) * info.type_size : 0;
        ti.layer_idx = parse_layer_idx(ti.name);
        ti.category = classify_tensor(ti.name);

        total_weight_bytes += ti.n_bytes;
        total_params += ti.n_elements;
        bytes_by_type[ti.type_name] += ti.n_bytes;
        count_by_type[ti.type_name] += 1;
        bytes_by_cat[ti.category] += ti.n_bytes;
        if (ti.layer_idx >= 0 && ti.layer_idx < (int)layer_bytes.size()) {
            layer_bytes[ti.layer_idx] += ti.n_bytes;
            if (ti.category == "ffn" || ti.category == "moe_ffn") layer_ffn_bytes[ti.layer_idx] += ti.n_bytes;
            if (ti.category == "attn") layer_attn_bytes[ti.layer_idx] += ti.n_bytes;
        }
        tensors.push_back(std::move(ti));
    }

    uint64_t alignment = kv.count("general.alignment") ? (uint64_t)kv["general.alignment"].i64 : 32ULL;
    uint64_t cur_pos = (uint64_t)f.tellg();
    uint64_t data_start = ((cur_pos + alignment - 1) / alignment) * alignment;

    // Audit Q4_K uniform sub-block property (exact group-256 lossless packing detection)
    uint64_t q4k_blocks_checked = 0;
    uint64_t q4k_blocks_uniform = 0;
    uint64_t q4k_tensors_checked = 0;
    uint64_t q4k_tensors_uniform = 0;
    std::vector<uint8_t> chunk_buf(144 * 256);

    for (const auto& ti : tensors) {
        if (ti.type != 12) continue; // Q4_K only
        uint64_t n_blocks = ti.n_bytes / 144;
        uint64_t to_check = full_q4k_audit ? n_blocks : std::min<uint64_t>(n_blocks, 64ULL);
        bool tensor_ok = true;
        uint64_t done = 0;
        f.seekg((std::streamoff)(data_start + ti.offset), std::ios::beg);
        while (done < to_check) {
            uint64_t batch = std::min<uint64_t>(256ULL, to_check - done);
            f.read(reinterpret_cast<char*>(chunk_buf.data()), (std::streamsize)(batch * 144));
            for (uint64_t b = 0; b < batch; ++b) {
                const uint8_t* sc = chunk_buf.data() + b * 144 + 4;
                uint8_t s0 = sc[0] & 63;
                uint8_t m0 = sc[4] & 63;
                bool uni = true;
                for (int j = 0; j < 4; ++j) {
                    if ((sc[j] & 63) != s0 || (sc[j + 4] & 63) != m0) { uni = false; break; }
                }
                if (uni) {
                    for (int j = 4; j < 8; ++j) {
                        uint8_t sj = (sc[j + 4] & 0x0F) | ((sc[j - 4] >> 6) << 4);
                        uint8_t mj = (sc[j + 4] >> 4)   | ((sc[j]     >> 6) << 4);
                        if (sj != s0 || mj != m0) { uni = false; break; }
                    }
                }
                ++q4k_blocks_checked;
                if (uni) ++q4k_blocks_uniform;
                else tensor_ok = false;
            }
            done += batch;
        }
        ++q4k_tensors_checked;
        if (tensor_ok) ++q4k_tensors_uniform;
    }

    bool uniform_q4k_g256 = (q4k_blocks_checked > 0 && q4k_blocks_checked == q4k_blocks_uniform);
    uint64_t q4g256_savings_bytes = uniform_q4k_g256 ? (bytes_by_type["Q4_K"] / 144) * 12 : 0;

    std::string model_class = (n_experts > 0) ? "MoE" : ((n_swa_layers > 0 && n_global_layers > 0) ? "Dense-Hybrid-SWA" : "Dense");

    // KV Cache estimate helper (bytes for K+V across all layers)
    auto calc_kv_mib = [&](int64_t ctx, const std::string& global_t, const std::string& swa_t) -> double {
        double elem_per_tok_layer = 2.0 * (double)n_kv_head * (double)head_dim; // K + V
        double g_bytes = (double)n_global_layers * (double)ctx * elem_per_tok_layer * kv_bytes_per_elem(global_t);
        int64_t eff_swa = (swa_len > 0) ? std::min<int64_t>(ctx, swa_len + 512) : ctx; // +ubatch slack
        double s_bytes = (double)n_swa_layers * (double)eff_swa * elem_per_tok_layer * kv_bytes_per_elem(swa_t);
        return (g_bytes + s_bytes) / (1024.0 * 1024.0);
    };

    std::ostringstream o;
    o << "{\n";
    o << "  \"schema_version\": \"nine_model_analysis_v1\",\n";
    o << "  \"model_path\": \"" << json_escape(model_path) << "\",\n";
    o << "  \"gguf_version\": " << version << ",\n";
    o << "  \"architecture\": \"" << json_escape(arch) << "\",\n";
    o << "  \"model_class\": \"" << model_class << "\",\n";
    o << "  \"name\": \"" << json_escape(kv.count("general.name") ? kv["general.name"].str : "") << "\",\n";
    o << "  \"license\": \"" << json_escape(kv.count("general.license") ? kv["general.license"].str : "") << "\",\n";
    o << "  \"total_params\": " << total_params << ",\n";
    o << "  \"total_weight_bytes\": " << total_weight_bytes << ",\n";
    o << "  \"total_weight_gib\": " << std::fixed << std::setprecision(4) << ((double)total_weight_bytes / (1024.0*1024*1024)) << ",\n";
    o << "  \"hparams\": {\n";
    o << "    \"n_layers\": " << n_layers << ",\n";
    o << "    \"n_swa_layers\": " << n_swa_layers << ",\n";
    o << "    \"n_global_layers\": " << n_global_layers << ",\n";
    o << "    \"sliding_window\": " << swa_len << ",\n";
    o << "    \"n_embd\": " << n_embd << ",\n";
    o << "    \"n_ff\": " << n_ff << ",\n";
    o << "    \"n_head\": " << n_head << ",\n";
    o << "    \"n_kv_head\": " << n_kv_head << ",\n";
    o << "    \"gqa_ratio\": " << (n_kv_head > 0 ? (n_head / n_kv_head) : 0) << ",\n";
    o << "    \"head_dim\": " << head_dim << ",\n";
    o << "    \"vocab_size\": " << vocab << ",\n";
    o << "    \"context_length\": " << ctx_len << ",\n";
    o << "    \"rope_freq_base\": " << std::setprecision(1) << rope_base << ",\n";
    o << "    \"n_experts\": " << n_experts << ",\n";
    o << "    \"n_active_experts\": " << n_active_experts << "\n";
    o << "  },\n";
    o << "  \"q4k_uniform_g256_audit\": {\n";
    o << "    \"full_scan\": " << (full_q4k_audit ? "true" : "false") << ",\n";
    o << "    \"tensors_checked\": " << q4k_tensors_checked << ",\n";
    o << "    \"tensors_uniform\": " << q4k_tensors_uniform << ",\n";
    o << "    \"blocks_checked\": " << q4k_blocks_checked << ",\n";
    o << "    \"blocks_uniform\": " << q4k_blocks_uniform << ",\n";
    o << "    \"is_lossless_g256_eligible\": " << (uniform_q4k_g256 ? "true" : "false") << ",\n";
    o << "    \"repack_savings_mib\": " << std::setprecision(2) << ((double)q4g256_savings_bytes / (1024.0*1024)) << ",\n";
    o << "    \"repacked_total_gib\": " << std::setprecision(4) << ((double)(total_weight_bytes - q4g256_savings_bytes) / (1024.0*1024*1024)) << "\n";
    o << "  },\n";

    o << "  \"weight_distribution_mib\": {\n";
    size_t ci = 0;
    for (const auto& [cat, b] : bytes_by_cat) {
        double pct = total_weight_bytes ? (100.0 * (double)b / (double)total_weight_bytes) : 0.0;
        o << "    \"" << cat << "\": {\"mib\": " << std::setprecision(2) << ((double)b / (1024.0*1024))
          << ", \"pct\": " << std::setprecision(2) << pct << "}"
          << (++ci < bytes_by_cat.size() ? "," : "") << "\n";
    }
    o << "  },\n";

    o << "  \"quant_types\": {\n";
    size_t qi = 0;
    for (const auto& [tn, b] : bytes_by_type) {
        o << "    \"" << tn << "\": {\"tensors\": " << count_by_type[tn]
          << ", \"mib\": " << std::setprecision(2) << ((double)b / (1024.0*1024)) << "}"
          << (++qi < bytes_by_type.size() ? "," : "") << "\n";
    }
    o << "  },\n";

    double avg_layer_mib = (n_layers > 0) ? ((double)(bytes_by_cat["ffn"] + bytes_by_cat["attn"] + bytes_by_cat["moe_ffn"]) / (double)n_layers / (1024.0*1024)) : 0.0;
    o << "  \"per_layer_avg_mib\": " << std::setprecision(3) << avg_layer_mib << ",\n";
    o << "  \"embed_mib\": " << ((double)bytes_by_cat["embed"] / (1024.0*1024)) << ",\n";
    o << "  \"lm_head_mib\": " << ((double)bytes_by_cat["lm_head"] / (1024.0*1024)) << ",\n";

    std::vector<int64_t> ctx_grid = {8192, 16384, 32768, 65536, 131072, 262144, 524288, 1048576};
    o << "  \"kv_cache_estimates_mib\": {\n";
    for (size_t i = 0; i < ctx_grid.size(); ++i) {
        int64_t ctx = ctx_grid[i];
        o << "    \"" << ctx << "\": {"
          << "\"f16_all\": " << std::setprecision(1) << calc_kv_mib(ctx, "f16", "f16") << ", "
          << "\"q8_global_f16_swa\": " << calc_kv_mib(ctx, "q8_0", "f16") << ", "
          << "\"q4_1_global_f16_swa\": " << calc_kv_mib(ctx, "q4_1", "f16") << ", "
          << "\"q4_1_all\": " << calc_kv_mib(ctx, "q4_1", "q4_1") << "}"
          << (i + 1 < ctx_grid.size() ? "," : "") << "\n";
    }
    o << "  },\n";
    o << "  \"dflash2_compatible\": " << (arch == "muse-glimmer" ? "true" : "false") << "\n";
    o << "}\n";

    if (!out_path.empty()) {
        std::ofstream ofs(out_path);
        if (!ofs) {
            std::fprintf(stderr, "[nine-analyze] Failed to write %s\n", out_path.c_str());
            return 1;
        }
        ofs << o.str();
        ofs.close();
        std::printf("[nine-analyze] Saved %s\n", out_path.c_str());
    }

    std::printf("=== NINE-Core Model Analysis: %s ===\n", arch.c_str());
    std::printf("Class: %s | Layers: %lld (%d SWA-%lld + %d Global) | Hidden: %lld | FFN: %lld | Heads: %lld/%lld (dim %lld)\n",
        model_class.c_str(), (long long)n_layers, n_swa_layers, (long long)swa_len, n_global_layers,
        (long long)n_embd, (long long)n_ff, (long long)n_head, (long long)n_kv_head, (long long)head_dim);
    std::printf("Weights: %.4f GiB (FFN %.1f%%, Attn %.1f%%, Embed %.1f MiB, LMHead %.1f MiB, AvgLayer %.1f MiB)\n",
        (double)total_weight_bytes / (1024.0*1024*1024),
        100.0 * (double)bytes_by_cat["ffn"] / (double)total_weight_bytes,
        100.0 * (double)bytes_by_cat["attn"] / (double)total_weight_bytes,
        (double)bytes_by_cat["embed"] / (1024.0*1024),
        (double)bytes_by_cat["lm_head"] / (1024.0*1024),
        avg_layer_mib);
    std::printf("Uniform-Subblock Q4_K Audit (%s): %llu/%llu blocks (%llu/%llu tensors) -> G256 eligible=%s (savings %.1f MiB -> %.4f GiB)\n",
        full_q4k_audit ? "FULL" : "SAMPLE",
        (unsigned long long)q4k_blocks_uniform, (unsigned long long)q4k_blocks_checked,
        (unsigned long long)q4k_tensors_uniform, (unsigned long long)q4k_tensors_checked,
        uniform_q4k_g256 ? "YES" : "NO",
        (double)q4g256_savings_bytes / (1024.0*1024),
        (double)(total_weight_bytes - q4g256_savings_bytes) / (1024.0*1024*1024));
    std::printf("KV Estimates (Q4_1 Global + F16 SWA): 8K=%.0f MiB | 32K=%.0f MiB | 128K=%.0f MiB | 512K=%.0f MiB | 1M=%.0f MiB\n",
        calc_kv_mib(8192, "q4_1", "f16"),
        calc_kv_mib(32768, "q4_1", "f16"),
        calc_kv_mib(131072, "q4_1", "f16"),
        calc_kv_mib(524288, "q4_1", "f16"),
        calc_kv_mib(1048576, "q4_1", "f16"));
    return 0;
}
