// Minimal Chronos-Bolt inference: one series, CPU, one forecast block.
#include "ggml.h"
#include "ggml-cpu.h"
#include "gguf.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

struct Model {
    ggml_context * ctx  = nullptr;  // weights
    gguf_context * meta = nullptr;  // key/value metadata

    int key(const char * name) const {
        const std::string full = std::string("chronos-bolt.") + name;
        const int id = (int) gguf_find_key(meta, full.c_str());
        if (id < 0) throw std::runtime_error("missing key " + full);
        return id;
    }
    int u32(const char * name) const { return (int) gguf_get_val_u32(meta, key(name)); }

    ggml_tensor * get(const std::string & name) const {
        ggml_tensor * t = ggml_get_tensor(ctx, name.c_str());
        if (!t) throw std::runtime_error("missing tensor " + name);
        return t;
    }
};

// ---- building blocks ----

static ggml_tensor * linear(ggml_context * c, const Model & m, const std::string & name, ggml_tensor * x) {
    return ggml_mul_mat(c, m.get(name + ".weight"), x);
}

static ggml_tensor * norm(ggml_context * c, const Model & m, const std::string & name, ggml_tensor * x, float eps) {
    return ggml_mul(c, ggml_rms_norm(c, x, eps), m.get(name + ".weight"));
}

// patch_embd / output_patch: output(relu(hidden(x))) + residual(x), all with bias
static ggml_tensor * res_block(ggml_context * c, const Model & m, const std::string & p, ggml_tensor * x) {
    auto lin = [&](const char * n, ggml_tensor * in) {
        return ggml_add(c, linear(c, m, p + n, in), m.get(p + n + ".bias"));
    };
    return ggml_add(c, lin(".output", ggml_relu(c, lin(".hidden", x))), lin(".residual", x));
}

static ggml_tensor * ffn(ggml_context * c, const Model & m, const std::string & p, ggml_tensor * x, float eps) {
    ggml_tensor * h = norm(c, m, p + "ffn_norm", x, eps);
    h = ggml_relu(c, linear(c, m, p + "ffn_up", h));
    return ggml_add(c, x, linear(c, m, p + "ffn_down", h));
}

// q_in: [d_model, n_q], kv_in: [d_model, n_kv], bias: broadcastable to [n_kv, n_q, n_head]
static ggml_tensor * attention(ggml_context * c, const Model & m, const std::string & p,
                               ggml_tensor * q_in, ggml_tensor * kv_in, ggml_tensor * bias,
                               int n_head, int d_kv) {
    auto split = [&](const char * n, ggml_tensor * in) {  // -> [d_kv, n_tokens, n_head]
        ggml_tensor * t = linear(c, m, p + n, in);
        t = ggml_reshape_3d(c, t, d_kv, n_head, in->ne[1]);
        return ggml_cont(c, ggml_permute(c, t, 0, 2, 1, 3));
    };
    ggml_tensor * q = split("q", q_in);
    ggml_tensor * k = split("k", kv_in);
    ggml_tensor * v = split("v", kv_in);

    // T5 does NOT scale the scores by 1/sqrt(d_kv)
    ggml_tensor * probs = ggml_soft_max(c, ggml_add(c, ggml_mul_mat(c, k, q), bias));

    ggml_tensor * vt  = ggml_cont(c, ggml_permute(c, v, 1, 0, 2, 3));  // [n_kv, d_kv, n_head]
    ggml_tensor * out = ggml_mul_mat(c, vt, probs);                    // [d_kv, n_q, n_head]
    out = ggml_cont(c, ggml_permute(c, out, 0, 2, 1, 3));
    out = ggml_reshape_2d(c, out, d_kv * n_head, q_in->ne[1]);
    return linear(c, m, p + "o", out);
}

// ---- T5 relative position bucket (bidirectional, encoder only) ----

static int rel_bucket(int rel, int n_buckets, int max_dist) {  // rel = key_pos - query_pos
    const int half = n_buckets / 2;
    const int base = rel > 0 ? half : 0;
    const int d = std::abs(rel);
    const int max_exact = half / 2;
    if (d < max_exact) return base + d;
    const float frac = std::log((float) d / max_exact) / std::log((float) max_dist / max_exact);
    const int large = max_exact + (int) (frac * (half - max_exact));
    return base + std::min(large, half - 1);
}

// ---- forward ----

// returns n_quantiles * prediction_length values, row-major (quantile, time)
static std::vector<float> forecast(const Model & m, std::vector<float> series) {
    const int ctx_len = m.u32("context_length");
    const int d_model = m.u32("embedding_length");
    const int n_head  = m.u32("attention.head_count");
    const int d_kv    = m.u32("attention.key_length");
    const int n_enc   = m.u32("block_count");
    const int n_dec   = m.u32("decoder_block_count");
    const int patch   = m.u32("patch_size");
    const int stride  = m.u32("patch_stride");
    const int n_bkt   = m.u32("attention.relative_buckets_count");
    const int max_d   = m.u32("attention.relative_max_distance");
    const float eps   = gguf_get_val_f32(m.meta, m.key("attention.layer_norm_rms_epsilon"));
    const bool use_reg = gguf_get_val_bool(m.meta, m.key("use_reg_token"));

    // 1. truncate, then instance norm over observed values
    if ((int) series.size() > ctx_len) series.erase(series.begin(), series.end() - ctx_len);

    double sum = 0, sq = 0;
    int n_obs = 0;
    for (float x : series) if (!std::isnan(x)) { sum += x; n_obs++; }
    const float loc = n_obs ? (float) (sum / n_obs) : 0.0f;
    for (float x : series) if (!std::isnan(x)) sq += (double) (x - loc) * (x - loc);
    float scale = n_obs ? (float) std::sqrt(sq / n_obs) : 1.0f;
    if (scale == 0.0f) scale = 1e-5f;

    // 2. left-pad to a multiple of patch size, then build [values | mask] patches
    const int pad = (patch - (int) series.size() % patch) % patch;
    series.insert(series.begin(), pad, NAN);

    const int n_patch = ((int) series.size() - patch) / stride + 1;
    const int n = n_patch + (use_reg ? 1 : 0);

    std::vector<float> patches(2 * patch * n_patch, 0.0f);
    std::vector<bool> valid(n, false);
    for (int i = 0; i < n_patch; i++) {
        for (int j = 0; j < patch; j++) {
            const float x = series[i * stride + j];
            if (std::isnan(x)) continue;
            patches[i * 2 * patch + j]         = (x - loc) / scale;
            patches[i * 2 * patch + patch + j] = 1.0f;
            valid[i] = true;
        }
    }
    if (use_reg) valid[n - 1] = true;

    // 3. graph
    ggml_init_params params = { /*mem_size*/ 1024ull * 1024 * 1024, /*mem_buffer*/ nullptr, /*no_alloc*/ false };
    ggml_context * c = ggml_init(params);
    if (!c) throw std::runtime_error("ggml_init failed");

    ggml_tensor * inp = ggml_new_tensor_2d(c, GGML_TYPE_F32, 2 * patch, n_patch);
    std::memcpy(inp->data, patches.data(), ggml_nbytes(inp));

    // additive attention biases, filled on the host
    ggml_tensor * enc_bias   = ggml_new_tensor_3d(c, GGML_TYPE_F32, n, n, n_head);
    ggml_tensor * cross_bias = ggml_new_tensor_1d(c, GGML_TYPE_F32, n);
    const float * rel = (const float *) m.get("enc.blk.0.attn_rel_b.weight")->data;  // [n_head, n_bkt]
    for (int h = 0; h < n_head; h++)
        for (int q = 0; q < n; q++)
            for (int k = 0; k < n; k++)
                ((float *) enc_bias->data)[(h * n + q) * n + k] =
                    valid[k] ? rel[rel_bucket(k - q, n_bkt, max_d) * n_head + h] : -1e30f;
    for (int k = 0; k < n; k++) ((float *) cross_bias->data)[k] = valid[k] ? 0.0f : -1e30f;

    ggml_tensor * emb = m.get("token_embd.weight");  // [d_model, 2]
    auto token = [&](int id) { return ggml_view_2d(c, emb, d_model, 1, emb->nb[1], id * emb->nb[1]); };

    ggml_tensor * x = res_block(c, m, "patch_embd", inp);
    if (use_reg) x = ggml_concat(c, x, token(m.u32("reg_token_id")), 1);

    for (int i = 0; i < n_enc; i++) {
        const std::string p = "enc.blk." + std::to_string(i) + ".";
        ggml_tensor * h = norm(c, m, p + "attn_norm", x, eps);
        x = ggml_add(c, x, attention(c, m, p + "attn_", h, h, enc_bias, n_head, d_kv));
        x = ffn(c, m, p, x, eps);
    }
    ggml_tensor * enc = norm(c, m, "enc.output_norm", x, eps);

    ggml_tensor * y = token(m.u32("decoder_start_token_id"));
    for (int i = 0; i < n_dec; i++) {
        const std::string p = "dec.blk." + std::to_string(i) + ".";
        // self-attention over a single token reduces to o(v(x))
        ggml_tensor * h = norm(c, m, p + "attn_norm", y, eps);
        y = ggml_add(c, y, linear(c, m, p + "attn_o", linear(c, m, p + "attn_v", h)));
        h = norm(c, m, p + "cross_attn_norm", y, eps);
        y = ggml_add(c, y, attention(c, m, p + "cross_attn_", h, enc, cross_bias, n_head, d_kv));
        y = ffn(c, m, p, y, eps);
    }
    y = norm(c, m, "dec.output_norm", y, eps);
    ggml_tensor * out = res_block(c, m, "output_patch", y);

    ggml_cgraph * graph = ggml_new_graph(c);
    ggml_build_forward_expand(graph, out);
    if (ggml_graph_compute_with_ctx(c, graph, 4) != GGML_STATUS_SUCCESS) {
        ggml_free(c);
        throw std::runtime_error("graph compute failed");
    }

    // 4. undo instance norm
    const float * data = (const float *) out->data;
    std::vector<float> result(data, data + ggml_nelements(out));
    for (float & v : result) v = v * scale + loc;

    ggml_free(c);
    return result;
}

int main(int argc, char ** argv) try {
    if (argc != 3) {
        std::fprintf(stderr, "usage: %s model.gguf series.txt\n", argv[0]);
        return 1;
    }
    ggml_cpu_init();

    Model m;
    gguf_init_params params = { /*no_alloc*/ false, /*ctx*/ &m.ctx };
    m.meta = gguf_init_from_file(argv[1], params);
    if (!m.meta) throw std::runtime_error("could not load model");

    std::ifstream file(argv[2]);
    std::vector<float> series;
    for (std::string tok; file >> tok;) series.push_back(std::stof(tok));  // "nan" = missing
    if (series.empty()) throw std::runtime_error("empty or unreadable series");

    const std::vector<float> out = forecast(m, series);
    const int horizon = m.u32("prediction_length");
    for (size_t i = 0; i < out.size(); i++)
        std::printf("%g%c", out[i], (i + 1) % horizon ? ' ' : '\n');  // one row per quantile

    gguf_free(m.meta);
    ggml_free(m.ctx);
    return 0;
} catch (const std::exception & e) {
    std::fprintf(stderr, "error: %s\n", e.what());
    return 1;
}
