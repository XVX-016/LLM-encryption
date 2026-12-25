// T3.1: one encrypted plaintext-weight matmul on the GPU.
// Activation X[32,128] times W[128,128] (real BERT-Tiny layer-0 Q weight,
// transposed to [in,out], bias excluded) using BSGS diagonal packing.
// Context: smallest valid T1.10 context = multDepth 1, dnum 1, ringDim 16384.
// Args: <dir with x.bin w.bin y_ref.bin> (float64 row-major).
// Writes <dir>/y_got.bin (32x128 float64 row-major) and appends JSONL.
#include <fideslib.hpp>
#include <openfhe.h>
#include <CKKS/Context.cuh>
#include <CKKS/KeySwitchingKey.cuh>

#include <cuda_runtime.h>
#include <unistd.h>
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

using namespace fideslib;

static const char* LIB_COMMIT = "ba79c3c2f66b8c57ad615f3ea0fa6daacea223ad";
static const char* OUT_PATH = "results/raw/t3_1.jsonl";
static const int ROWS = 32;
static const int IN_DIM = 128;
static const int OUT_DIM = 128;
static const int RING_DIM_TARGET = 16384;
static const int SLOTS = RING_DIM_TARGET / 2;  // 8192
static const int B = 10;                       // bsgs_best(128) from T3.0 simulator
static const int Q = (IN_DIM + B - 1) / B;     // 13
static const int N_RUNS = 20;

static double gpu_used_mb() {
    size_t fr = 0, tot = 0;
    if (cudaMemGetInfo(&fr, &tot) != cudaSuccess) return -1.0;
    return (double)(tot - fr) / (1024.0 * 1024.0);
}

static double host_rss_mb() {
    std::ifstream in("/proc/self/statm");
    long size = 0, resident = 0;
    if (!(in >> size >> resident)) return -1.0;
    return (double)resident * (double)sysconf(_SC_PAGESIZE) / (1024.0 * 1024.0);
}

static std::string git_commit() {
    char buf[128] = {0};
    FILE* f = popen("git rev-parse HEAD", "r");
    if (!f) return "";
    if (!fgets(buf, sizeof(buf), f)) { pclose(f); return ""; }
    pclose(f);
    std::string s(buf);
    while (!s.empty() && (s.back() == '\n' || s.back() == '\r')) s.pop_back();
    return s;
}

static std::string json_escape(const std::string& s) {
    std::ostringstream o;
    for (char c : s) {
        switch (c) {
            case '"': o << "\\\""; break;
            case '\\': o << "\\\\"; break;
            case '\n': o << "\\n"; break;
            case '\r': o << "\\r"; break;
            case '\t': o << "\\t"; break;
            default: o << c;
        }
    }
    return o.str();
}

static double median_vec(std::vector<double> v) {
    std::sort(v.begin(), v.end());
    size_t n = v.size();
    if (n == 0) return -1.0;
    if (n % 2 == 0) return (v[n / 2 - 1] + v[n / 2]) / 2.0;
    return v[n / 2];
}

static bool read_doubles(const std::string& path, size_t count, std::vector<double>& out) {
    std::ifstream in(path, std::ios::binary);
    if (!in) return false;
    out.resize(count);
    in.read(reinterpret_cast<char*>(out.data()), (std::streamsize)(count * sizeof(double)));
    return (size_t)in.gcount() == count * sizeof(double);
}

// Pre-rotated diagonal plaintext for k = q*B + r.
// P_k[blk*32 + row] = W[(c + k) mod 128, c] with c = blk mod 128;
// then rotate by -q*B blocks (left-shift convention of OpenFHE EvalRotate):
// D'[blk*32 + row] = P_k[((blk - q*B) mod 256)*32 + row].
static void build_plaintext(const std::vector<double>& W, int k, int q, std::vector<double>& buf) {
    buf.assign(SLOTS, 0.0);
    for (int blk = 0; blk < 256; blk++) {
        int src = ((blk - q * B) % 256 + 256) % 256;
        int c = src % OUT_DIM;
        int i = (c + k) % IN_DIM;
        double val = W[(size_t)i * OUT_DIM + c];
        for (int row = 0; row < ROWS; row++) buf[(size_t)blk * ROWS + row] = val;
    }
}

struct GpuKeyMem {
    bool ok = false;
    int n_rot_keys = 0;
    double rot_key_bytes = 0.0;
    double eval_key_bytes = 0.0;
    double precomp_bytes = 0.0;
    double aux_bytes = 0.0;
};

static GpuKeyMem gpu_key_mem(CryptoContext<DCRTPoly>& cc) {
    GpuKeyMem out;
    if (!cc || !cc->gpu.has_value()) return out;
    try {
        auto& gpuCtx = std::any_cast<FIDESlib::CKKS::Context&>(cc->gpu);
        if (!gpuCtx) return out;
        out.precomp_bytes = (double)gpuCtx->getPrecomputationsBytes();
        out.aux_bytes = (double)gpuCtx->getAuxBuffersBytes();
        for (auto& entry : gpuCtx->precom.keys) {
            auto& kp = entry.second;
            if (kp.eval_key) out.eval_key_bytes += (double)kp.eval_key->getMemoryUsage();
            for (auto& rk : kp.rot_keys) {
                out.rot_key_bytes += (double)rk.second.getMemoryUsage();
                out.n_rot_keys++;
            }
        }
        out.ok = true;
    } catch (...) {
        out.ok = false;
    }
    return out;
}

int main(int argc, char** argv) {
    setbuf(stdout, nullptr);
    setbuf(stderr, nullptr);
    bool real = argc == 3 && std::string(argv[2]) == "--sst2";
    if (argc != 2 && !real) {
        fprintf(stderr, "usage: %s <data_dir>\n", argv[0]);
        return 2;
    }
    const std::string dir = argv[1];
    auto now = []() { return std::chrono::steady_clock::now(); };
    auto ms_since = [](std::chrono::steady_clock::time_point t0) {
        return std::chrono::duration<double, std::milli>(
                   std::chrono::steady_clock::now() - t0)
            .count();
    };

    std::vector<double> X, W, Yref;
    if (!read_doubles(dir + "/x.bin", (size_t)ROWS * IN_DIM, X) ||
        !read_doubles(dir + "/w.bin", (size_t)IN_DIM * OUT_DIM, W) ||
        !read_doubles(dir + "/y_ref.bin", (size_t)ROWS * OUT_DIM, Yref)) {
        fprintf(stderr, "T31_FAIL cannot read input binaries from %s\n", dir.c_str());
        return 2;
    }

    const double gpu_before_ctx = gpu_used_mb();
    double context_init_gpu = -1.0, context_init_delta = -1.0, context_init_ms = -1.0;
    uint32_t ring_dim = 0;
    size_t q_limbs = 0, p_limbs = 0;
    std::string stage = "context";
    std::string error;
    bool ok = false;
    int rot_keys_added = 0;
    double keygen_ms = -1.0, relin_ms = -1.0, rot_keygen_ms = -1.0, load_ms = -1.0;
    double load_ctx_ms = -1.0;
    bool load_fits = false;
    GpuKeyMem gkm;
    double gpu_after_load = -1.0;
    double hmult_ms = -1.0, hrotate_ms = -1.0;
    double encode_ms = -1;
    double matmul_med = -1.0, matmul_min = -1.0, matmul_max = -1.0;
    std::vector<double> matmul_times;
    double max_abs_err = -1.0;
    double max_ref_abs = -1.0;
    int rot_count_per_matmul = 0;
    int plain_mult_count_per_matmul = 0;
    int add_count_per_matmul = 0;
    int shift_count = 0;
    std::vector<int> shifts;
    double gpu_after_ops = -1.0;
    std::atomic<double> peak_mb{gpu_before_ctx};
    std::atomic<bool> stop{false};
    std::thread sampler;
    bool sampler_started = false;

    CryptoContext<DCRTPoly> cc = nullptr;
    KeyPair<DCRTPoly> keys;

    try {
        stage = "context";
        auto t0 = now();
        CCParams<CryptoContextCKKSRNS> p;
        p.SetMultiplicativeDepth(1);
        p.SetScalingModSize(59);
        p.SetFirstModSize(60);
        p.SetBatchSize(SLOTS);
        p.SetSecurityLevel(HEStd_128_classic);
        p.SetScalingTechnique(FLEXIBLEAUTO);
        p.SetKeySwitchTechnique(HYBRID);
        p.SetSecretKeyDist(UNIFORM_TERNARY);
        p.SetNumLargeDigits(1);
        p.SetDevices({0});
        cc = GenCryptoContext(p);
        context_init_ms = ms_since(t0);
        ring_dim = cc->GetRingDimension();
        if ((int)ring_dim != RING_DIM_TARGET) {
            throw std::runtime_error("ring_dim " + std::to_string(ring_dim) +
                                     " != target 16384 (T1.10 smallest valid context)");
        }
        {
            // Derive Q/P limb counts through OpenFHE with the same parameters.
            lbcrypto::CCParams<lbcrypto::CryptoContextCKKSRNS> op;
            op.SetMultiplicativeDepth(1);
            op.SetScalingModSize(59);
            op.SetFirstModSize(60);
            op.SetBatchSize(SLOTS);
            op.SetSecurityLevel(lbcrypto::HEStd_128_classic);
            op.SetScalingTechnique(lbcrypto::FLEXIBLEAUTO);
            op.SetKeySwitchTechnique(lbcrypto::HYBRID);
            op.SetSecretKeyDist(lbcrypto::UNIFORM_TERNARY);
            op.SetNumLargeDigits(1);
            auto occ = lbcrypto::GenCryptoContext(op);
            auto cryptoParams = std::dynamic_pointer_cast<lbcrypto::CryptoParametersCKKSRNS>(
                occ->GetCryptoParameters());
            if (cryptoParams) {
                auto elem = cryptoParams->GetElementParams();
                q_limbs = elem ? elem->GetParams().size() : 0;
                auto paramsP = cryptoParams->GetParamsP();
                p_limbs = paramsP ? paramsP->GetParams().size() : 0;
            }
        }
        context_init_gpu = gpu_used_mb();
        context_init_delta = context_init_gpu - gpu_before_ctx;
        printf("T31_CONTEXT depth=1 dnum=1 ring_dim=%u q_limbs=%zu p_limbs=%zu slots=%d gpu_mb=%.3f delta_gpu_mb=%.3f ms=%.3f\n",
               ring_dim, q_limbs, p_limbs, SLOTS, context_init_gpu, context_init_delta, context_init_ms);
        cc->Enable(PKE);
        cc->Enable(KEYSWITCH);
        cc->Enable(LEVELEDSHE);

        sampler = std::thread([&]() {
            while (!stop.load()) {
                double u = gpu_used_mb();
                double prev = peak_mb.load();
                while (u > prev && !peak_mb.compare_exchange_weak(prev, u)) {}
                std::this_thread::sleep_for(std::chrono::milliseconds(2));
            }
        });
        sampler_started = true;

        // Unique BSGS rotation shifts in slots: 32*k for k = 1..B-1 and q*B.
        for (int r = 1; r < B; r++) shifts.push_back(32 * r);
        for (int q = 1; q < Q; q++) {
            if (q * B < IN_DIM) shifts.push_back(32 * q * B);
        }
        shift_count = (int)shifts.size();

        stage = "keygen";
        auto t1 = now();
        keys = cc->KeyGen();
        keygen_ms = ms_since(t1);
        stage = "relin_keygen";
        t1 = now();
        cc->EvalMultKeyGen(keys.secretKey);
        relin_ms = ms_since(t1);
        stage = "rotation_keygen";
        t1 = now();
        cc->EvalRotateKeyGen(keys.secretKey, shifts);
        rot_keys_added = (int)shifts.size();
        rot_keygen_ms = ms_since(t1);

        stage = "load_context";
        t1 = now();
        try {
            cc->LoadContext(keys.publicKey);
            cudaDeviceSynchronize();
            load_fits = true;
        } catch (const std::exception& e) {
            error = e.what();
            load_fits = false;
        }
        load_ms = ms_since(t1);
        gpu_after_load = gpu_used_mb();
        printf("T31_LOAD fits=%d ms=%.3f gpu_mb=%.3f error=%s\n", load_fits ? 1 : 0, load_ms,
               gpu_after_load, error.c_str());
        if (!load_fits) throw std::runtime_error("LoadContext failed: " + error);

        gkm = gpu_key_mem(cc);
        if (gkm.ok) {
            printf("T31_KEYMEM n_rot=%d rot_mb_per_key=%.6f rot_total_mb=%.3f eval_mb=%.3f precomp_mb=%.3f aux_mb=%.3f\n",
                   gkm.n_rot_keys,
                   gkm.n_rot_keys ? gkm.rot_key_bytes / gkm.n_rot_keys / (1024.0 * 1024.0) : 0.0,
                   gkm.rot_key_bytes / (1024.0 * 1024.0),
                   gkm.eval_key_bytes / (1024.0 * 1024.0),
                   gkm.precomp_bytes / (1024.0 * 1024.0),
                   gkm.aux_bytes / (1024.0 * 1024.0));
        }

        // Pack X: V[blk*32 + row] = X[row, blk mod 128], replicated over 256 blocks.
        std::vector<double> packed_x(SLOTS, 0.0);
        for (int blk = 0; blk < 256; blk++) {
            int c = blk % IN_DIM;
            for (int row = 0; row < ROWS; row++) {
                packed_x[(size_t)blk * ROWS + row] = X[(size_t)row * IN_DIM + c];
            }
        }
        Plaintext pt_x = cc->MakeCKKSPackedPlaintext(packed_x);
        auto ct_x = cc->Encrypt(keys.publicKey, pt_x);

        // Pre-encode all 128 diagonal plaintexts (already giant-step rotated).
        stage = "encode_plaintexts";
        auto encode_start = now();
        std::vector<Plaintext> diags(IN_DIM);
        std::vector<double> dbuf;
        for (int k = 0; k < IN_DIM; k++) {
            build_plaintext(W, k, k / B, dbuf);
            diags[k] = cc->MakeCKKSPackedPlaintext(dbuf);
        }

        // One plaintext-weight matmul following hoisted BSGS shifts.
        cudaDeviceSynchronize();
        encode_ms = ms_since(encode_start);
        auto run_matmul = [&]() {
            std::vector<Ciphertext<DCRTPoly>> baby(B);
            baby[0] = ct_x;
            for (int r = 1; r < B; r++) baby[r] = cc->EvalRotate(ct_x, 32 * r);
            Ciphertext<DCRTPoly> y = nullptr;
            for (int q = 0; q < Q; q++) {
                Ciphertext<DCRTPoly> inner = nullptr;
                for (int r = 0; r < B; r++) {
                    int k = q * B + r;
                    if (k >= IN_DIM) break;
                    auto prod = cc->EvalMult(baby[r], diags[k]);
                    if (!inner) inner = prod;
                    else inner = cc->EvalAdd(inner, prod);
                }
                if (q > 0) inner = cc->EvalRotate(inner, 32 * q * B);
                if (!y) y = inner;
                else y = cc->EvalAdd(y, inner);
            }
            return cc->Rescale(y);
        };

        // Rotation / operation counts per matmul (design counts, verified against loop).
        rot_count_per_matmul = (B - 1) + (Q - 1);
        plain_mult_count_per_matmul = IN_DIM;
        add_count_per_matmul = (IN_DIM - Q) + (Q - 1);  // inner sums + giant sums

        stage = "warmup";
        for (int w = 0; w < 3; w++) {
            auto ct_out = run_matmul();
            cudaDeviceSynchronize();
        }
        stage = "matmul";
        for (int r = 0; r < N_RUNS; r++) {
            auto tw = now();
            auto ct_out = run_matmul();
            cudaDeviceSynchronize();
            matmul_times.push_back(ms_since(tw));
        }
        matmul_med = median_vec(matmul_times);
        matmul_min = *std::min_element(matmul_times.begin(), matmul_times.end());
        matmul_max = *std::max_element(matmul_times.begin(), matmul_times.end());
        gpu_after_ops = gpu_used_mb();
        printf("T31_MATMUL median_ms=%.6f min_ms=%.6f max_ms=%.6f n=%d rot_count=%d shifts=%d pt_mults=%d adds=%d\n",
               matmul_med, matmul_min, matmul_max, N_RUNS, rot_count_per_matmul, shift_count,
               plain_mult_count_per_matmul, add_count_per_matmul);

        // One final evaluation to decrypt and compare with NumPy reference.
        stage = "decrypt";
        auto ct_final = run_matmul();
        cudaDeviceSynchronize();
        Plaintext pt_out;
        cc->Decrypt(keys.secretKey, ct_final, &pt_out);
        pt_out->SetLength(SLOTS);
        auto vals = pt_out->GetRealPackedValue();
        if ((int)vals.size() < SLOTS) throw std::runtime_error("decrypt returned too few slots");
        std::vector<double> Ygot((size_t)ROWS * OUT_DIM, 0.0);
        for (int c = 0; c < OUT_DIM; c++) {
            for (int r = 0; r < ROWS; r++) Ygot[(size_t)r * OUT_DIM + c] = vals[(size_t)c * ROWS + r];
        }
        max_abs_err = 0.0;
        max_ref_abs = 0.0;
        for (size_t i = 0; i < Ygot.size(); i++) {
            max_abs_err = std::max(max_abs_err, std::fabs(Ygot[i] - Yref[i]));
            max_ref_abs = std::max(max_ref_abs, std::fabs(Yref[i]));
        }
        {
            std::ofstream out(dir + "/y_got.bin", std::ios::binary);
            out.write(reinterpret_cast<const char*>(Ygot.data()),
                      (std::streamsize)(Ygot.size() * sizeof(double)));
        }
        printf("T31_ERR max_abs_err=%.9e max_ref_abs=%.6f\n", max_abs_err, max_ref_abs);
        ok = (max_abs_err < 1e-3);
    } catch (const std::exception& e) {
        error = e.what();
        fprintf(stderr, "T31_FAIL stage=%s error=%s\n", stage.c_str(), error.c_str());
    } catch (...) {
        error = "unknown exception";
        fprintf(stderr, "T31_FAIL stage=%s error=unknown\n", stage.c_str());
    }
    if (sampler_started) {
        stop.store(true);
        sampler.join();
    }
    double gpu_peak = std::max(peak_mb.load(), gpu_before_ctx);
    printf("T31_RESULT ok=%d max_abs_err=%.9e matmul_median_ms=%.6f gpu_peak_mb=%.3f gpu_peak_delta_mb=%.3f error=%s\n",
           ok ? 1 : 0, max_abs_err, matmul_med, gpu_peak, gpu_peak - gpu_before_ctx, error.c_str());

    std::ostringstream rec;
    rec << "{\"git_commit\":\"" << git_commit() << "\",\"milestone\":\"M3\",\"task\":\"T3.1\","
        << "\"gpu\":\"RTX 4060 Laptop\","
        << "\"library\":\"FIDESlib\",\"library_commit\":\"" << LIB_COMMIT << "\","
        << "\"security\":\"HEStd_128_classic\","
        << "\"params\":{\"ring_dim\":" << ring_dim
        << ",\"depth\":1,\"scale_bits\":59,\"first_bits\":60,\"dnum\":1"
        << ",\"batch_size\":" << SLOTS
        << ",\"q_limbs\":" << q_limbs << ",\"p_limbs\":" << p_limbs << "},"
        << "\"context_source\":\"T1.10 smallest valid context (depth 1, dnum 1, ringDim 16384)\","
        << "\"op\":\"Q_proj_plaintext_weight_matmul\","
        << "\"input_shape\":[" << ROWS << "," << IN_DIM << "],"
        << "\"weight_shape\":[" << IN_DIM << "," << OUT_DIM << "],"
        << "\"weight_source\":\"prajjwal1/bert-tiny encoder.layer.0.attention.self.query.weight transposed to [in,out]; bias excluded\","
        << "\"activation_source\":\"" << (real ? "SST-2 validation index 0 pretrained embeddings" : "numpy default_rng(42).standard_normal(32x128)") << "\","
        << "\"packing\":\"BSGS diagonal packing per T3.0 simulator: slot block=slot/32, row=slot%32, period-128-block replicated X over 8192 slots, k=0..127 diagonals, B=10, Q=13, giant step absorbed into plaintext\","
        << "\"bsgs_baby_step\":" << B << ",\"bsgs_giant_step\":" << B << ",\"bsgs_q\":" << Q << ","
        << "\"metric\":\"encrypted_matmul_error_latency\","
        << "\"ok\":" << (ok ? "true" : "false")
        << ",\"failed_stage\":\"" << json_escape(ok ? "" : stage) << "\""
        << ",\"error\":\"" << json_escape(error) << "\","
        << "\"max_abs_err\":" << max_abs_err
        << ",\"max_ref_abs\":" << max_ref_abs
        << ",\"acceptance_max_abs_err\":1e-3"
        << ",\"encode_ms\":" << encode_ms
        << ",\"matmul_median_ms\":" << matmul_med
        << ",\"matmul_min_ms\":" << matmul_min << ",\"matmul_max_ms\":" << matmul_max
        << ",\"n_runs\":" << N_RUNS
        << ",\"rotation_count\":" << rot_count_per_matmul
        << ",\"distinct_rotation_shifts\":" << shift_count
        << ",\"rotation_shifts_slots\":[";
        {
            bool first = true;
            for (int s : shifts) {
                if (!first) rec << ",";
                rec << s;
                first = false;
            }
        }
        rec << "],\"plaintext_mults_per_matmul\":" << plain_mult_count_per_matmul
        << ",\"adds_per_matmul\":" << add_count_per_matmul
        << ",\"rotation_keys_generated\":" << rot_keys_added
        << ",\"context_init_ms\":" << context_init_ms
        << ",\"context_init_gpu_used_before_mb\":" << gpu_before_ctx
        << ",\"context_init_gpu_used_after_mb\":" << context_init_gpu
        << ",\"context_init_gpu_delta_mb\":" << context_init_delta
        << ",\"keygen_ms\":" << keygen_ms
        << ",\"relin_keygen_ms\":" << relin_ms
        << ",\"rotation_keygen_ms\":" << rot_keygen_ms
        << ",\"load_context_ms\":" << load_ms
        << ",\"load_context_fits\":" << (load_fits ? "true" : "false")
        << ",\"key_memory_getMemoryUsage\":{\"ok\":" << (gkm.ok ? "true" : "false")
        << ",\"n_rot_keys_in_gpu_context\":" << gkm.n_rot_keys
        << ",\"rot_key_bytes_total\":" << gkm.rot_key_bytes
        << ",\"rot_key_mb_per_key\":" << (gkm.n_rot_keys > 0 ? gkm.rot_key_bytes / gkm.n_rot_keys / (1024.0 * 1024.0) : -1.0)
        << ",\"eval_key_mb\":" << (gkm.ok ? gkm.eval_key_bytes / (1024.0 * 1024.0) : -1.0)
        << ",\"precomp_mb\":" << (gkm.ok ? gkm.precomp_bytes / (1024.0 * 1024.0) : -1.0)
        << ",\"aux_mb\":" << (gkm.ok ? gkm.aux_bytes / (1024.0 * 1024.0) : -1.0)
        << "},"
        << "\"gpu_used_after_load_mb\":" << gpu_after_load
        << ",\"gpu_used_after_ops_mb\":" << gpu_after_ops
        << ",\"gpu_vram_peak_mb\":" << gpu_peak
        << ",\"gpu_vram_peak_delta_mb\":" << (gpu_peak - gpu_before_ctx)
        << ",\"host_rss_mb\":" << host_rss_mb()
        << ",\"notes\":\"matmul latency includes 21 HRotates, 128 ciphertext-plaintext EvalMult, adds, and 1 Rescale per run; 3 warmup + 20 timed with cudaDeviceSynchronize; peak VRAM sampled every 2 ms; decrypted result compared with NumPy reference y_ref.bin\"}\n";

    FILE* f = fopen(real ? "results/raw/p04.jsonl" : OUT_PATH, "a");
    if (f) {
        fprintf(f, "%s", rec.str().c_str());
        fclose(f);
    } else {
        fprintf(stderr, "cannot open %s\n", OUT_PATH);
        return 5;
    }
    return ok ? 0 : 3;
}
