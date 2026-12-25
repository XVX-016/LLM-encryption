// T3.2: encrypted Q and K projections and encrypted QK^T for one head.
// Real BERT-Tiny layer-0 query/key weights (one 64-column slice) and a
// real SST-2 validation sentence passed through the BERT-Tiny embeddings.
// Context: T1.10 depth 2, dnum 1, ringDim 16384 (Q/P 3/4); batchSize 8192.
// Layout: 8192 slots = 128 blocks x 64 lanes (block=64 slots). Data rows in
// lanes 0..31, guard lanes 32..63 zero. Projection outputs head dims d=0..63
// in blocks 0..63; blocks 64..127 zero. BSGS diagonal matmul with B=10, Q=13,
// giant step in plaintext, shifts 64*k. QK^T pairs row r with row r+s by
// rotating K by s slots (s=-31..31; guard lanes make wrapped lanes zero), then
// sums d=0..63 into block 0 with 6 doubling rotations by 64*{1,2,4,8,16,32}.
// Args: <dir with x.bin wq.bin wk.bin q_ref.bin k_ref.bin s_ref.bin>.
// Writes <dir>/q_got.bin k_got.bin s_got.bin and appends JSONL.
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
#include <set>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

using namespace fideslib;

static const char* LIB_COMMIT = "ba79c3c2f66b8c57ad615f3ea0fa6daacea223ad";
// Scale public weights to limit the magnitude during encrypted reduction.
static const double divisor = std::getenv("T32_CONTROL") ? 1.0 : 8.0;
static const char* DEFAULT_PATH = "results/raw/qk4060.jsonl";
static const int ROWS = 32;
static const int IN_DIM = 128;
static const int HEAD_DIM = 64;
static const int RING_DIM_TARGET = 16384;
static const int SLOTS = RING_DIM_TARGET / 2;  // 8192
static const int BLK = 64;                     // slots per block
static const int NBLK = SLOTS / BLK;           // 128
static const int B = 10;
static const int Q = (IN_DIM + B - 1) / B;     // 13
static const int N_RUNS = 20;
static const int BLOCK_SUM_KS[6] = {1, 2, 4, 8, 16, 32};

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
// Unrotated P_k[b*64+l] = W[(b+k) mod 128, b] for b<64, lanes l<32; else 0.
// Giant step absorbed into the plaintext: D' = rot(P_k, -q*B blocks).
static void build_plaintext(const std::vector<double>& W, int k, std::vector<double>& buf) {
    buf.assign(SLOTS, 0.0);
    int q = k / B;
    for (int blk = 0; blk < NBLK; blk++) {
        int src = ((blk - q * B) % NBLK + NBLK) % NBLK;
        if (src >= HEAD_DIM) continue;
        int c = src;
        int i = (c + k) % IN_DIM;
        double val = W[(size_t)i * HEAD_DIM + c] / divisor;
        for (int r = 0; r < ROWS; r++) buf[(size_t)blk * BLK + r] = val;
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
    bool biased = argc == 3 && std::string(argv[2]) == "--heads";
    if (argc != 2 && !biased) {
        fprintf(stderr, "usage: %s <data_dir> [--heads]\n", argv[0]);
        return 2;
    }
    const std::string dir = argv[1];
    const char* OUT_PATH = biased ? "results/raw/qk_heads.jsonl" : DEFAULT_PATH;
    int example = 0, head = 0, tokens = 0;
    std::vector<double> bq, bk;
    if (biased && (!(std::ifstream(dir + "/case.txt") >> example >> head >> tokens)
        || head < 0 || head > 1 || example < 0 || tokens <= 0
        || !read_doubles(dir + "/bq.bin", HEAD_DIM, bq)
        || !read_doubles(dir + "/bk.bin", HEAD_DIM, bk))) {
        fprintf(stderr, "Invalid head case or bias files in %s\n", dir.c_str());
        return 2;
    }
    auto now = []() { return std::chrono::steady_clock::now(); };
    auto ms_since = [](std::chrono::steady_clock::time_point t0) {
        return std::chrono::duration<double, std::milli>(
                   std::chrono::steady_clock::now() - t0)
            .count();
    };

    std::vector<double> X, Wq, Wk, Qref, Kref, Sref;
    if (!read_doubles(dir + "/x.bin", (size_t)ROWS * IN_DIM, X) ||
        !read_doubles(dir + "/wq.bin", (size_t)IN_DIM * HEAD_DIM, Wq) ||
        !read_doubles(dir + "/wk.bin", (size_t)IN_DIM * HEAD_DIM, Wk) ||
        !read_doubles(dir + "/q_ref.bin", (size_t)ROWS * HEAD_DIM, Qref) ||
        !read_doubles(dir + "/k_ref.bin", (size_t)ROWS * HEAD_DIM, Kref) ||
        !read_doubles(dir + "/s_ref.bin", (size_t)ROWS * ROWS, Sref)) {
        fprintf(stderr, "T32_FAIL cannot read input binaries from %s\n", dir.c_str());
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
    bool load_fits = false;
    GpuKeyMem gkm;
    double gpu_after_load = -1.0;
    double full_med = -1.0, full_min = -1.0, full_max = -1.0;
    std::vector<double> full_times;
    double max_err_q = -1.0, max_err_k = -1.0, max_err_s = -1.0;
    double max_ref_q = -1.0, max_ref_k = -1.0, max_ref_s = -1.0;
    double gpu_after_ops = -1.0;
    std::atomic<double> peak_mb{gpu_before_ctx};
    std::atomic<bool> stop{false};
    std::thread sampler;
    bool sampler_started = false;

    std::vector<int32_t> shifts;
    int proj_rot_count = 0, row_rot_count = 0, blocksum_rot_count = 0;
    int relin_count = 0, rescale_count = 0, pt_mult_count = 0, add_count = 0;

    CryptoContext<DCRTPoly> cc = nullptr;
    KeyPair<DCRTPoly> keys;

    try {
        stage = "context";
        auto t0 = now();
        CCParams<CryptoContextCKKSRNS> p;
        p.SetMultiplicativeDepth(2);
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
                                     " != target 16384 (T1.10 depth 2 context)");
        }
        {
            lbcrypto::CCParams<lbcrypto::CryptoContextCKKSRNS> op;
            op.SetMultiplicativeDepth(2);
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
                if (std::getenv("T32_DEBUG") && elem) {
                    for (size_t i = 0; i < elem->GetParams().size(); i++) {
                        uint64_t m = elem->GetParams()[i]->GetModulus().ConvertToInt<uint64_t>();
                        double sf = -1, sfb = -1, mrf = -1;
                        try { sf = cryptoParams->GetScalingFactorReal(i); } catch (...) {}
                        try { sfb = cryptoParams->GetScalingFactorRealBig(i); } catch (...) {}
                        try { mrf = cryptoParams->GetModReduceFactor(i); } catch (...) {}
                        printf("T32_QMOD i=%zu mod=%llu log2=%.4f sf=%.6e sfb=%.6e mrf=%.6e\n",
                               i, (unsigned long long)m, std::log2((double)m), sf, sfb, mrf);
                    }
                }
            }
        }
        context_init_gpu = gpu_used_mb();
        context_init_delta = context_init_gpu - gpu_before_ctx;
        printf("T32_CONTEXT depth=2 dnum=1 ring_dim=%u q_limbs=%zu p_limbs=%zu slots=%d gpu_mb=%.3f delta_gpu_mb=%.3f ms=%.3f\n",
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

        // Rotation shifts: projection BSGS (64*k), K row shifts (+/-1..+/-31),
        // block-sum shifts 64*{1,2,4,8,16,32}.
        std::set<int32_t> shift_set;
        for (int r = 1; r < B; r++) shift_set.insert(BLK * r);
        for (int q = 1; q < Q; q++) {
            if (q * B < IN_DIM) shift_set.insert(BLK * q * B);
        }
        for (int s = -(ROWS - 1); s <= (ROWS - 1); s++) {
            if (s == 0) continue;
            shift_set.insert(s > 0 ? s : SLOTS + s);
        }
        for (int k : BLOCK_SUM_KS) shift_set.insert(BLK * k);
        shifts.assign(shift_set.begin(), shift_set.end());

        proj_rot_count = (B - 1) + 2 * (Q - 1);  // shared baby 9 + giant 12*2
        row_rot_count = 2 * (ROWS - 1);          // 62 K row-alignment rotations
        blocksum_rot_count = (2 * ROWS - 1) * 6; // 63 s values * 6
        relin_count = 2 * ROWS - 1;              // 63 ct x ct mults
        rescale_count = 2 + relin_count;         // 2 projections + 63 QK^T
        pt_mult_count = 2 * IN_DIM;              // 128 per projection
        add_count = 2 * ((IN_DIM - Q) + (Q - 1)) + relin_count * 6 + (biased ? 2 : 0);
        int total_rot_count = proj_rot_count + row_rot_count + blocksum_rot_count;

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
        printf("T32_LOAD fits=%d ms=%.3f gpu_mb=%.3f error=%s\n", load_fits ? 1 : 0, load_ms,
               gpu_after_load, error.c_str());
        if (!load_fits) throw std::runtime_error("LoadContext failed: " + error);

        gkm = gpu_key_mem(cc);
        if (gkm.ok) {
            printf("T32_KEYMEM n_rot=%d rot_mb_per_key=%.6f rot_total_mb=%.3f eval_mb=%.3f precomp_mb=%.3f aux_mb=%.3f\n",
                   gkm.n_rot_keys,
                   gkm.n_rot_keys ? gkm.rot_key_bytes / gkm.n_rot_keys / (1024.0 * 1024.0) : 0.0,
                   gkm.rot_key_bytes / (1024.0 * 1024.0),
                   gkm.eval_key_bytes / (1024.0 * 1024.0),
                   gkm.precomp_bytes / (1024.0 * 1024.0),
                   gkm.aux_bytes / (1024.0 * 1024.0));
        }

        // Pack X: V[b*64 + r] = X[r, b], lanes 32..63 zero.
        std::vector<double> packed_x(SLOTS, 0.0);
        for (int b = 0; b < NBLK; b++) {
            for (int r = 0; r < ROWS; r++) {
                packed_x[(size_t)b * BLK + r] = X[(size_t)r * IN_DIM + b];
            }
        }
        Plaintext pt_x = cc->MakeCKKSPackedPlaintext(packed_x);
        auto ct_x = cc->Encrypt(keys.publicKey, pt_x);

        // Pre-encode diagonals for Q and K (selected head).
        stage = "encode_plaintexts";
        std::vector<Plaintext> diags_q(IN_DIM), diags_k(IN_DIM);
        std::vector<double> dbuf;
        for (int k = 0; k < IN_DIM; k++) {
            build_plaintext(Wq, k, dbuf);
            diags_q[k] = cc->MakeCKKSPackedPlaintext(dbuf);
            build_plaintext(Wk, k, dbuf);
            diags_k[k] = cc->MakeCKKSPackedPlaintext(dbuf);
        }

        // Match the projection after its first rescale. Leave guard lanes zero.
        Plaintext bias_q, bias_k;
        if (biased) {
            auto encode_bias = [&](const std::vector<double>& b) {
                std::vector<double> lanes(SLOTS, 0.0);
                for (int d = 0; d < HEAD_DIM; ++d)
                    std::fill_n(lanes.begin() + d * BLK, ROWS, b[d] / divisor);
                return cc->MakeCKKSPackedPlaintext(lanes, 1, 1);
            };
            bias_q = encode_bias(bq);
            bias_k = encode_bias(bk);
        }
        auto make_baby = [&]() {
            std::vector<Ciphertext<DCRTPoly>> baby(B);
            baby[0] = ct_x;
            for (int r = 1; r < B; r++) baby[r] = cc->EvalRotate(ct_x, BLK * r);
            return baby;
        };
        auto run_proj = [&](const std::vector<Ciphertext<DCRTPoly>>& baby,
                            std::vector<Plaintext>& diags, Plaintext& bias) {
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
                if (q > 0) inner = cc->EvalRotate(inner, BLK * q * B);
                if (!y) y = inner;
                else y = cc->EvalAdd(y, inner);
            }
            auto proj = cc->Rescale(y);
            return biased ? cc->EvalAdd(proj, bias) : proj;
        };

        // QK^T: for each s=-31..31, product with row-shifted K, rescale,
        // sum d=0..63 into block 0 with 6 doubling rotations.
        auto run_qk = [&](const Ciphertext<DCRTPoly>& q_ct,
                          const Ciphertext<DCRTPoly>& k_ct,
                          bool collect, std::vector<double>& sgot) {
            if (collect) sgot.assign((size_t)ROWS * ROWS, 0.0);
            for (int s = -(ROWS - 1); s <= (ROWS - 1); s++) {
                Ciphertext<DCRTPoly> krot = k_ct;
                if (s != 0) {
                    int32_t idx = s > 0 ? s : SLOTS + s;
                    krot = cc->EvalRotate(k_ct, idx);
                }
                auto prod = cc->EvalMult(q_ct, krot);
                auto xsum = cc->Rescale(prod);
                // Check the running partial dot product in original units.
                auto check_partial = [&](int width) {
                    if (!collect || !std::getenv("T32_DEBUG")) return;
                    Plaintext pt;
                    cc->Decrypt(keys.secretKey, xsum, &pt);
                    pt->SetLength(SLOTS);
                    auto vals = pt->GetRealPackedValue();
                    double err = 0;
                    for (int r = 0; r < ROWS; ++r) {
                        int c = r + s;
                        if (c < 0 || c >= ROWS) continue;
                        double ref = 0;
                        for (int d = 0; d < width; ++d)
                            ref += Qref[r*HEAD_DIM+d] * Kref[c*HEAD_DIM+d];
                        err = std::max(err, std::abs(vals.at(r)*divisor*divisor - ref));
                    }
                    printf("PARTIAL shift=%d width=%d error=%.10g\n", s, width, err);
                };
                check_partial(1);
                for (int k : BLOCK_SUM_KS) {
                    auto rot = cc->EvalRotate(xsum, BLK * k);
                    xsum = cc->EvalAdd(xsum, rot);
                    check_partial(2*k);
                }
                if (collect) {
                    Plaintext pt;
                    cc->Decrypt(keys.secretKey, xsum, &pt);
                    pt->SetLength(SLOTS);
                    auto vals = pt->GetRealPackedValue();
                    if ((int)vals.size() < SLOTS) throw std::runtime_error("decrypt returned too few slots");
                    for (int r = 0; r < ROWS; r++) {
                        int c = r + s;
                        if (c >= 0 && c < ROWS) {
                            sgot[(size_t)r * ROWS + c] = divisor * divisor * vals[(size_t)r];  // block 0 lanes
                        }
                    }
                }
            }
        };

        auto run_full = [&](bool collect, std::vector<double>& sgot) {
            auto baby = make_baby();
            auto q_ct = run_proj(baby, diags_q, bias_q);
            auto k_ct = run_proj(baby, diags_k, bias_k);
            run_qk(q_ct, k_ct, collect, sgot);
        };

        std::vector<double> dummy;
        if (!std::getenv("T32_DEBUG")) {
            stage = "warmup";
            for (int w = 0; w < 3; w++) {
                run_full(false, dummy);
                cudaDeviceSynchronize();
            }
            stage = "timed";
            for (int r = 0; r < N_RUNS; r++) {
                auto tw = now();
                run_full(false, dummy);
                cudaDeviceSynchronize();
                full_times.push_back(ms_since(tw));
            }
            full_med = median_vec(full_times);
            full_min = *std::min_element(full_times.begin(), full_times.end());
            full_max = *std::max_element(full_times.begin(), full_times.end());
        }
        gpu_after_ops = gpu_used_mb();
        printf("T32_LATENCY median_ms=%.6f min_ms=%.6f max_ms=%.6f n=%d rotations=%d "
               "(proj=%d row=%d blocksum=%d) distinct_shifts=%d relin=%d rescales=%d pt_mults=%d adds=%d\n",
               full_med, full_min, full_max, int(full_times.size()), total_rot_count,
               proj_rot_count, row_rot_count, blocksum_rot_count,
               (int)shifts.size(), relin_count, rescale_count, pt_mult_count, add_count);
        printf("T32_ROT_BREAKDOWN total=%d projection=%d (shared_baby=%d q_giant=%d k_giant=%d) "
               "layout_conversion_row_alignment=%d blocksum=%d\n",
               total_rot_count, proj_rot_count, B - 1, Q - 1, Q - 1,
               row_rot_count, blocksum_rot_count);

        // Final correctness pass: decrypt Q, K and all 63 QK^T diagonals.
        stage = "correctness";
        auto baby = make_baby();
        auto q_ct = run_proj(baby, diags_q, bias_q);
        auto k_ct = run_proj(baby, diags_k, bias_k);
        std::vector<double> Qgot((size_t)ROWS * HEAD_DIM, 0.0);
        std::vector<double> Kgot((size_t)ROWS * HEAD_DIM, 0.0);
        {
            Plaintext pt;
            cc->Decrypt(keys.secretKey, q_ct, &pt);
            pt->SetLength(SLOTS);
            auto vals = pt->GetRealPackedValue();
            for (int b = 0; b < HEAD_DIM; b++) {
                for (int r = 0; r < ROWS; r++) {
                    Qgot[(size_t)r * HEAD_DIM + b] = divisor * vals[(size_t)b * BLK + r];
                }
            }
            cc->Decrypt(keys.secretKey, k_ct, &pt);
            pt->SetLength(SLOTS);
            vals = pt->GetRealPackedValue();
            for (int b = 0; b < HEAD_DIM; b++) {
                for (int r = 0; r < ROWS; r++) {
                    Kgot[(size_t)r * HEAD_DIM + b] = divisor * vals[(size_t)b * BLK + r];
                }
            }
            if (std::getenv("T32_DEBUG")) {
                double kguard = 0.0, kblkhi = 0.0, qguard = 0.0, qblkhi = 0.0;
                for (int b = 0; b < NBLK; b++) {
                    for (int l = 0; l < BLK; l++) {
                        double ak = std::fabs(vals[(size_t)b * BLK + l]);
                        if (l >= ROWS) kguard = std::max(kguard, ak);
                        if (b >= HEAD_DIM) kblkhi = std::max(kblkhi, ak);
                    }
                }
                Plaintext ptq;
                cc->Decrypt(keys.secretKey, q_ct, &ptq);
                ptq->SetLength(SLOTS);
                auto vq = ptq->GetRealPackedValue();
                for (int b = 0; b < NBLK; b++) {
                    for (int l = 0; l < BLK; l++) {
                        double aq = std::fabs(vq[(size_t)b * BLK + l]);
                        if (l >= ROWS) qguard = std::max(qguard, aq);
                        if (b >= HEAD_DIM) qblkhi = std::max(qblkhi, aq);
                    }
                }
                printf("T32_DBG Q guard=%.3e blkhi=%.3e ; K guard=%.3e blkhi=%.3e\n",
                       qguard, qblkhi, kguard, kblkhi);
            }
        }
        std::vector<double> Sgot;
        run_qk(q_ct, k_ct, true, Sgot);

        max_err_q = max_err_k = max_err_s = 0.0;
        max_ref_q = max_ref_k = max_ref_s = 0.0;
        for (size_t i = 0; i < Qgot.size(); i++) {
            max_err_q = std::max(max_err_q, std::fabs(Qgot[i] - Qref[i]));
            max_ref_q = std::max(max_ref_q, std::fabs(Qref[i]));
        }
        for (size_t i = 0; i < Kgot.size(); i++) {
            max_err_k = std::max(max_err_k, std::fabs(Kgot[i] - Kref[i]));
            max_ref_k = std::max(max_ref_k, std::fabs(Kref[i]));
        }
        for (size_t i = 0; i < Sgot.size(); i++) {
            max_err_s = std::max(max_err_s, std::fabs(Sgot[i] - Sref[i]));
            max_ref_s = std::max(max_ref_s, std::fabs(Sref[i]));
        }
        {
            std::ofstream o1(dir + "/q_got.bin", std::ios::binary);
            o1.write(reinterpret_cast<const char*>(Qgot.data()), (std::streamsize)(Qgot.size() * sizeof(double)));
            std::ofstream o2(dir + "/k_got.bin", std::ios::binary);
            o2.write(reinterpret_cast<const char*>(Kgot.data()), (std::streamsize)(Kgot.size() * sizeof(double)));
            std::ofstream o3(dir + "/s_got.bin", std::ios::binary);
            o3.write(reinterpret_cast<const char*>(Sgot.data()), (std::streamsize)(Sgot.size() * sizeof(double)));
        }
        printf("T32_ERR max_abs_err_q=%.9e max_abs_err_k=%.9e max_abs_err_s=%.9e "
               "max_ref_q=%.6f max_ref_k=%.6f max_ref_s=%.6f\n",
               max_err_q, max_err_k, max_err_s, max_ref_q, max_ref_k, max_ref_s);
        ok = (max_err_q < 1e-3 && max_err_k < 1e-3 && max_err_s < 1e-3);
    } catch (const std::exception& e) {
        error = e.what();
        fprintf(stderr, "T32_FAIL stage=%s error=%s\n", stage.c_str(), error.c_str());
    } catch (...) {
        error = "unknown exception";
        fprintf(stderr, "T32_FAIL stage=%s error=unknown\n", stage.c_str());
    }
    if (sampler_started) {
        stop.store(true);
        sampler.join();
    }
    double gpu_peak = std::max(peak_mb.load(), gpu_before_ctx);
    printf("T32_RESULT ok=%d max_abs_err_s=%.9e latency_median_ms=%.6f rotations=%d relin=%d "
           "gpu_peak_mb=%.3f gpu_peak_delta_mb=%.3f error=%s\n",
           ok ? 1 : 0, max_err_s, full_med,
           proj_rot_count + row_rot_count + blocksum_rot_count, relin_count,
           gpu_peak, gpu_peak - gpu_before_ctx, error.c_str());

    int total_rot_count = proj_rot_count + row_rot_count + blocksum_rot_count;
    std::ostringstream rec;
    rec.precision(17);
    rec << "{\"git_commit\":\"" << git_commit() << "\",\"milestone\":\"M3\",\"task\":\"T3.2\","
        << "\"gpu\":\"RTX 4060 Laptop\","
        << "\"library\":\"FIDESlib\",\"library_commit\":\"" << LIB_COMMIT << "\","
        << "\"security\":\"HEStd_128_classic\","
        << "\"params\":{\"ring_dim\":" << ring_dim
        << ",\"depth\":2,\"scale_bits\":59,\"first_bits\":60,\"dnum\":1"
        << ",\"batch_size\":" << SLOTS
        << ",\"q_limbs\":" << q_limbs << ",\"p_limbs\":" << p_limbs << "},"
        << "\"context_source\":\"T1.10 depth 2 dnum 1 row (ringDim 16384, Q/P 3/4); batchSize 8192 to use all slots\","
        << "\"weight_divisor\":" << divisor << ",\"depth_used\":2,"
        << "\"head\":" << head << ",\"validation_index\":" << example
        << ",\"bias\":" << (biased ? "true" : "false") << ",\"tokens_before_truncation\":" << tokens << ","
        << "\"op\":\"QK_proj_and_QKt_head" << head << "\","
        << "\"input_shape\":[" << ROWS << "," << IN_DIM << "],"
        << "\"weight_shape\":[" << IN_DIM << "," << HEAD_DIM << "],"
        << "\"weight_source\":\"prajjwal1/bert-tiny encoder.layer.0.attention.self.query.weight and key.weight transposed to [in,out], head " << head << "; bias " << (biased ? "included" : "excluded") << "; no 1/sqrt(head_dim) scaling\","
        << "\"activation_source\":\"SST-2 validation example index " << example << " passed through prajjwal1/bert-tiny embeddings, padded/truncated to 32 tokens, output X[32,128]\","
        << "\"packing\":\"8192 slots = 128 blocks x 64 lanes (block=64 slots); data rows in lanes 0..31, guard lanes 32..63 zero; projection BSGS diagonal matmul B=10 Q=13, giant step absorbed into plaintext, shifts 64*k for k in {1..9,10,20,...,120}; selected head dims in blocks 0..63, blocks 64..127 zero; QK^T pairs row r with row r+s by rotating K by s slots for s=-31..31, then sums d=0..63 into block 0 by 6 doubling rotations by 64*{1,2,4,8,16,32}\","
        << "\"bsgs_baby_step\":" << B << ",\"bsgs_giant_step\":" << B << ",\"bsgs_q\":" << Q << ","
        << "\"metric\":\"encrypted_qk_proj_and_qkt_error_latency\","
        << "\"ok\":" << (ok ? "true" : "false")
        << ",\"failed_stage\":\"" << json_escape(ok ? "" : stage) << "\""
        << ",\"error\":\"" << json_escape(error) << "\","
        << "\"max_abs_err\":" << max_err_s
        << ",\"max_abs_err_q\":" << max_err_q
        << ",\"max_abs_err_k\":" << max_err_k
        << ",\"max_abs_err_s\":" << max_err_s
        << ",\"max_ref_q\":" << max_ref_q << ",\"max_ref_k\":" << max_ref_k << ",\"max_ref_s\":" << max_ref_s
        << ",\"acceptance_max_abs_err\":1e-3"
        << ",\"latency_median_ms\":" << full_med
        << ",\"latency_min_ms\":" << full_min << ",\"latency_max_ms\":" << full_max
        << ",\"n_runs\":" << full_times.size()
        << ",\"rotation_count\":" << total_rot_count
        << ",\"projection_rotation_count\":" << proj_rot_count
        << ",\"projection_shared_baby_rotations\":" << (B - 1)
        << ",\"projection_giant_rotations_per_matmul\":" << (Q - 1)
        << ",\"layout_conversion_rotations\":" << row_rot_count
        << ",\"qk_blocksum_rotations\":" << blocksum_rot_count
        << ",\"relin_count\":" << relin_count
        << ",\"rescale_count\":" << rescale_count
        << ",\"plaintext_mults_per_run\":" << pt_mult_count
        << ",\"adds_per_run\":" << add_count
        << ",\"distinct_rotation_shifts\":" << shifts.size()
        << ",\"rotation_keys_generated\":" << rot_keys_added
        << ",\"rotation_shifts_slots\":[";
        {
            bool first = true;
            for (int s : shifts) {
                if (!first) rec << ",";
                rec << s;
                first = false;
            }
        }
        rec << "],\"context_init_ms\":" << context_init_ms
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
        << ",\"notes\":\"If n_runs is zero, timings are unavailable. Otherwise latency includes 2 BSGS projections (shared baby rotations), 63 ct-ct EvalMult+relin, 63 Rescales, K row-alignment rotations and 6-rotation block sums per diagonal; excludes input encryption, plaintext encoding and decryption; 3 warmup + 20 timed with cudaDeviceSynchronize; peak VRAM sampled every 2 ms; decrypted Q, K, S compared with NumPy reference; layout conversion between projection output and QK^T input costs 62 HRotates (K row shifts +/-1..+/-31 slots) and 0 plaintext masks\"}\n";

    FILE* f = fopen(OUT_PATH, "a");
    if (f) {
        fprintf(f, "%s", rec.str().c_str());
        fclose(f);
    } else {
        fprintf(stderr, "cannot open %s\n", OUT_PATH);
        return 5;
    }
    return ok ? 0 : 3;
}
