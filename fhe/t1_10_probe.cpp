// T1.10: HEStd_128_classic at multDepth 1..5 with dnum 1, 2, 3.
// Reports ringDim, Q/P limb counts, ciphertext size, key size (getMemoryUsage),
// context-init VRAM, and median HMult/HRotate (n=20). One process per (depth, dnum).
#include <fideslib.hpp>
#include <openfhe.h>
#include <CKKS/Context.cuh>
#include <CKKS/KeySwitchingKey.cuh>

#include <cuda_runtime.h>
#include <unistd.h>
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <map>
#include <sstream>
#include <string>
#include <vector>

using namespace fideslib;

static const char* LIB_COMMIT = "ba79c3c2f66b8c57ad615f3ea0fa6daacea223ad";
static const char* OUT_PATH = "results/raw/t1_10.jsonl";
static const char* SHIFT_SRC = "results/raw/t3_0b.jsonl";
static const uint32_t BATCH_SIZE = 8;
static const int N_RUNS = 20;

static double host_rss_mb() {
    std::ifstream in("/proc/self/statm");
    long size = 0, resident = 0;
    if (!(in >> size >> resident)) return -1.0;
    return (double)resident * (double)sysconf(_SC_PAGESIZE) / (1024.0 * 1024.0);
}

static double meminfo_mb(const char* key) {
    std::ifstream in("/proc/meminfo");
    std::string line;
    while (std::getline(in, line)) {
        if (line.rfind(key, 0) == 0) {
            double kb = 0.0;
            if (sscanf(line.c_str() + strlen(key), "%lf", &kb) == 1) return kb / 1024.0;
        }
    }
    return -1.0;
}

static double gpu_used_mb() {
    size_t fr = 0, tot = 0;
    if (cudaMemGetInfo(&fr, &tot) != cudaSuccess) return -1.0;
    return (double)(tot - fr) / (1024.0 * 1024.0);
}

static std::string gpu_clock_temp() {
    char buf[256];
    FILE* f = popen("nvidia-smi --query-gpu=clocks.gr,temperature.gpu --format=csv,noheader,nounits", "r");
    if (!f) return "\"gpu_clock_mhz\":null,\"gpu_temp_c\":null";
    if (fgets(buf, sizeof(buf), f)) {
        int clk = 0, temp = 0;
        if (sscanf(buf, "%d, %d", &clk, &temp) == 2) {
            pclose(f);
            char out[128];
            snprintf(out, sizeof(out), "\"gpu_clock_mhz\":%d,\"gpu_temp_c\":%d", clk, temp);
            return out;
        }
    }
    pclose(f);
    return "\"gpu_clock_mhz\":null,\"gpu_temp_c\":null";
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

static std::vector<int> load_shifts_from_schedule(const std::string& path) {
    std::vector<int> shifts;
    std::ifstream in(path);
    std::string line;
    while (std::getline(in, line)) {
        if (line.find("\"hoisted_bsgs_layer_schedule\"") == std::string::npos) continue;
        auto pos = line.find("\"hr_counts_by_shift\"");
        if (pos == std::string::npos) continue;
        auto lb = line.find('{', pos);
        auto rb = line.find('}', lb);
        if (lb == std::string::npos || rb == std::string::npos) continue;
        std::string sub = line.substr(lb + 1, rb - lb - 1);
        size_t i = 0;
        while ((i = sub.find('"', i)) != std::string::npos) {
            size_t j = sub.find('"', i + 1);
            if (j == std::string::npos) break;
            int s = atoi(sub.substr(i + 1, j - i - 1).c_str());
            if (s != 0) shifts.push_back(s);
            i = j + 1;
        }
        break;
    }
    std::sort(shifts.begin(), shifts.end());
    shifts.erase(std::unique(shifts.begin(), shifts.end()), shifts.end());
    return shifts;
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
    if (argc != 3) {
        fprintf(stderr, "usage: %s <mult_depth> <dnum>\n", argv[0]);
        return 2;
    }
    const int depth = atoi(argv[1]);
    const int dnum = atoi(argv[2]);
    auto now = []() { return std::chrono::high_resolution_clock::now(); };
    auto ms_since = [](std::chrono::high_resolution_clock::time_point t0) {
        return std::chrono::duration<double, std::milli>(
                   std::chrono::high_resolution_clock::now() - t0)
            .count();
    };

    auto shifts = load_shifts_from_schedule(SHIFT_SRC);
    if (shifts.empty()) {
        fprintf(stderr, "T110_FAIL could not parse shifts from %s\n", SHIFT_SRC);
        return 2;
    }

    const double gpu_before_ctx = gpu_used_mb();
    const double rss_before_ctx = host_rss_mb();

    uint32_t ring_dim = 0;
    size_t q_limbs = 0, p_limbs = 0;
    std::string q_bits, p_bits;
    double context_init_ms = -1.0;
    double context_init_vram_mb = -1.0;
    double context_init_rss_mb = -1.0;
    std::string stage = "context";
    std::string error;
    bool ok = false;
    bool load_attempted = false;
    bool load_fits = false;
    int rot_keys_added = 0;
    double keygen_ms = -1.0;
    double relin_ms = -1.0;
    double rot_keygen_ms = -1.0;
    double load_ms = -1.0;
    std::string load_error;
    GpuKeyMem gkm;
    double gpu_after_load = -1.0;
    double rss_after_load = -1.0;
    double hmult_med = -1.0, hmult_min = -1.0, hmult_max = -1.0;
    double hrot_med = -1.0, hrot_min = -1.0, hrot_max = -1.0;
    std::vector<double> hmult_times, hrot_times;
    double ciphertext_bytes = -1.0;

    CryptoContext<DCRTPoly> cc = nullptr;
    KeyPair<DCRTPoly> keys;

    try {
        stage = "context";
        auto t0 = now();
        CCParams<CryptoContextCKKSRNS> p;
        p.SetMultiplicativeDepth((uint32_t)depth);
        p.SetScalingModSize(59);
        p.SetFirstModSize(60);
        p.SetBatchSize(BATCH_SIZE);
        p.SetSecurityLevel(HEStd_128_classic);
        p.SetScalingTechnique(FLEXIBLEAUTO);
        p.SetKeySwitchTechnique(HYBRID);
        p.SetSecretKeyDist(UNIFORM_TERNARY);
        p.SetNumLargeDigits((uint32_t)dnum);
        p.SetDevices({0});
        cc = GenCryptoContext(p);
        context_init_ms = ms_since(t0);
        ring_dim = cc->GetRingDimension();
        {
            // Derive Q/P limb counts through OpenFHE with the same parameters.
            stage = "openfhe_params";
            lbcrypto::CCParams<lbcrypto::CryptoContextCKKSRNS> op;
            op.SetMultiplicativeDepth((uint32_t)depth);
            op.SetScalingModSize(59);
            op.SetFirstModSize(60);
            op.SetBatchSize(BATCH_SIZE);
            op.SetSecurityLevel(lbcrypto::HEStd_128_classic);
            op.SetScalingTechnique(lbcrypto::FLEXIBLEAUTO);
            op.SetKeySwitchTechnique(lbcrypto::HYBRID);
            op.SetSecretKeyDist(lbcrypto::UNIFORM_TERNARY);
            op.SetNumLargeDigits((uint32_t)dnum);
            auto occ = lbcrypto::GenCryptoContext(op);
            auto cryptoParams = std::dynamic_pointer_cast<lbcrypto::CryptoParametersCKKSRNS>(
                occ->GetCryptoParameters());
            if (cryptoParams) {
                auto elem = cryptoParams->GetElementParams();
                q_limbs = elem ? elem->GetParams().size() : 0;
                std::ostringstream qs;
                if (elem) {
                    for (const auto& t : elem->GetParams()) {
                        if (qs.tellp() > 0) qs << ",";
                        qs << (int)t->GetModulus().GetMSB();
                    }
                }
                q_bits = qs.str();
                auto paramsP = cryptoParams->GetParamsP();
                p_limbs = paramsP ? paramsP->GetParams().size() : 0;
                std::ostringstream ps;
                if (paramsP) {
                    for (const auto& t : paramsP->GetParams()) {
                        if (ps.tellp() > 0) ps << ",";
                        ps << (int)t->GetModulus().GetMSB();
                    }
                }
                p_bits = ps.str();
            }
        }
        // One fresh ciphertext: 2 polynomials x q_limbs limbs x ring_dim x 8 bytes.
        ciphertext_bytes = 2.0 * (double)q_limbs * (double)ring_dim * 8.0;
        context_init_vram_mb = gpu_used_mb();
        context_init_rss_mb = host_rss_mb();
        printf("T110_CONTEXT depth=%d dnum=%d ring_dim=%u q_limbs=%zu p_limbs=%zu ct_bytes=%.0f gpu_mb=%.3f delta_gpu_mb=%.3f rss_mb=%.3f ms=%.3f\n",
               depth, dnum, ring_dim, q_limbs, p_limbs, ciphertext_bytes, context_init_vram_mb,
               context_init_vram_mb - gpu_before_ctx, context_init_rss_mb, context_init_ms);
        cc->Enable(PKE);
        cc->Enable(KEYSWITCH);
        cc->Enable(LEVELEDSHE);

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
        cc->EvalRotateKeyGen(keys.secretKey, std::vector<int>{shifts[0]});
        rot_keys_added = 1;
        rot_keygen_ms = ms_since(t1);

        stage = "load_context";
        load_attempted = true;
        t1 = now();
        try {
            cc->LoadContext(keys.publicKey);
            cudaError_t ce = cudaDeviceSynchronize();
            load_ms = ms_since(t1);
            if (ce != cudaSuccess) {
                load_error = std::string("CUDA error after LoadContext: ") + cudaGetErrorString(ce);
                load_fits = false;
            } else {
                load_fits = true;
            }
        } catch (const std::exception& e) {
            load_ms = ms_since(t1);
            load_error = e.what();
            load_fits = false;
        } catch (...) {
            load_ms = ms_since(t1);
            load_error = "unknown exception in LoadContext";
            load_fits = false;
        }
        gpu_after_load = gpu_used_mb();
        rss_after_load = host_rss_mb();
        printf("T110_LOAD depth=%d dnum=%d fits=%d ms=%.3f gpu_mb=%.3f rss_mb=%.3f error=%s\n",
               depth, dnum, load_fits ? 1 : 0, load_ms, gpu_after_load, rss_after_load,
               load_error.c_str());

        if (load_fits) {
            gkm = gpu_key_mem(cc);
            if (gkm.ok) {
                printf("T110_KEYMEM depth=%d dnum=%d n_rot=%d rot_mb_per_key=%.6f eval_mb=%.3f precomp_mb=%.3f aux_mb=%.3f\n",
                       depth, dnum, gkm.n_rot_keys,
                       gkm.n_rot_keys ? gkm.rot_key_bytes / gkm.n_rot_keys / (1024.0 * 1024.0) : 0.0,
                       gkm.eval_key_bytes / (1024.0 * 1024.0),
                       gkm.precomp_bytes / (1024.0 * 1024.0),
                       gkm.aux_bytes / (1024.0 * 1024.0));
            }
            stage = "hmult";
            std::vector<double> a(BATCH_SIZE, 0.5), b(BATCH_SIZE, 0.25);
            Plaintext pa = cc->MakeCKKSPackedPlaintext(a);
            Plaintext pb = cc->MakeCKKSPackedPlaintext(b);
            auto ca = cc->Encrypt(keys.publicKey, pa);
            auto cb = cc->Encrypt(keys.publicKey, pb);
            for (int w = 0; w < 3; w++) { auto r = cc->EvalMult(ca, cb); (void)r; cudaDeviceSynchronize(); }
            for (int r = 0; r < N_RUNS; r++) {
                auto tw = now();
                auto rr = cc->EvalMult(ca, cb);
                (void)rr;
                cudaDeviceSynchronize();
                hmult_times.push_back(ms_since(tw));
            }
            hmult_med = median_vec(hmult_times);
            hmult_min = *std::min_element(hmult_times.begin(), hmult_times.end());
            hmult_max = *std::max_element(hmult_times.begin(), hmult_times.end());
            printf("T110_HMULT depth=%d dnum=%d median_ms=%.6f min_ms=%.6f max_ms=%.6f n=%d\n",
                   depth, dnum, hmult_med, hmult_min, hmult_max, N_RUNS);

            stage = "hrotate";
            const int rotShift = shifts[0];
            for (int w = 0; w < 3; w++) { auto r = cc->EvalRotate(ca, rotShift); (void)r; cudaDeviceSynchronize(); }
            for (int r = 0; r < N_RUNS; r++) {
                auto tw = now();
                auto rr = cc->EvalRotate(ca, rotShift);
                (void)rr;
                cudaDeviceSynchronize();
                hrot_times.push_back(ms_since(tw));
            }
            hrot_med = median_vec(hrot_times);
            hrot_min = *std::min_element(hrot_times.begin(), hrot_times.end());
            hrot_max = *std::max_element(hrot_times.begin(), hrot_times.end());
            printf("T110_HROTATE depth=%d dnum=%d shift=%d median_ms=%.6f min_ms=%.6f max_ms=%.6f n=%d\n",
                   depth, dnum, rotShift, hrot_med, hrot_min, hrot_max, N_RUNS);

            ok = ((int)hmult_times.size() == N_RUNS && (int)hrot_times.size() == N_RUNS);
        } else {
            error = load_error;
        }
    } catch (const std::exception& e) {
        error = e.what();
        int d_cur = depth, n_cur = dnum;
        fprintf(stderr, "T110_FAIL depth=%d dnum=%d stage=%s error=%s\n", d_cur, n_cur, stage.c_str(), error.c_str());
    } catch (...) {
        error = "unknown exception";
        fprintf(stderr, "T110_FAIL depth=%d dnum=%d stage=%s error=unknown\n", depth, dnum, stage.c_str());
    }
    if (!ok && error.empty()) error = stage + " failed";

    std::ostringstream rec;
    rec << "{\"git_commit\":\"" << git_commit() << "\",\"milestone\":\"M1\",\"task\":\"T1.10\","
        << "\"gpu\":\"RTX 4060 Laptop\"," << gpu_clock_temp() << ","
        << "\"library\":\"FIDESlib\",\"library_commit\":\"" << LIB_COMMIT << "\","
        << "\"security\":\"HEStd_128_classic\","
        << "\"params\":{\"ring_dim\":" << ring_dim
        << ",\"depth\":" << depth
        << ",\"scale_bits\":59,\"first_bits\":60,\"dnum\":" << dnum
        << ",\"batch_size\":" << BATCH_SIZE
        << ",\"q_limbs\":" << q_limbs << ",\"p_limbs\":" << p_limbs
        << ",\"q_prime_bits\":[" << q_bits << "],\"p_prime_bits\":[" << p_bits << "]},"
        << "\"metric\":\"depth_dnum_sweep\",\"ok\":" << (ok ? "true" : "false")
        << ",\"failed_stage\":\"" << json_escape(ok ? "" : stage) << "\""
        << ",\"error\":\"" << json_escape(error) << "\","
        << "\"ciphertext_bytes\":" << ciphertext_bytes
        << ",\"ciphertext_mib\":" << (ciphertext_bytes >= 0 ? ciphertext_bytes / (1024.0 * 1024.0) : -1.0)
        << ",\"context_init_ms\":" << context_init_ms
        << ",\"context_init_gpu_used_before_mb\":" << gpu_before_ctx
        << ",\"context_init_gpu_used_after_mb\":" << context_init_vram_mb
        << ",\"context_init_gpu_delta_mb\":" << (context_init_vram_mb >= 0 ? context_init_vram_mb - gpu_before_ctx : -1.0)
        << ",\"context_init_host_rss_mb\":" << context_init_rss_mb
        << ",\"keygen_ms\":" << keygen_ms << ",\"relin_keygen_ms\":" << relin_ms
        << ",\"rotation_keygen_ms\":" << rot_keygen_ms
        << ",\"rotation_keys_generated\":" << rot_keys_added
        << ",\"load_context_attempted\":" << (load_attempted ? "true" : "false")
        << ",\"load_context_fits\":" << (load_fits ? "true" : "false")
        << ",\"load_context_ms\":" << load_ms
        << ",\"load_context_error\":\"" << json_escape(load_error) << "\""
        << ",\"key_memory_getMemoryUsage\":{\"ok\":" << (gkm.ok ? "true" : "false")
        << ",\"n_rot_keys_in_gpu_context\":" << gkm.n_rot_keys
        << ",\"rot_key_bytes_total\":" << gkm.rot_key_bytes
        << ",\"rot_key_bytes_per_key\":" << (gkm.n_rot_keys > 0 ? gkm.rot_key_bytes / gkm.n_rot_keys : -1.0)
        << ",\"rot_key_mb_per_key\":" << (gkm.n_rot_keys > 0 ? gkm.rot_key_bytes / gkm.n_rot_keys / (1024.0 * 1024.0) : -1.0)
        << ",\"eval_key_mb\":" << (gkm.ok ? gkm.eval_key_bytes / (1024.0 * 1024.0) : -1.0)
        << ",\"precomp_mb\":" << (gkm.ok ? gkm.precomp_bytes / (1024.0 * 1024.0) : -1.0)
        << ",\"aux_mb\":" << (gkm.ok ? gkm.aux_bytes / (1024.0 * 1024.0) : -1.0)
        << "},"
        << "\"gpu_used_after_load_mb\":" << gpu_after_load
        << ",\"host_rss_after_load_mb\":" << rss_after_load
        << ",\"hmult_median_ms\":" << hmult_med
        << ",\"hmult_min_ms\":" << hmult_min << ",\"hmult_max_ms\":" << hmult_max
        << ",\"hmult_n_runs\":" << hmult_times.size()
        << ",\"hrotate_median_ms\":" << hrot_med
        << ",\"hrotate_min_ms\":" << hrot_min << ",\"hrotate_max_ms\":" << hrot_max
        << ",\"hrotate_n_runs\":" << hrot_times.size()
        << ",\"hrotate_shift\":" << shifts[0]
        << ",\"n_runs\":" << N_RUNS
        << ",\"notes\":\"one process per (depth,dnum); shifts parsed from T3.0b hr_counts_by_shift; 1 rotation key generated (first sorted shift) for key size and HRotate; key size from FIDESlib KeySwitchingKey::getMemoryUsage(); ciphertext_bytes = 2 * q_limbs * ring_dim * 8 (fresh ciphertext, 2 RNS polynomials); HMult/HRotate 3 warmup + 20 timed with cudaDeviceSynchronize\"}\n";
    FILE* f = fopen(OUT_PATH, "a");
    if (!f) { fprintf(stderr, "cannot open %s\n", OUT_PATH); return 5; }
    fprintf(f, "%s", rec.str().c_str());
    fclose(f);
    printf("T110_RESULT depth=%d dnum=%d ok=%d ring_dim=%u q_limbs=%zu p_limbs=%zu load_fits=%d hmult_ms=%.6f hrotate_ms=%.6f error=%s\n",
           depth, dnum, ok ? 1 : 0, ring_dim, q_limbs, p_limbs, load_fits ? 1 : 0,
           hmult_med, hrot_med, error.c_str());
    return ok ? 0 : (load_attempted && !load_fits ? 4 : 5);
}
