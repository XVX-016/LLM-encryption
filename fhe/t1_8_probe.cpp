// T1.8: 128-bit depth-22 ring-2^16 bootstrap sweep over levelBudget and numSlots.
// One process per setting. Reports GetBootstrapDepth, measured usable levels,
// median bootstrap latency over 5 runs, max abs error vs plaintext, peak VRAM,
// and whether LoadContext fits.
#include <fideslib.hpp>
#include <openfhe.h>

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
static const char* OUT_PATH = "results/raw/t1_8.jsonl";
static const int DEPTH = 22;
static const uint32_t RING_DIM = 1u << 16;
static const int N_RUNS = 5;
static const char* BOOT_DEPTH_SRC =
    "third_party/FIDESlib/deps/openfhe-src/src/pke/include/scheme/ckksrns/ckksrns-fhe.h: "
    "FHECKKSRNS::GetBootstrapDepth(const std::vector<uint32_t>& levelBudget, SecretKeyDist secretKeyDist)";

static double host_rss_mb() {
    std::ifstream in("/proc/self/statm");
    long size = 0, resident = 0;
    if (!(in >> size >> resident)) return -1.0;
    return (double)resident * (double)sysconf(_SC_PAGESIZE) / (1024.0 * 1024.0);
}

static double smi_used_mb() {
    FILE* f = popen("nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits", "r");
    if (!f) return -1.0;
    int mb = -1;
    char buf[128];
    if (fgets(buf, sizeof(buf), f)) sscanf(buf, "%d", &mb);
    pclose(f);
    return (double)mb;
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

static void write_line(const std::string& line) {
    FILE* f = fopen(OUT_PATH, "a");
    if (!f) { fprintf(stderr, "cannot open %s\n", OUT_PATH); return; }
    fprintf(f, "%s\n", line.c_str());
    fclose(f);
}

int main(int argc, char** argv) {
    setbuf(stdout, nullptr);
    setbuf(stderr, nullptr);
    if (argc != 4) {
        fprintf(stderr, "usage: %s <lb_enc> <lb_dec> <num_slots>\n", argv[0]);
        return 2;
    }
    const int lb0 = atoi(argv[1]);
    const int lb1 = atoi(argv[2]);
    const int num_slots = atoi(argv[3]);
    const std::vector<uint32_t> levelBudget = {(uint32_t)lb0, (uint32_t)lb1};

    auto now = []() { return std::chrono::high_resolution_clock::now(); };
    auto ms_since = [](std::chrono::high_resolution_clock::time_point t0) {
        return std::chrono::duration<double, std::milli>(
                   std::chrono::high_resolution_clock::now() - t0)
            .count();
    };

    const uint32_t boot_depth = lbcrypto::FHECKKSRNS::GetBootstrapDepth(
        levelBudget, lbcrypto::UNIFORM_TERNARY);
    const int usable_expected = DEPTH - (int)boot_depth;

    CryptoContext<DCRTPoly> cc = nullptr;
    KeyPair<DCRTPoly> keys;
    uint32_t ring_dim = 0;
    bool ok = false;
    bool load_attempted = false;
    bool load_fits = false;
    bool setup_done = false;
    std::string stage = "init";
    std::string error;
    std::string load_error;
    double load_ms = -1.0;
    double gpu_before_load = -1.0;
    double gpu_baseline = -1.0;
    double gpu_peak = -1.0;
    double smi_before = -1.0;
    double smi_after = -1.0;
    int out_level = -1;
    int out_noise_scale_deg = -1;
    double out_log_prec = -1.0;
    double overall_max_abs = 0.0;
    std::vector<double> times;
    std::vector<double> max_abs_errs;

    std::atomic<bool> stop{false};
    std::atomic<double> peak_mb{-1.0};
    std::thread sampler;
    bool sampler_started = false;

    std::vector<double> x((size_t)num_slots > 0 ? (size_t)num_slots : 0);
    static const double base_vals[8] = {0.25, 0.5, 0.75, 1.0, 2.0, 3.0, 4.0, 5.0};
    for (size_t i = 0; i < x.size(); i++) x[i] = base_vals[i % 8];

    try {
        stage = "context";
        CCParams<CryptoContextCKKSRNS> p;
        p.SetMultiplicativeDepth(DEPTH);
        p.SetScalingModSize(59);
        p.SetFirstModSize(60);
        p.SetBatchSize((uint32_t)num_slots);
        p.SetRingDim(RING_DIM);
        p.SetSecurityLevel(HEStd_128_classic);
        p.SetScalingTechnique(FLEXIBLEAUTO);
        p.SetKeySwitchTechnique(HYBRID);
        p.SetSecretKeyDist(UNIFORM_TERNARY);
        p.SetNumLargeDigits(4);
        p.SetDevices({0});
        cc = GenCryptoContext(p);
        ring_dim = cc->GetRingDimension();
        cc->Enable(PKE);
        cc->Enable(KEYSWITCH);
        cc->Enable(LEVELEDSHE);
        cc->Enable(ADVANCEDSHE);
        cc->Enable(FHE);
        printf("T18_CONTEXT lb=[%d,%d] slots=%d ring_dim=%u depth=%d bootstrap_depth=%u usable_expected=%d\n",
               lb0, lb1, num_slots, ring_dim, DEPTH, boot_depth, usable_expected);

        stage = "keygen";
        keys = cc->KeyGen();
        stage = "relin_keygen";
        cc->EvalMultKeyGen(keys.secretKey);
        stage = "bootstrap_setup";
        cc->EvalBootstrapSetup(levelBudget, {0, 0}, (uint32_t)num_slots, 0);
        stage = "bootstrap_keygen";
        cc->EvalBootstrapKeyGen(keys.secretKey, (uint32_t)num_slots);
        setup_done = true;
        printf("T18_SETUP lb=[%d,%d] slots=%d host_rss_mb=%.3f\n",
               lb0, lb1, num_slots, host_rss_mb());

        gpu_before_load = gpu_used_mb();
        smi_before = smi_used_mb();
        peak_mb.store(gpu_before_load);
        sampler = std::thread([&]() {
            while (!stop.load()) {
                double u = gpu_used_mb();
                double prev = peak_mb.load();
                while (u > prev && !peak_mb.compare_exchange_weak(prev, u)) {}
                std::this_thread::sleep_for(std::chrono::milliseconds(2));
            }
        });
        sampler_started = true;

        stage = "load_context";
        load_attempted = true;
        auto tload = now();
        try {
            cc->LoadContext(keys.publicKey);
            cudaError_t ce = cudaDeviceSynchronize();
            load_ms = ms_since(tload);
            if (ce != cudaSuccess) {
                load_error = std::string("CUDA error after LoadContext: ") + cudaGetErrorString(ce);
                load_fits = false;
            } else {
                load_fits = true;
            }
        } catch (const std::exception& e) {
            load_ms = ms_since(tload);
            load_error = e.what();
            load_fits = false;
        } catch (...) {
            load_ms = ms_since(tload);
            load_error = "unknown exception in LoadContext";
            load_fits = false;
        }
        printf("T18_LOAD lb=[%d,%d] slots=%d fits=%d ms=%.3f gpu_used_mb=%.3f error=%s\n",
               lb0, lb1, num_slots, load_fits ? 1 : 0, load_ms, gpu_used_mb(),
               load_error.c_str());

        if (load_fits) {
            stage = "input_encode";
            Plaintext pt = cc->MakeCKKSPackedPlaintext(x, 1, DEPTH - 1, nullptr, (uint32_t)num_slots);
            pt->SetLength((uint32_t)num_slots);
            auto ct = cc->Encrypt(keys.publicKey, pt);
            gpu_baseline = gpu_used_mb();
            printf("T18_INPUT lb=[%d,%d] slots=%d level=%zu nsd=%zu gpu_used_mb=%.3f\n",
                   lb0, lb1, num_slots, ct->GetLevel(), ct->GetNoiseScaleDeg(), gpu_baseline);

            stage = "bootstrap";
            for (int r = 0; r < N_RUNS; r++) {
                auto t1 = now();
                auto res = cc->EvalBootstrap(ct);
                cudaDeviceSynchronize();
                double ms = ms_since(t1);
                times.push_back(ms);

                Plaintext dec;
                cc->Decrypt(keys.secretKey, res, &dec);
                dec->SetLength((uint32_t)num_slots);
                std::vector<double> y = dec->GetRealPackedValue();
                double maxe = 0.0;
                for (int i = 0; i < num_slots && i < (int)y.size(); i++)
                    maxe = std::max(maxe, std::fabs(y[i] - x[i]));
                max_abs_errs.push_back(maxe);
                overall_max_abs = std::max(overall_max_abs, maxe);
                if (r == 0) {
                    out_level = (int)res->GetLevel();
                    out_noise_scale_deg = (int)res->GetNoiseScaleDeg();
                    out_log_prec = dec->GetLogPrecision();
                }
                printf("T18_RUN lb=[%d,%d] slots=%d r=%d ms=%.3f max_abs_err=%.6e level=%zu nsd=%zu gpu_used_mb=%.3f\n",
                       lb0, lb1, num_slots, r + 1, ms, maxe, res->GetLevel(),
                       res->GetNoiseScaleDeg(), gpu_used_mb());
            }
            ok = ((int)times.size() == N_RUNS);
        } else {
            stage = "load_context";
            error = load_error;
        }
    } catch (const std::exception& e) {
        error = e.what();
        fprintf(stderr, "T18_FAIL stage=%s error=%s\n", stage.c_str(), error.c_str());
    } catch (...) {
        error = "unknown exception";
        fprintf(stderr, "T18_FAIL stage=%s error=unknown\n", stage.c_str());
    }

    if (sampler_started) {
        stop.store(true);
        sampler.join();
    }
    gpu_peak = peak_mb.load();
    if (gpu_peak < gpu_before_load) gpu_peak = gpu_before_load;
    smi_after = smi_used_mb();

    const int measured_usable =
        (out_level >= 0 && out_noise_scale_deg > 0)
            ? (DEPTH - out_level - (out_noise_scale_deg - 1))
            : (out_level >= 0 ? (DEPTH - out_level) : -1);
    const double med = median_vec(times);
    const double mn = times.empty() ? -1.0 : *std::min_element(times.begin(), times.end());
    const double mx = times.empty() ? -1.0 : *std::max_element(times.begin(), times.end());

    int log_slots = 0;
    for (int s = num_slots; s > 1; s >>= 1) log_slots++;
    if (num_slots < 3) log_slots = 1;
    std::string budget_note;
    if (lb0 > log_slots || lb1 > log_slots) {
        std::ostringstream n;
        n << "levelBudget entries above log2(numSlots)=" << log_slots
          << " are clamped internally by EvalBootstrapSetup; GetBootstrapDepth uses the passed values";
        budget_note = n.str();
    }

    if (!ok && error.empty()) error = stage + " failed";
    std::string failed_stage = ok ? "" : (stage == "bootstrap" && times.size() < N_RUNS && !times.empty()
                                              ? "bootstrap"
                                              : (load_attempted && !load_fits ? "load_context" : stage));

    std::ostringstream rec;
    rec << "{\"git_commit\":\"" << git_commit() << "\",\"milestone\":\"M1\",\"task\":\"T1.8\","
        << "\"gpu\":\"RTX 4060 Laptop\"," << gpu_clock_temp() << ","
        << "\"library\":\"FIDESlib\",\"library_commit\":\"" << LIB_COMMIT << "\","
        << "\"security\":\"HEStd_128_classic\","
        << "\"params\":{\"ring_dim_requested\":" << RING_DIM << ",\"ring_dim\":" << ring_dim
        << ",\"depth\":" << DEPTH << ",\"scale_bits\":59,\"first_bits\":60,\"dnum\":4,"
        << "\"batch_size\":" << num_slots << ",\"slots\":" << num_slots
        << ",\"level_budget\":[" << lb0 << "," << lb1 << "],"
        << "\"secret_key_dist\":\"UNIFORM_TERNARY\"},"
        << "\"metric\":\"bootstrap_sweep\",\"ok\":" << (ok ? "true" : "false")
        << ",\"bootstrap_depth\":" << boot_depth
        << ",\"usable_levels_expected\":" << usable_expected
        << ",\"usable_levels_measured\":" << measured_usable
        << ",\"usable_levels_after_bootstrap\":" << usable_expected
        << ",\"bootstrap_depth_source\":\"" << json_escape(BOOT_DEPTH_SRC) << "\","
        << "\"out_level\":" << out_level
        << ",\"out_noise_scale_deg\":" << out_noise_scale_deg
        << ",\"setup_done\":" << (setup_done ? "true" : "false")
        << ",\"load_context_attempted\":" << (load_attempted ? "true" : "false")
        << ",\"load_context_fits\":" << (load_fits ? "true" : "false")
        << ",\"load_context_ms\":" << load_ms
        << ",\"load_context_error\":\"" << json_escape(load_error) << "\","
        << "\"median_ms\":" << med << ",\"min_ms\":" << mn << ",\"max_ms\":" << mx
        << ",\"times_ms\":[";
    for (size_t i = 0; i < times.size(); i++) { if (i) rec << ","; rec << times[i]; }
    rec << "],\"precision_max_abs_err\":" << (max_abs_errs.empty() ? -1.0 : overall_max_abs)
        << ",\"precision_max_abs_err_per_run\":[";
    for (size_t i = 0; i < max_abs_errs.size(); i++) { if (i) rec << ","; rec << max_abs_errs[i]; }
    rec << "],\"dec_log_precision\":" << out_log_prec
        << ",\"input_level\":" << (DEPTH - 1)
        << ",\"gpu_vram_before_load_mb\":" << gpu_before_load
        << ",\"gpu_vram_baseline_mb\":" << gpu_baseline
        << ",\"gpu_vram_peak_mb\":" << gpu_peak
        << ",\"gpu_vram_peak_delta_mb\":" << (gpu_baseline >= 0 && gpu_peak >= 0 ? gpu_peak - gpu_baseline : -1.0)
        << ",\"smi_used_before_mb\":" << smi_before
        << ",\"smi_used_after_mb\":" << smi_after
        << ",\"host_rss_mb\":" << host_rss_mb()
        << ",\"n_runs\":" << times.size()
        << ",\"failed_stage\":\"" << json_escape(failed_stage) << "\","
        << "\"error\":\"" << json_escape(error) << "\","
        << "\"level_budget_note\":\"" << json_escape(budget_note) << "\","
        << "\"input\":\"x[i]=base_vals[i%8] over all slots\","
        << "\"notes\":\"EvalBootstrap(ct) on depleted ciphertext at level depth-1; 5 timed runs from same input ct; VRAM peak sampled every 2 ms from before LoadContext through bootstrap; max_abs_err = max over all slots vs plaintext; one process per setting\"}";
    write_line(rec.str());

    printf("T18_RESULT lb=[%d,%d] slots=%d ok=%d bootstrap_depth=%u usable_expected=%d measured_usable=%d "
           "load_fits=%d median_ms=%.3f max_abs_err=%.6e gpu_baseline_mb=%.3f gpu_peak_mb=%.3f error=%s\n",
           lb0, lb1, num_slots, ok ? 1 : 0, boot_depth, usable_expected, measured_usable,
           load_fits ? 1 : 0, med, overall_max_abs, gpu_baseline, gpu_peak, error.c_str());
    return ok ? 0 : (load_attempted && !load_fits ? 4 : 5);
}
