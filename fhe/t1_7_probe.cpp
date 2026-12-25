// T1.7: 128-bit depth-22 ring-2^16 bootstrap probe.
// Measures usable levels after one bootstrap, median bootstrap latency over
// 5 runs, precision error versus plaintext, and VRAM during the bootstrap.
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
static const char* OUT_PATH = "results/raw/t1_7.jsonl";
static const int DEPTH = 22;
static const int NUM_SLOTS = 8;
// OpenFHE CKKS bootstrap-depth function:
// third_party/FIDESlib/deps/openfhe-src/src/pke/include/scheme/ckksrns/ckksrns-fhe.h
// static uint32_t FHECKKSRNS::GetBootstrapDepth(const std::vector<uint32_t>& levelBudget,
//                                               SecretKeyDist secretKeyDist)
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

static void base_params(CCParams<CryptoContextCKKSRNS>& p, int depth, bool use_gpu) {
    p.SetMultiplicativeDepth(depth);
    p.SetScalingModSize(59);
    p.SetFirstModSize(60);
    p.SetBatchSize(NUM_SLOTS);
    p.SetSecurityLevel(HEStd_128_classic);
    p.SetScalingTechnique(FLEXIBLEAUTO);
    p.SetKeySwitchTechnique(HYBRID);
    p.SetSecretKeyDist(UNIFORM_TERNARY);
    p.SetNumLargeDigits(4);
    if (use_gpu) p.SetDevices({0});
}

int main() {
    setbuf(stdout, nullptr);
    setbuf(stderr, nullptr);

    auto now = []() { return std::chrono::high_resolution_clock::now(); };
    auto ms_since = [](std::chrono::high_resolution_clock::time_point t0) {
        return std::chrono::duration<double, std::milli>(
                   std::chrono::high_resolution_clock::now() - t0)
            .count();
    };

    const std::vector<uint32_t> levelBudget = {3, 3};
    // Library bootstrap-depth function (OpenFHE FHECKKSRNS::GetBootstrapDepth).
    const uint32_t boot_depth = lbcrypto::FHECKKSRNS::GetBootstrapDepth(
        levelBudget, lbcrypto::UNIFORM_TERNARY);
    const int usable_levels = DEPTH - (int)boot_depth;
    printf("T17_DEPTH depth=%d bootstrap_depth=%u usable_levels=%d source=%s\n",
           DEPTH, boot_depth, usable_levels, BOOT_DEPTH_SRC);

    CCParams<CryptoContextCKKSRNS> p;
    base_params(p, DEPTH, true);
    CryptoContext<DCRTPoly> cc = GenCryptoContext(p);
    uint32_t ring_dim = cc->GetRingDimension();
    cc->Enable(PKE);
    cc->Enable(KEYSWITCH);
    cc->Enable(LEVELEDSHE);
    cc->Enable(ADVANCEDSHE);
    cc->Enable(FHE);
    printf("T17_CONTEXT ring_dim=%u depth=%d slots=%d\n", ring_dim, DEPTH, NUM_SLOTS);

    auto keys = cc->KeyGen();
    cc->EvalMultKeyGen(keys.secretKey);
    cc->EvalBootstrapSetup(levelBudget, {0, 0}, NUM_SLOTS, 0);
    cc->EvalBootstrapKeyGen(keys.secretKey, NUM_SLOTS);
    printf("T17_SETUP done host_rss_mb=%.3f\n", host_rss_mb());

    auto t0 = now();
    cc->LoadContext(keys.publicKey);
    cudaDeviceSynchronize();
    printf("T17_LOADED ms=%.3f gpu_used_mb=%.3f host_rss_mb=%.3f\n",
           ms_since(t0), gpu_used_mb(), host_rss_mb());

    // Depleted ciphertext: encode at level DEPTH-1, as in the OpenFHE bootstrap example.
    std::vector<double> x = {0.25, 0.5, 0.75, 1.0, 2.0, 3.0, 4.0, 5.0};
    Plaintext pt = cc->MakeCKKSPackedPlaintext(x, 1, DEPTH - 1, nullptr, NUM_SLOTS);
    pt->SetLength(NUM_SLOTS);
    auto ct = cc->Encrypt(keys.publicKey, pt);
    printf("T17_INPUT level=%zu noiseScaleDeg=%zu gpu_used_mb=%.3f\n",
           ct->GetLevel(), ct->GetNoiseScaleDeg(), gpu_used_mb());

    const double gpu_baseline = gpu_used_mb();
    const double smi_baseline = smi_used_mb();

    std::atomic<bool> stop{false};
    std::atomic<double> peak_mb{gpu_baseline};
    std::thread sampler([&]() {
        while (!stop.load()) {
            double u = gpu_used_mb();
            double prev = peak_mb.load();
            while (u > prev && !peak_mb.compare_exchange_weak(prev, u)) {}
            std::this_thread::sleep_for(std::chrono::milliseconds(2));
        }
    });

    const int N = 5;
    std::vector<double> times;
    std::vector<double> post_gpu;
    std::vector<double> max_abs_errs;
    double overall_max_abs = 0.0;
    int out_level = -1;
    int out_noise_scale_deg = -1;
    double out_log_prec = -1.0;
    std::string error;
    bool ok = true;

    for (int r = 0; r < N; r++) {
        try {
            auto t1 = now();
            auto res = cc->EvalBootstrap(ct);
            cudaDeviceSynchronize();
            double ms = ms_since(t1);
            times.push_back(ms);
            post_gpu.push_back(gpu_used_mb());

            Plaintext dec;
            cc->Decrypt(keys.secretKey, res, &dec);
            dec->SetLength(NUM_SLOTS);
            std::vector<double> y = dec->GetRealPackedValue();
            double maxe = 0.0;
            for (int i = 0; i < NUM_SLOTS && i < (int)y.size(); i++)
                maxe = std::max(maxe, std::fabs(y[i] - x[i]));
            max_abs_errs.push_back(maxe);
            overall_max_abs = std::max(overall_max_abs, maxe);
            if (r == 0) {
                out_level = (int)res->GetLevel();
                out_noise_scale_deg = (int)res->GetNoiseScaleDeg();
                out_log_prec = dec->GetLogPrecision();
            }
            printf("T17_RUN r=%d ms=%.3f max_abs_err=%.6e gpu_used_mb=%.3f level=%zu nsd=%zu\n",
                   r + 1, ms, maxe, post_gpu.back(), res->GetLevel(), res->GetNoiseScaleDeg());
        } catch (const std::exception& e) {
            ok = false;
            error = e.what();
            fprintf(stderr, "T17_RUN r=%d failed: %s\n", r + 1, error.c_str());
            break;
        }
    }
    stop.store(true);
    sampler.join();

    const double gpu_peak = peak_mb.load();
    const double smi_end = smi_used_mb();
    double med = median_vec(times);
    double mn = times.empty() ? -1.0 : *std::min_element(times.begin(), times.end());
    double mx = times.empty() ? -1.0 : *std::max_element(times.begin(), times.end());

    std::ostringstream rec;
    rec << "{\"git_commit\":\"" << git_commit() << "\",\"milestone\":\"M1\",\"task\":\"T1.7\","
        << "\"gpu\":\"RTX 4060 Laptop\"," << gpu_clock_temp() << ","
        << "\"library\":\"FIDESlib\",\"library_commit\":\"" << LIB_COMMIT << "\","
        << "\"security\":\"HEStd_128_classic\","
        << "\"params\":{\"ring_dim\":" << ring_dim << ",\"depth\":" << DEPTH
        << ",\"scale_bits\":59,\"first_bits\":60,\"dnum\":4,\"batch_size\":" << NUM_SLOTS
        << ",\"slots\":" << NUM_SLOTS << ",\"level_budget\":[3,3],\"secret_key_dist\":\"UNIFORM_TERNARY\"},"
        << "\"metric\":\"bootstrap\",\"ok\":" << (ok ? "true" : "false")
        << ",\"bootstrap_depth\":" << boot_depth
        << ",\"usable_levels_after_bootstrap\":" << usable_levels
        << ",\"bootstrap_depth_source\":\"" << json_escape(BOOT_DEPTH_SRC) << "\","
        << "\"out_level\":" << out_level
        << ",\"out_noise_scale_deg\":" << out_noise_scale_deg
        << ",\"usable_levels_measured\":"
        << (out_level >= 0 ? (DEPTH - out_level - (out_noise_scale_deg > 0 ? out_noise_scale_deg - 1 : 0)) : -1)
        << ",\"median_ms\":" << med << ",\"min_ms\":" << mn << ",\"max_ms\":" << mx
        << ",\"times_ms\":[";
    for (size_t i = 0; i < times.size(); i++) { if (i) rec << ","; rec << times[i]; }
    rec << "],\"precision_max_abs_err\":" << overall_max_abs
        << ",\"precision_max_abs_err_per_run\":[";
    for (size_t i = 0; i < max_abs_errs.size(); i++) { if (i) rec << ","; rec << max_abs_errs[i]; }
    rec << "],\"dec_log_precision\":" << out_log_prec
        << ",\"input_level\":" << (DEPTH - 1)
        << ",\"gpu_vram_baseline_mb\":" << gpu_baseline
        << ",\"gpu_vram_peak_mb\":" << gpu_peak
        << ",\"gpu_vram_peak_delta_mb\":" << (gpu_peak - gpu_baseline)
        << ",\"gpu_vram_post_run_mb\":[";
    for (size_t i = 0; i < post_gpu.size(); i++) { if (i) rec << ","; rec << post_gpu[i]; }
    rec << "],\"smi_used_before_mb\":" << smi_baseline
        << ",\"smi_used_after_mb\":" << smi_end
        << ",\"host_rss_mb\":" << host_rss_mb()
        << ",\"n_runs\":" << times.size()
        << ",\"input\":[0.25,0.5,0.75,1.0,2.0,3.0,4.0,5.0]"
        << ",\"error\":\"" << json_escape(error) << "\","
        << "\"notes\":\"EvalBootstrap(ct) on depleted ciphertext at level depth-1; 5 timed runs from same input ct; VRAM peak sampled every 2 ms with cudaMemGetInfo; max_abs_err = max over 8 slots vs plaintext\"}";
    write_line(rec.str());

    printf("T17_RESULT ok=%d bootstrap_depth=%u usable_levels=%d measured_usable=%d median_ms=%.3f "
           "max_abs_err=%.6e gpu_baseline_mb=%.3f gpu_peak_mb=%.3f gpu_peak_delta_mb=%.3f\n",
           ok ? 1 : 0, boot_depth, usable_levels,
           out_level >= 0 ? (DEPTH - out_level - (out_noise_scale_deg > 0 ? out_noise_scale_deg - 1 : 0)) : -1,
           med, overall_max_abs, gpu_baseline, gpu_peak, gpu_peak - gpu_baseline);
    return ok ? 0 : 5;
}
