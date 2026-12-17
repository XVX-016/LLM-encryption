#include <fideslib.hpp>

#include <cuda_runtime.h>
#include <unistd.h>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

using namespace fideslib;

static double gpu_used_mb() {
    size_t freeb = 0, total = 0;
    cudaMemGetInfo(&freeb, &total);
    return (double)(total - freeb) / (1024.0 * 1024.0);
}

static double host_rss_mb() {
    std::ifstream in("/proc/self/statm");
    long size = 0, resident = 0;
    if (!(in >> size >> resident)) return -1.0;
    long page = sysconf(_SC_PAGESIZE);
    return (double)resident * (double)page / (1024.0 * 1024.0);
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

static double host_avail_mb() { return meminfo_mb("MemAvailable:"); }
static double host_total_mb() { return meminfo_mb("MemTotal:"); }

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

static std::vector<int> load_shifts(const std::string& path) {
    std::vector<int> v;
    std::ifstream in(path);
    int x;
    while (in >> x) v.push_back(x);
    return v;
}

static void step(const char* name, size_t keys = 0) {
    std::cerr << "STEP " << name;
    if (keys) std::cerr << " keys=" << keys;
    std::cerr << " gpu_mb=" << gpu_used_mb()
              << " host_rss_mb=" << host_rss_mb()
              << " host_avail_mb=" << host_avail_mb()
              << std::endl;
}

int main() {
    setbuf(stdout, nullptr);
    setbuf(stderr, nullptr);
    std::cerr << "HOST total_mb=" << host_total_mb() << std::endl;

    const uint32_t multDepth = 29;
    const uint32_t scaleModSize = 59;
    const uint32_t firstModSize = 60;
    const uint32_t batchSize = 8;
    const uint32_t ringDim = 1 << 16;
    const uint32_t numLargeDigits = 4;

    CCParams<CryptoContextCKKSRNS> parameters;
    parameters.SetMultiplicativeDepth(multDepth);
    parameters.SetScalingModSize(scaleModSize);
    parameters.SetFirstModSize(firstModSize);
    parameters.SetBatchSize(batchSize);
    parameters.SetRingDim(ringDim);
    parameters.SetSecurityLevel(HEStd_NotSet); // INSECURE_TOY: paper default [2^16,29,59,4], not a 128-bit preset
    parameters.SetScalingTechnique(FLEXIBLEAUTO);
    parameters.SetKeySwitchTechnique(HYBRID);
    parameters.SetSecretKeyDist(UNIFORM_TERNARY);
    parameters.SetNumLargeDigits(numLargeDigits);
    parameters.SetDevices({0});

    auto allShifts = load_shifts("results/raw/t1_4_shifts.txt");
    size_t totalShifts = allShifts.size();
    auto shifts = allShifts;
    if (const char* e = getenv("T14_MAX_KEYS")) {
        size_t k = (size_t)atoi(e);
        if (k > 0 && k < shifts.size()) shifts.resize(k);
    }
    size_t chunk = 16;
    if (const char* e = getenv("T14_CHUNK")) {
        size_t k = (size_t)atoi(e);
        if (k > 0) chunk = k;
    }

    double g_context = 0, r_context = 0;
    double g_keygen = 0, r_keygen = 0;
    double g_rot = 0, r_rot = 0;
    double g_load = 0, r_load = 0;
    double g_hmult = 0, r_hmult = 0;
    double g_hrot = 0, r_hrot = 0;
    double g_boot = 0, r_boot = 0;
    std::string bootStatus = "not_tried";

    CryptoContext<DCRTPoly> cc = GenCryptoContext(parameters);
    g_context = gpu_used_mb(); r_context = host_rss_mb();
    step("context_init");

    cc->Enable(PKE);
    cc->Enable(KEYSWITCH);
    cc->Enable(LEVELEDSHE);

    auto keys = cc->KeyGen();
    cc->EvalMultKeyGen(keys.secretKey);
    g_keygen = gpu_used_mb(); r_keygen = host_rss_mb();
    step("keygen");

    // Rotation keys, in chunks, so the last printed line shows memory before any kill.
    for (size_t i = 0; i < shifts.size(); i += chunk) {
        size_t end = std::min(i + chunk, shifts.size());
        std::vector<int> sub(shifts.begin() + i, shifts.begin() + end);
        cc->EvalRotateKeyGen(keys.secretKey, sub);
        step("rot", end);
    }
    g_rot = gpu_used_mb(); r_rot = host_rss_mb();
    step("rotation_done", shifts.size());

    // bootstrap keygen attempt (must run before LoadContext)
    try {
        cc->Enable(ADVANCEDSHE);
        cc->Enable(FHE);
        cc->EvalBootstrapSetup({3, 3}, {0, 0}, 8, 0);
        cc->EvalBootstrapKeyGen(keys.secretKey, 8);
        bootStatus = "fit";
    } catch (const std::exception& e) {
        bootStatus = std::string("failed: ") + e.what();
    } catch (...) {
        bootStatus = "failed: unknown";
    }
    g_boot = gpu_used_mb(); r_boot = host_rss_mb();
    std::cerr << "STEP bootstrap status=" << bootStatus << " gpu_mb=" << g_boot
              << " host_rss_mb=" << r_boot << " host_avail_mb=" << host_avail_mb() << std::endl;

    cc->LoadContext(keys.publicKey);
    g_load = gpu_used_mb(); r_load = host_rss_mb();
    step("context_loaded");

    std::vector<double> a(batchSize, 0.5), b(batchSize, 0.25);
    Plaintext pa = cc->MakeCKKSPackedPlaintext(a);
    Plaintext pb = cc->MakeCKKSPackedPlaintext(b);
    auto ca = cc->Encrypt(keys.publicKey, pa);
    auto cb = cc->Encrypt(keys.publicKey, pb);

    for (int w = 0; w < 3; w++) { auto r = cc->EvalMult(ca, cb); (void)r; cudaDeviceSynchronize(); }
    const int N = 20;
    std::vector<double> hmTimes, hrTimes;
    for (int r = 0; r < N; r++) {
        auto t0 = std::chrono::high_resolution_clock::now();
        auto r1 = cc->EvalMult(ca, cb);
        (void)r1;
        cudaDeviceSynchronize();
        auto t1 = std::chrono::high_resolution_clock::now();
        hmTimes.push_back(std::chrono::duration<double, std::milli>(t1 - t0).count());
    }
    g_hmult = gpu_used_mb(); r_hmult = host_rss_mb();
    step("hmult");

    for (int w = 0; w < 3; w++) { auto r = cc->EvalRotate(ca, 1); (void)r; cudaDeviceSynchronize(); }
    for (int r = 0; r < N; r++) {
        auto t0 = std::chrono::high_resolution_clock::now();
        auto r1 = cc->EvalRotate(ca, 1);
        (void)r1;
        cudaDeviceSynchronize();
        auto t1 = std::chrono::high_resolution_clock::now();
        hrTimes.push_back(std::chrono::duration<double, std::milli>(t1 - t0).count());
    }
    g_hrot = gpu_used_mb(); r_hrot = host_rss_mb();
    step("hrotate");

    auto median = [](std::vector<double> v) {
        std::sort(v.begin(), v.end());
        size_t n = v.size();
        if (n % 2 == 0) return (v[n/2 - 1] + v[n/2]) / 2.0;
        return v[n/2];
    };
    auto stddev = [](const std::vector<double>& v, double m) {
        double s = 0.0;
        for (double t : v) s += (t - m) * (t - m);
        return std::sqrt(s / v.size());
    };
    double medHm = median(hmTimes);
    double medHr = median(hrTimes);
    double stdHm = stddev(hmTimes, medHm);
    double stdHr = stddev(hrTimes, medHr);

    std::string gct = gpu_clock_temp();
    std::cout << "context_gpu_mb=" << g_context << " host_rss_mb=" << r_context << "\n";
    std::cout << "keygen_gpu_mb=" << g_keygen << " host_rss_mb=" << r_keygen << "\n";
    std::cout << "rotation_subset=" << shifts.size() << "/" << totalShifts
              << " gpu_mb=" << g_rot << " host_rss_mb=" << r_rot << " host_avail_mb=" << host_avail_mb() << "\n";
    std::cout << "loaded_gpu_mb=" << g_load << " host_rss_mb=" << r_load << "\n";
    std::cout << "hmult_median_ms=" << medHm << " std=" << stdHm << " gpu_mb=" << g_hmult << " host_rss_mb=" << r_hmult << "\n";
    std::cout << "hrotate_median_ms=" << medHr << " std=" << stdHr << " gpu_mb=" << g_hrot << " host_rss_mb=" << r_hrot << "\n";
    std::cout << "bootstrap=" << bootStatus << " gpu_mb=" << g_boot << " host_rss_mb=" << r_boot << "\n";
    std::cout << gct << "\n";

    FILE* out = fopen("results/raw/t1_4.jsonl", "w");
    if (out) {
        const char* gc = "bd2941e454fed0b83149358365a4ea47e56ab150";
        auto rec = [&](const char* metric, const char* value, const char* std, int n_runs, const char* maxerr, const char* notes) {
            fprintf(out, "{\"git_commit\":\"%s\",\"milestone\":\"M1\",\"task\":\"T1.4\",\"gpu\":\"RTX 4060 Laptop\",%s,\"library\":\"FIDESlib\",\"library_commit\":\"ba79c3c2f66b8c57ad615f3ea0fa6daacea223ad\",\"params\":{\"N\":%u,\"levels\":%u,\"scale_bits\":%u,\"dnum\":%u,\"security\":\"INSECURE_TOY (HEStd_NotSet)\"},\"input_shape\":[%u],\"metric\":\"%s\",\"value\":%s,\"std\":%s,\"n_runs\":%d,\"max_abs_err\":%s,\"notes\":\"%s\"}\n",
                gc, gct.c_str(), ringDim, multDepth, scaleModSize, numLargeDigits, batchSize, metric, value, std, n_runs, maxerr, notes);
        };
        char buf[256];
        snprintf(buf, sizeof(buf), "rot_keys=0/%zu; context only", totalShifts);
        rec("context_init_gpu_vram_mb", std::to_string(g_context).c_str(), "0.0", 1, "null", buf);
        rec("context_init_host_rss_mb", std::to_string(r_context).c_str(), "0.0", 1, "null", "pre-keygen process RSS");
        rec("keygen_gpu_vram_mb", std::to_string(g_keygen).c_str(), "0.0", 1, "null", "after KeyGen + EvalMultKeyGen");
        rec("keygen_host_rss_mb", std::to_string(r_keygen).c_str(), "0.0", 1, "null", "after KeyGen + EvalMultKeyGen");
        snprintf(buf, sizeof(buf), "subset=%zu/%zu of BERT-Tiny shifts (prefix of sorted list); host_avail_mb=%.1f", shifts.size(), totalShifts, host_avail_mb());
        rec("rotation_keys_subset_gpu_vram_mb", std::to_string(g_rot).c_str(), "0.0", 1, "null", buf);
        rec("rotation_keys_subset_host_rss_mb", std::to_string(r_rot).c_str(), "0.0", 1, "null", buf);
        rec("context_loaded_gpu_vram_mb", std::to_string(g_load).c_str(), "0.0", 1, "null", "after LoadContext(publicKey)");
        rec("context_loaded_host_rss_mb", std::to_string(r_load).c_str(), "0.0", 1, "null", "after LoadContext(publicKey)");
        rec("hmult_latency_ms", std::to_string(medHm).c_str(), std::to_string(stdHm).c_str(), N, "null", "one HMult with subset rotation keys loaded");
        rec("hmult_gpu_vram_mb", std::to_string(g_hmult).c_str(), "0.0", 1, "null", "after one HMult");
        rec("hmult_host_rss_mb", std::to_string(r_hmult).c_str(), "0.0", 1, "null", "after one HMult");
        rec("hrotate_latency_ms", std::to_string(medHr).c_str(), std::to_string(stdHr).c_str(), N, "null", "one HRotate by 1 with subset rotation keys loaded");
        rec("hrotate_gpu_vram_mb", std::to_string(g_hrot).c_str(), "0.0", 1, "null", "after one HRotate");
        rec("hrotate_host_rss_mb", std::to_string(r_hrot).c_str(), "0.0", 1, "null", "after one HRotate");
        rec("bootstrap_keygen", "null", "null", 1, "null", (std::string("status=") + bootStatus + "; after rotation subset; host_avail_mb=" + std::to_string(host_avail_mb())).c_str());
        fclose(out);
    }
    return 0;
}
