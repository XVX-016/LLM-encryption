#include <fideslib.hpp>

#include <cuda_runtime.h>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

using namespace fideslib;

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

static double used_mb() {
    size_t freeb = 0, total = 0;
    cudaMemGetInfo(&freeb, &total);
    return (double)(total - freeb) / (1024.0 * 1024.0);
}

static std::vector<int> load_shifts(const std::string& path) {
    std::vector<int> v;
    std::ifstream in(path);
    int x;
    while (in >> x) v.push_back(x);
    return v;
}

int main() {
    setbuf(stdout, nullptr);
    setbuf(stderr, nullptr);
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

    double m_context = 0, m_keygen = 0, m_rot = 0, m_hmult = 0, m_hrot = 0, m_boot = 0;
    std::string bootStatus = "not_tried";
    size_t nshifts = 0;

    // context init
    CryptoContext<DCRTPoly> cc = GenCryptoContext(parameters);
    m_context = used_mb();
    std::cerr << "STEP context_init used_mb=" << m_context << std::endl;
    cc->Enable(PKE);
    cc->Enable(KEYSWITCH);
    cc->Enable(LEVELEDSHE);

    // keygen incl relinearization key
    auto keys = cc->KeyGen();
    cc->EvalMultKeyGen(keys.secretKey);
    m_keygen = used_mb();
    std::cerr << "STEP keygen used_mb=" << m_keygen << std::endl;

    // bootstrap keygen attempt (before LoadContext)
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
    m_boot = used_mb();
    std::cerr << "STEP bootstrap " << bootStatus << " used_mb=" << m_boot << std::endl;

    // rotation keys
    auto shifts = load_shifts("results/raw/t1_4_shifts.txt");
    if (const char* e = getenv("T14_MAX_KEYS")) {
        size_t k = (size_t)atoi(e);
        if (k > 0 && k < shifts.size()) shifts.resize(k);
    }
    nshifts = shifts.size();
    std::cerr << "STEP rotation_start n=" << shifts.size() << std::endl;
    cc->EvalRotateKeyGen(keys.secretKey, shifts);
    m_rot = used_mb();
    std::cerr << "STEP rotation_done used_mb=" << m_rot << std::endl;

    cc->LoadContext(keys.publicKey);

    // inputs
    std::vector<double> a(batchSize, 0.5), b(batchSize, 0.25);
    Plaintext pa = cc->MakeCKKSPackedPlaintext(a);
    Plaintext pb = cc->MakeCKKSPackedPlaintext(b);
    auto ca = cc->Encrypt(keys.publicKey, pa);
    auto cb = cc->Encrypt(keys.publicKey, pb);

    // warmup HMult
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
    m_hmult = used_mb();

    // warmup HRotate
    for (int w = 0; w < 3; w++) { auto r = cc->EvalRotate(ca, 1); (void)r; cudaDeviceSynchronize(); }
    for (int r = 0; r < N; r++) {
        auto t0 = std::chrono::high_resolution_clock::now();
        auto r1 = cc->EvalRotate(ca, 1);
        (void)r1;
        cudaDeviceSynchronize();
        auto t1 = std::chrono::high_resolution_clock::now();
        hrTimes.push_back(std::chrono::duration<double, std::milli>(t1 - t0).count());
    }
    m_hrot = used_mb();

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
    std::cout << "context_mb=" << m_context << "\n";
    std::cout << "keygen_mb=" << m_keygen << "\n";
    std::cout << "rotation_keys_mb=" << m_rot << " nshifts=" << nshifts << "\n";
    std::cout << "hmult_median_ms=" << medHm << " std=" << stdHm << " mem_mb=" << m_hmult << "\n";
    std::cout << "hrotate_median_ms=" << medHr << " std=" << stdHr << " mem_mb=" << m_hrot << "\n";
    std::cout << "bootstrap=" << bootStatus << " mem_mb=" << m_boot << "\n";
    std::cout << gct << "\n";

    FILE* out = fopen("results/raw/t1_4.jsonl", "a");
    if (out) {
        fprintf(out, "{\"git_commit\":\"GIT_COMMIT_PLACEHOLDER\",\"milestone\":\"M1\",\"task\":\"T1.4\",\"gpu\":\"RTX 4060 Laptop\",%s,\"library\":\"FIDESlib\",\"library_commit\":\"ba79c3c2f66b8c57ad615f3ea0fa6daacea223ad\",\"params\":{\"N\":%u,\"levels\":%u,\"scale_bits\":%u,\"dnum\":%u,\"security\":\"INSECURE_TOY (HEStd_NotSet)\"},\"input_shape\":[%u],\"metric\":\"context_init_peak_mb\",\"value\":%.3f,\"std\":0.0,\"n_runs\":1,\"max_abs_err\":null,\"notes\":\"used VRAM after GenCryptoContext\"}\n",
            gct.c_str(), ringDim, multDepth, scaleModSize, numLargeDigits, batchSize, m_context);
        fprintf(out, "{\"git_commit\":\"GIT_COMMIT_PLACEHOLDER\",\"milestone\":\"M1\",\"task\":\"T1.4\",\"gpu\":\"RTX 4060 Laptop\",%s,\"library\":\"FIDESlib\",\"library_commit\":\"ba79c3c2f66b8c57ad615f3ea0fa6daacea223ad\",\"params\":{\"N\":%u,\"levels\":%u,\"scale_bits\":%u,\"dnum\":%u,\"security\":\"INSECURE_TOY (HEStd_NotSet)\"},\"input_shape\":[%u],\"metric\":\"keygen_incl_relin_peak_mb\",\"value\":%.3f,\"std\":0.0,\"n_runs\":1,\"max_abs_err\":null,\"notes\":\"KeyGen + EvalMultKeyGen\"}\n",
            gct.c_str(), ringDim, multDepth, scaleModSize, numLargeDigits, batchSize, m_keygen);
        fprintf(out, "{\"git_commit\":\"GIT_COMMIT_PLACEHOLDER\",\"milestone\":\"M1\",\"task\":\"T1.4\",\"gpu\":\"RTX 4060 Laptop\",%s,\"library\":\"FIDESlib\",\"library_commit\":\"ba79c3c2f66b8c57ad615f3ea0fa6daacea223ad\",\"params\":{\"N\":%u,\"levels\":%u,\"scale_bits\":%u,\"dnum\":%u,\"security\":\"INSECURE_TOY (HEStd_NotSet)\"},\"input_shape\":[%u],\"metric\":\"rotation_keys_peak_mb\",\"value\":%.3f,\"std\":0.0,\"n_runs\":1,\"max_abs_err\":null,\"notes\":\"EvalRotateKeyGen for %zu BERT-Tiny layer shifts; full list in results/raw/t1_4_shifts.txt\"}\n",
            gct.c_str(), ringDim, multDepth, scaleModSize, numLargeDigits, batchSize, m_rot, nshifts);
        fprintf(out, "{\"git_commit\":\"GIT_COMMIT_PLACEHOLDER\",\"milestone\":\"M1\",\"task\":\"T1.4\",\"gpu\":\"RTX 4060 Laptop\",%s,\"library\":\"FIDESlib\",\"library_commit\":\"ba79c3c2f66b8c57ad615f3ea0fa6daacea223ad\",\"params\":{\"N\":%u,\"levels\":%u,\"scale_bits\":%u,\"dnum\":%u,\"security\":\"INSECURE_TOY (HEStd_NotSet)\"},\"input_shape\":[%u],\"metric\":\"hmult_latency_ms\",\"value\":%.6f,\"std\":%.6f,\"n_runs\":%d,\"max_abs_err\":null,\"notes\":\"one HMult\"}\n",
            gct.c_str(), ringDim, multDepth, scaleModSize, numLargeDigits, batchSize, medHm, stdHm, N);
        fprintf(out, "{\"git_commit\":\"GIT_COMMIT_PLACEHOLDER\",\"milestone\":\"M1\",\"task\":\"T1.4\",\"gpu\":\"RTX 4060 Laptop\",%s,\"library\":\"FIDESlib\",\"library_commit\":\"ba79c3c2f66b8c57ad615f3ea0fa6daacea223ad\",\"params\":{\"N\":%u,\"levels\":%u,\"scale_bits\":%u,\"dnum\":%u,\"security\":\"INSECURE_TOY (HEStd_NotSet)\"},\"input_shape\":[%u],\"metric\":\"hmult_peak_mb\",\"value\":%.3f,\"std\":0.0,\"n_runs\":1,\"max_abs_err\":null,\"notes\":\"after one HMult\"}\n",
            gct.c_str(), ringDim, multDepth, scaleModSize, numLargeDigits, batchSize, m_hmult);
        fprintf(out, "{\"git_commit\":\"GIT_COMMIT_PLACEHOLDER\",\"milestone\":\"M1\",\"task\":\"T1.4\",\"gpu\":\"RTX 4060 Laptop\",%s,\"library\":\"FIDESlib\",\"library_commit\":\"ba79c3c2f66b8c57ad615f3ea0fa6daacea223ad\",\"params\":{\"N\":%u,\"levels\":%u,\"scale_bits\":%u,\"dnum\":%u,\"security\":\"INSECURE_TOY (HEStd_NotSet)\"},\"input_shape\":[%u],\"metric\":\"hrotate_latency_ms\",\"value\":%.6f,\"std\":%.6f,\"n_runs\":%d,\"max_abs_err\":null,\"notes\":\"one HRotate by 1\"}\n",
            gct.c_str(), ringDim, multDepth, scaleModSize, numLargeDigits, batchSize, medHr, stdHr, N);
        fprintf(out, "{\"git_commit\":\"GIT_COMMIT_PLACEHOLDER\",\"milestone\":\"M1\",\"task\":\"T1.4\",\"gpu\":\"RTX 4060 Laptop\",%s,\"library\":\"FIDESlib\",\"library_commit\":\"ba79c3c2f66b8c57ad615f3ea0fa6daacea223ad\",\"params\":{\"N\":%u,\"levels\":%u,\"scale_bits\":%u,\"dnum\":%u,\"security\":\"INSECURE_TOY (HEStd_NotSet)\"},\"input_shape\":[%u],\"metric\":\"hrotate_peak_mb\",\"value\":%.3f,\"std\":0.0,\"n_runs\":1,\"max_abs_err\":null,\"notes\":\"after one HRotate\"}\n",
            gct.c_str(), ringDim, multDepth, scaleModSize, numLargeDigits, batchSize, m_hrot);
        fprintf(out, "{\"git_commit\":\"GIT_COMMIT_PLACEHOLDER\",\"milestone\":\"M1\",\"task\":\"T1.4\",\"gpu\":\"RTX 4060 Laptop\",%s,\"library\":\"FIDESlib\",\"library_commit\":\"ba79c3c2f66b8c57ad615f3ea0fa6daacea223ad\",\"params\":{\"N\":%u,\"levels\":%u,\"scale_bits\":%u,\"dnum\":%u,\"security\":\"INSECURE_TOY (HEStd_NotSet)\"},\"input_shape\":[8],\"metric\":\"bootstrap_keygen\",\"value\":null,\"std\":null,\"n_runs\":1,\"max_abs_err\":null,\"notes\":\"status=%s; used_mb=%.3f\"}\n",
            gct.c_str(), ringDim, multDepth, scaleModSize, numLargeDigits, bootStatus.c_str(), m_boot);
        fclose(out);
    }
    return 0;
}
