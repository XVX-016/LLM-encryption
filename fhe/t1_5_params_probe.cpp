#include <fideslib.hpp>
#include <openfhe.h>

#include <cuda_runtime.h>
#include <unistd.h>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

using namespace fideslib;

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

static double gpu_free_mb() {
    size_t fr = 0, tot = 0;
    if (cudaMemGetInfo(&fr, &tot) != cudaSuccess) return -1.0;
    return (double)fr / (1024.0 * 1024.0);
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
    FILE* f = fopen("results/raw/t1_5.jsonl", "a");
    if (!f) { fprintf(stderr, "cannot open results/raw/t1_5.jsonl\n"); return; }
    fprintf(f, "%s\n", line.c_str());
    fclose(f);
}

// ---- Mode: params ----
// Builds the same parameter sets through OpenFHE (used by FIDESlib::GenCryptoContext)
// and reads back the derived ring dimension, dnum and prime bit sizes.
static int run_params() {
    struct Preset { const char* name; const char* sec; bool is128; int depth; };
    Preset presets[] = {
        {"toy_INSECURE_TOY", "INSECURE_TOY (HEStd_NotSet)", false, 29},
        {"128bit_HEStd_128_classic", "HEStd_128_classic", true, 24},
    };
    const std::string gc = git_commit();
    for (const auto& pr : presets) {
        lbcrypto::CCParams<lbcrypto::CryptoContextCKKSRNS> p;
        p.SetMultiplicativeDepth(pr.depth);
        p.SetScalingModSize(59);
        p.SetFirstModSize(60);
        p.SetBatchSize(8);
        p.SetSecurityLevel(pr.is128 ? lbcrypto::HEStd_128_classic : lbcrypto::HEStd_NotSet);
        p.SetScalingTechnique(lbcrypto::FLEXIBLEAUTO);
        p.SetKeySwitchTechnique(lbcrypto::HYBRID);
        p.SetSecretKeyDist(lbcrypto::UNIFORM_TERNARY);
        p.SetNumLargeDigits(4);
        if (!pr.is128) p.SetRingDim(1 << 16);
        auto cc = lbcrypto::GenCryptoContext(p);
        auto cryptoParams = std::dynamic_pointer_cast<lbcrypto::CryptoParametersCKKSRNS>(cc->GetCryptoParameters());
        if (!cryptoParams) { fprintf(stderr, "params: failed to get CryptoParametersCKKSRNS\n"); return 2; }
        uint32_t ringDim = cc->GetRingDimension();
        uint32_t dnum = cryptoParams->GetNumPartQ();
        std::vector<int> qBits;
        std::vector<int> pBits;
        std::ostringstream qs, ps;
        auto elem = cryptoParams->GetElementParams();
        for (const auto& t : elem->GetParams()) {
            qBits.push_back((int)t->GetModulus().GetMSB());
            qs << (qs.tellp() > 0 ? "," : "") << qBits.back();
        }
        auto paramsP = cryptoParams->GetParamsP();
        if (paramsP) {
            for (const auto& t : paramsP->GetParams()) {
                pBits.push_back((int)t->GetModulus().GetMSB());
                ps << (ps.tellp() > 0 ? "," : "") << pBits.back();
            }
        }
        printf("PRESET name=%s depth=%d ringDim=%u security=%s dnum=%u\n",
               pr.name, pr.depth, ringDim, pr.sec, dnum);
        printf("  Q_limbs=%zu Q_prime_bits=[%s]\n  P_limbs=%zu P_prime_bits=[%s]\n",
               qBits.size(), qs.str().c_str(), pBits.size(), ps.str().c_str());
        fflush(stdout);
        std::ostringstream rec;
        rec << "{\"git_commit\":\"" << gc << "\",\"milestone\":\"M1\",\"task\":\"T1.5\","
            << "\"gpu\":\"RTX 4060 Laptop\"," << gpu_clock_temp() << ","
            << "\"library\":\"FIDESlib\",\"library_commit\":\"ba79c3c2f66b8c57ad615f3ea0fa6daacea223ad\","
            << "\"preset\":\"" << pr.name << "\",\"security\":\"" << pr.sec << "\","
            << "\"depth\":" << pr.depth << ",\"ring_dim\":" << ringDim << ","
            << "\"dnum\":" << dnum << ",\"q_limbs\":" << qBits.size() << ",\"p_limbs\":" << pBits.size() << ","
            << "\"q_prime_bits\":[" << qs.str() << "],\"p_prime_bits\":[" << ps.str() << "],"
            << "\"metric\":\"preset_params\",\"n_runs\":1,\"notes\":\"derived by OpenFHE from CCParams; dnum=GetNumPartQ; bits=GetModulus().GetMSB()\"}";
        write_line(rec.str());
    }
    return 0;
}

// ---- Mode: bw ----
// Pinned host-to-device bandwidth for a 256 MiB buffer, median of 20 copies.
static int run_bw() {
    const size_t bytes = 256ull * 1024 * 1024;
    void* h = nullptr;
    void* d = nullptr;
    cudaError_t e = cudaMallocHost(&h, bytes);
    if (e != cudaSuccess) { fprintf(stderr, "cudaMallocHost failed: %s\n", cudaGetErrorString(e)); return 2; }
    e = cudaMalloc(&d, bytes);
    if (e != cudaSuccess) { fprintf(stderr, "cudaMalloc failed: %s\n", cudaGetErrorString(e)); cudaFreeHost(h); return 2; }
    memset(h, 0x5a, bytes);
    cudaStream_t stream = nullptr;
    cudaStreamCreate(&stream);
    for (int i = 0; i < 3; i++) {
        e = cudaMemcpyAsync(d, h, bytes, cudaMemcpyHostToDevice, stream);
        if (e != cudaSuccess) { fprintf(stderr, "warmup copy failed: %s\n", cudaGetErrorString(e)); return 2; }
        cudaStreamSynchronize(stream);
    }
    cudaEvent_t e0 = nullptr, e1 = nullptr;
    cudaEventCreate(&e0);
    cudaEventCreate(&e1);
    std::vector<double> ms;
    const int N = 20;
    for (int i = 0; i < N; i++) {
        cudaEventRecord(e0, stream);
        e = cudaMemcpyAsync(d, h, bytes, cudaMemcpyHostToDevice, stream);
        if (e != cudaSuccess) { fprintf(stderr, "copy failed at iter %d: %s\n", i, cudaGetErrorString(e)); return 2; }
        cudaEventRecord(e1, stream);
        cudaEventSynchronize(e1);
        float t = 0.0f;
        cudaEventElapsedTime(&t, e0, e1);
        ms.push_back((double)t);
    }
    double medMs = median_vec(ms);
    double minMs = *std::min_element(ms.begin(), ms.end());
    double maxMs = *std::max_element(ms.begin(), ms.end());
    double gbs = (double)bytes / (medMs / 1000.0) / 1e9;
    double gbs_bin = (double)bytes / (medMs / 1000.0) / (1024.0 * 1024.0 * 1024.0);
    printf("BW pinned_h2d bytes=%zu median_ms=%.6f GB_per_s=%.3f GiB_per_s=%.3f min_ms=%.6f max_ms=%.6f n=%d\n",
           bytes, medMs, gbs, gbs_bin, minMs, maxMs, N);
    fflush(stdout);
    std::ostringstream rec;
    rec << "{\"git_commit\":\"" << git_commit() << "\",\"milestone\":\"M1\",\"task\":\"T1.5\","
        << "\"gpu\":\"RTX 4060 Laptop\"," << gpu_clock_temp() << ","
        << "\"library\":\"FIDESlib\",\"library_commit\":\"ba79c3c2f66b8c57ad615f3ea0fa6daacea223ad\","
        << "\"metric\":\"pinned_h2d_bw_gbs\",\"value\":" << gbs << ",\"median_ms\":" << medMs
        << ",\"min_ms\":" << minMs << ",\"max_ms\":" << maxMs
        << ",\"bytes\":" << bytes << ",\"n_runs\":" << N
        << ",\"notes\":\"cudaMallocHost buffer; cudaMemcpyAsync H2D; 3 warmup; cudaEvent timing; GB=1e9 B\"}";
    write_line(rec.str());
    cudaEventDestroy(e0);
    cudaEventDestroy(e1);
    cudaStreamDestroy(stream);
    cudaFree(d);
    cudaFreeHost(h);
    return 0;
}

// ---- Mode: boot128 ----
// 128-bit preset, zero rotation keys, bootstrapping setup + keygen + LoadContext.
static int run_boot128() {
    const uint32_t depth = 24;
    const uint32_t scaleModSize = 59;
    const uint32_t firstModSize = 60;
    const uint32_t batchSize = 8;
    const uint32_t numLargeDigits = 4;
    const std::string gc = git_commit();

    auto record = [&](const char* stage, const std::string& status, const std::string& err,
                      double gpu_before, double gpu_after, double rss_before, double rss_after,
                      double ms) {
        double smi = smi_used_mb();
        double avail = meminfo_mb("MemAvailable:");
        printf("BOOT128 stage=%s status=%s gpu_before_mb=%.1f gpu_after_mb=%.1f delta_gpu_mb=%.1f "
               "smi_mb=%.1f rss_before_mb=%.1f rss_after_mb=%.1f host_avail_mb=%.1f ms=%.1f error=%s\n",
               stage, status.c_str(), gpu_before, gpu_after, gpu_after - gpu_before, smi,
               rss_before, rss_after, avail, ms, err.c_str());
        fflush(stdout);
        std::ostringstream rec;
        rec << "{\"git_commit\":\"" << gc << "\",\"milestone\":\"M1\",\"task\":\"T1.5\","
            << "\"gpu\":\"RTX 4060 Laptop\"," << gpu_clock_temp() << ","
            << "\"library\":\"FIDESlib\",\"library_commit\":\"ba79c3c2f66b8c57ad615f3ea0fa6daacea223ad\","
            << "\"metric\":\"boot128_stage\",\"run_tag\":\"t15_boot0\","
            << "\"params\":{\"N\":131072,\"levels\":24,\"scale_bits\":59,\"first_bits\":60,\"dnum\":4,"
            << "\"security\":\"HEStd_128_classic\",\"rotation_keys\":0},"
            << "\"stage\":\"" << stage << "\",\"status\":\"" << status << "\","
            << "\"gpu_used_before_mb\":" << gpu_before << ",\"gpu_used_after_mb\":" << gpu_after
            << ",\"delta_gpu_mb\":" << (gpu_after - gpu_before)
            << ",\"gpu_free_mb\":" << gpu_free_mb() << ",\"nvidia_smi_mb\":" << smi
            << ",\"host_rss_before_mb\":" << rss_before << ",\"host_rss_after_mb\":" << rss_after
            << ",\"host_avail_mb\":" << avail << ",\"ms\":" << ms
            << ",\"n_runs\":1,\"error\":\"" << json_escape(err)
            << "\",\"notes\":\"128-bit preset; no EvalRotateKeyGen; EvalBootstrapSetup(levelBudget={3,3}, dim1={0,0}, slots=8, correctionFactor=0)\"}";
        write_line(rec.str());
    };

    CCParams<CryptoContextCKKSRNS> p;
    p.SetMultiplicativeDepth(depth);
    p.SetScalingModSize(scaleModSize);
    p.SetFirstModSize(firstModSize);
    p.SetBatchSize(batchSize);
    p.SetSecurityLevel(HEStd_128_classic);
    p.SetScalingTechnique(FLEXIBLEAUTO);
    p.SetKeySwitchTechnique(HYBRID);
    p.SetSecretKeyDist(UNIFORM_TERNARY);
    p.SetNumLargeDigits(numLargeDigits);
    p.SetDevices({0});

    auto t_start = std::chrono::high_resolution_clock::now();
    auto elapsed_ms = [&]() {
        return std::chrono::duration<double, std::milli>(std::chrono::high_resolution_clock::now() - t_start).count();
    };
    auto mark = [&]() { t_start = std::chrono::high_resolution_clock::now(); };

    double g0 = gpu_used_mb(), r0 = host_rss_mb();
    CryptoContext<DCRTPoly> cc = nullptr;
    try {
        cc = GenCryptoContext(p);
    } catch (const std::exception& e) {
        record("context_init", "failed", e.what(), g0, gpu_used_mb(), r0, host_rss_mb(), 0.0);
        return 2;
    }
    record("context_init", "ok", "", g0, gpu_used_mb(), r0, host_rss_mb(), 0.0);
    printf("ringDim=%u\n", (unsigned)cc->GetRingDimension());
    fflush(stdout);
    cc->Enable(PKE);
    cc->Enable(KEYSWITCH);
    cc->Enable(LEVELEDSHE);

    mark();
    g0 = gpu_used_mb(); r0 = host_rss_mb();
    KeyPair<DCRTPoly> keys;
    try {
        keys = cc->KeyGen();
        cc->EvalMultKeyGen(keys.secretKey);
    } catch (const std::exception& e) {
        record("keygen_relin", "failed", e.what(), g0, gpu_used_mb(), r0, host_rss_mb(), elapsed_ms());
        return 2;
    }
    record("keygen_relin", "ok", "", g0, gpu_used_mb(), r0, host_rss_mb(), elapsed_ms());

    mark();
    g0 = gpu_used_mb(); r0 = host_rss_mb();
    try {
        cc->Enable(ADVANCEDSHE);
        cc->Enable(FHE);
        cc->EvalBootstrapSetup({3, 3}, {0, 0}, 8, 0);
    } catch (const std::exception& e) {
        record("bootstrap_setup", "failed", e.what(), g0, gpu_used_mb(), r0, host_rss_mb(), elapsed_ms());
        return 3;
    }
    record("bootstrap_setup", "ok", "", g0, gpu_used_mb(), r0, host_rss_mb(), elapsed_ms());

    mark();
    g0 = gpu_used_mb(); r0 = host_rss_mb();
    try {
        cc->EvalBootstrapKeyGen(keys.secretKey, 8);
    } catch (const std::exception& e) {
        record("bootstrap_keygen", "failed", e.what(), g0, gpu_used_mb(), r0, host_rss_mb(), elapsed_ms());
        return 3;
    }
    record("bootstrap_keygen", "ok", "", g0, gpu_used_mb(), r0, host_rss_mb(), elapsed_ms());

    mark();
    g0 = gpu_used_mb(); r0 = host_rss_mb();
    try {
        cc->LoadContext(keys.publicKey);
    } catch (const std::exception& e) {
        cudaError_t ce = cudaGetLastError();
        std::string err = std::string(e.what()) + " | cudaGetLastError=" + cudaGetErrorString(ce);
        record("load_context", "failed", err, g0, gpu_used_mb(), r0, host_rss_mb(), elapsed_ms());
        return 4;
    }
    double g1 = gpu_used_mb(), r1 = host_rss_mb();
    record("load_context", "ok", "", g0, g1, r0, r1, elapsed_ms());
    printf("BOOT128_RESULT completed gpu_used_after_load_mb=%.1f gpu_free_mb=%.1f nvidia_smi_mb=%.1f\n",
           g1, gpu_free_mb(), smi_used_mb());
    fflush(stdout);
    return 0;
}

int main(int argc, char** argv) {
    setbuf(stdout, nullptr);
    setbuf(stderr, nullptr);
    if (argc < 2) {
        fprintf(stderr, "usage: %s params|bw|boot128\n", argv[0]);
        return 1;
    }
    std::string mode = argv[1];
    if (mode == "params") return run_params();
    if (mode == "bw") return run_bw();
    if (mode == "boot128") return run_boot128();
    fprintf(stderr, "unknown mode: %s\n", mode.c_str());
    return 1;
}
