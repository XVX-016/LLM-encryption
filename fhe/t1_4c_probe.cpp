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

struct Mem {
    double gpu_used = -1, gpu_free = -1, gpu_total = -1;
    double smi_used = -1;
    double rss = -1, avail = -1, total = -1;
    std::string cuda_err;
};

static Mem measure() {
    Mem m;
    cudaError_t e = cudaDeviceSynchronize();
    if (e != cudaSuccess) m.cuda_err = cudaGetErrorString(e);
    size_t fr = 0, tot = 0;
    cudaError_t e2 = cudaMemGetInfo(&fr, &tot);
    if (e2 != cudaSuccess) {
        if (m.cuda_err.empty()) m.cuda_err = cudaGetErrorString(e2);
    } else {
        m.gpu_free = (double)fr / (1024.0 * 1024.0);
        m.gpu_total = (double)tot / (1024.0 * 1024.0);
        m.gpu_used = m.gpu_total - m.gpu_free;
    }
    m.smi_used = smi_used_mb();
    m.rss = host_rss_mb();
    m.avail = meminfo_mb("MemAvailable:");
    m.total = meminfo_mb("MemTotal:");
    return m;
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

static std::vector<int> load_shifts(const std::string& path) {
    std::vector<int> v;
    std::ifstream in(path);
    int x;
    while (in >> x) if (x != 0) v.push_back(x);
    return v;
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
    if (n % 2 == 0) return (v[n/2 - 1] + v[n/2]) / 2.0;
    return v[n/2];
}

int main() {
    setbuf(stdout, nullptr);
    setbuf(stderr, nullptr);

    const bool is128 = std::getenv("T14_SEC") && std::string(std::getenv("T14_SEC")) == "128";
    int depth = 29;
    if (const char* e = std::getenv("T14_DEPTH")) depth = atoi(e);
    int nkeys = 0;
    if (const char* e = std::getenv("T14_N")) nkeys = atoi(e);
    std::string tag = std::getenv("T14_TAG") ? std::getenv("T14_TAG") : std::to_string(std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::system_clock::now().time_since_epoch()).count());

    const char* sec = is128 ? "HEStd_128_classic" : "INSECURE_TOY (HEStd_NotSet)";

    CCParams<CryptoContextCKKSRNS> p;
    p.SetMultiplicativeDepth(depth);
    p.SetScalingModSize(59);
    p.SetFirstModSize(60);
    p.SetBatchSize(8);
    p.SetSecurityLevel(is128 ? HEStd_128_classic : HEStd_NotSet);
    p.SetScalingTechnique(FLEXIBLEAUTO);
    p.SetKeySwitchTechnique(HYBRID);
    p.SetSecretKeyDist(UNIFORM_TERNARY);
    p.SetNumLargeDigits(4);
    p.SetDevices({0});
    if (!is128) p.SetRingDim(1 << 16);

    auto shifts = load_shifts("results/raw/t1_4_shifts.txt");

    std::cerr << "RUN tag=" << tag << " sec=" << sec << " depth=" << depth << " nkeys=" << nkeys << std::endl;

    Mem m_base = measure();
    Mem m_context, m_keygen, m_relin, m_rot, m_load;
    CryptoContext<DCRTPoly> cc = nullptr;
    KeyPair<DCRTPoly> keys;

    // context init
    {
        Mem mb = measure();
        try {
            cc = GenCryptoContext(p);
        } catch (const std::exception& e) {
            Mem ma = measure();
            std::cerr << "CONTEXT_FAIL " << e.what() << std::endl;
            return 2;
        }
        Mem ma = measure();
        m_context = ma;
        m_base = ma;
    }
    cc->Enable(PKE);
    cc->Enable(KEYSWITCH);
    cc->Enable(LEVELEDSHE);

    // keygen
    {
        Mem mb = measure();
        try {
            keys = cc->KeyGen();
        } catch (const std::exception& e) {
            std::cerr << "KEYGEN_FAIL " << e.what() << std::endl;
            return 2;
        }
        Mem ma = measure();
        m_keygen = ma;
        m_base = ma;
    }

    // relin
    {
        Mem mb = measure();
        try {
            cc->EvalMultKeyGen(keys.secretKey);
        } catch (const std::exception& e) {
            std::cerr << "RELIN_FAIL " << e.what() << std::endl;
            return 2;
        }
        Mem ma = measure();
        m_relin = ma;
        m_base = ma;
    }

    // rotation keys
    for (int i = 0; i < nkeys && i < (int)shifts.size(); i++) {
        Mem mb = measure();
        try {
            cc->EvalRotateKeyGen(keys.secretKey, std::vector<int>{shifts[i]});
        } catch (const std::exception& e) {
            std::cerr << "ROT_FAIL key=" << (i+1) << " " << e.what() << std::endl;
            return 3;
        }
        Mem ma = measure();
        m_base = ma;
    }
    m_rot = measure();
    m_base = m_rot;

    // load context
    {
        Mem mb = measure();
        try {
            cc->LoadContext(keys.publicKey);
        } catch (const std::exception& e) {
            Mem ma = measure();
            std::cerr << "LOADCTX_FAIL " << e.what() << " cuda=" << (ma.cuda_err.empty() ? "none" : ma.cuda_err) << std::endl;
            return 4;
        }
        Mem ma = measure();
        m_load = ma;
        m_base = ma;
    }

    // data
    std::vector<double> a(8, 0.5), b(8, 0.25);
    Plaintext pa = cc->MakeCKKSPackedPlaintext(a);
    Plaintext pb = cc->MakeCKKSPackedPlaintext(b);
    auto ca = cc->Encrypt(keys.publicKey, pa);
    auto cb = cc->Encrypt(keys.publicKey, pb);

    // HMult warmup + 20
    for (int w = 0; w < 3; w++) {
        auto r = cc->EvalMult(ca, cb);
        (void)r;
        cudaDeviceSynchronize();
    }
    std::vector<double> hmTimes;
    for (int r = 0; r < 20; r++) {
        auto t0 = std::chrono::high_resolution_clock::now();
        auto r1 = cc->EvalMult(ca, cb);
        (void)r1;
        cudaDeviceSynchronize();
        auto t1 = std::chrono::high_resolution_clock::now();
        hmTimes.push_back(std::chrono::duration<double, std::milli>(t1 - t0).count());
    }
    double medHm = median_vec(hmTimes);

    // HRotate warmup + 20
    int rotShift = (nkeys > 0) ? shifts[0] : 0;
    std::vector<double> hrTimes;
    bool hrOk = true;
    std::string hrErr;
    try {
        for (int w = 0; w < 3; w++) {
            auto r = cc->EvalRotate(ca, rotShift);
            (void)r;
            cudaDeviceSynchronize();
        }
        for (int r = 0; r < 20; r++) {
            auto t0 = std::chrono::high_resolution_clock::now();
            auto r1 = cc->EvalRotate(ca, rotShift);
            (void)r1;
            cudaDeviceSynchronize();
            auto t1 = std::chrono::high_resolution_clock::now();
            hrTimes.push_back(std::chrono::duration<double, std::milli>(t1 - t0).count());
        }
    } catch (const std::exception& e) {
        hrOk = false;
        hrErr = e.what();
    }
    double medHr = hrOk ? median_vec(hrTimes) : -1.0;

    Mem m_final = measure();

    std::cout << "T14C"
              << " tag=" << tag
              << " sec=" << sec
              << " depth=" << depth
              << " nkeys=" << nkeys
              << " gpu_mb=" << m_load.gpu_used
              << " smi_mb=" << m_load.smi_used
              << " rss_mb=" << m_load.rss
              << " hmult_median_ms=" << medHm
              << " hrotate_median_ms=" << medHr
              << " rot_shift=" << rotShift
              << " hr_ok=" << (hrOk ? 1 : 0)
              << std::endl;

    // JSONL
    FILE* out = fopen("results/raw/t1_4c.jsonl", "a");
    if (out) {
        std::string gct = gpu_clock_temp();
        fprintf(out,
            "{\"git_commit\":\"bd2941e454fed0b83149358365a4ea47e56ab150\",\"milestone\":\"M1\",\"task\":\"T1.4c\",\"gpu\":\"RTX 4060 Laptop\",%s,\"library\":\"FIDESlib\",\"library_commit\":\"ba79c3c2f66b8c57ad615f3ea0fa6daacea223ad\",\"params\":{\"N\":%u,\"levels\":%d,\"scale_bits\":59,\"dnum\":4,\"security\":\"%s\"},\"input_shape\":[8],\"metric\":\"rotation_sweep\",\"value\":%.6f,\"std\":0.0,\"n_runs\":20,\"max_abs_err\":null,\"run_tag\":\"%s\",\"rotation_keys\":%d,\"gpu_vram_mb\":%.3f,\"nvidia_smi_mb\":%.1f,\"host_rss_mb\":%.3f,\"hmult_median_ms\":%.6f,\"hrotate_median_ms\":%.6f,\"hr_ok\":%s,\"hr_error\":\"%s\",\"notes\":\"clean process; sync before measure; warmup 3; 20 runs\"}\n",
            gct.c_str(), 8, depth, sec, m_load.gpu_used, tag.c_str(), nkeys, m_load.gpu_used, m_load.smi_used, m_load.rss, medHm, medHr, hrOk ? "true" : "false", json_escape(hrErr).c_str());
        fclose(out);
    }

    return 0;
}
