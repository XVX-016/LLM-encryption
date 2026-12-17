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

struct Mem {
    double gpu_used = -1, gpu_free = -1, gpu_total = -1;
    double smi_used = -1;
    double rss = -1, avail = -1, total = -1;
    std::string cuda_err;
};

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

struct CtxInfo {
    CryptoContext<DCRTPoly> cc = nullptr;
    KeyPair<DCRTPoly> keys;
    uint32_t ring_dim = 0;
};

static void write_record(const CtxInfo& ci,
  const std::string& sec, const std::string& tag, int depth, int rot_count,
  const std::string& stage, const Mem& b, const Mem& a,
  const std::string& error, const std::string& error_kind, const std::string& notes) {
    std::string gct = gpu_clock_temp();
    FILE* f = fopen("results/raw/t1_4b.jsonl", "a");
    if (!f) return;
    double dg = (a.gpu_used >= 0 && b.gpu_used >= 0) ? a.gpu_used - b.gpu_used : 0.0;
    double dh = (a.rss >= 0 && b.rss >= 0) ? a.rss - b.rss : 0.0;
    fprintf(f,
      "{\"git_commit\":\"bd2941e454fed0b83149358365a4ea47e56ab150\",\"milestone\":\"M1\",\"task\":\"T1.4b\",\"gpu\":\"RTX 4060 Laptop\",%s,\"library\":\"FIDESlib\",\"library_commit\":\"ba79c3c2f66b8c57ad615f3ea0fa6daacea223ad\",\"params\":{\"N\":%u,\"levels\":%d,\"scale_bits\":59,\"dnum\":4,\"security\":\"%s\"},\"input_shape\":[8],\"metric\":\"%s\",\"value\":%.6f,\"std\":0.0,\"n_runs\":1,\"max_abs_err\":null,\"run_tag\":\"%s\",\"stage\":\"%s\",\"rotation_keys\":%d,\"before\":{\"gpu_used_mb\":%.3f,\"gpu_free_mb\":%.3f,\"nvidia_smi_mb\":%.1f,\"host_rss_mb\":%.3f,\"host_avail_mb\":%.3f,\"host_total_mb\":%.3f},\"after\":{\"gpu_used_mb\":%.3f,\"gpu_free_mb\":%.3f,\"nvidia_smi_mb\":%.1f,\"host_rss_mb\":%.3f,\"host_avail_mb\":%.3f,\"host_total_mb\":%.3f},\"delta_gpu_mb\":%.3f,\"delta_host_mb\":%.3f,\"cuda_error\":\"%s\",\"error\":\"%s\",\"error_kind\":\"%s\",\"notes\":\"%s\"}\n",
      gct.c_str(), ci.ring_dim, depth, sec.c_str(), stage.c_str(), dg,
      tag.c_str(), stage.c_str(), rot_count,
      b.gpu_used, b.gpu_free, b.smi_used, b.rss, b.avail, b.total,
      a.gpu_used, a.gpu_free, a.smi_used, a.rss, a.avail, a.total,
      dg, dh,
      json_escape(a.cuda_err).c_str(), json_escape(error).c_str(), error_kind.c_str(), json_escape(notes).c_str());
    fclose(f);
}

static std::string timed_tag() {
    auto now = std::chrono::system_clock::now();
    return std::to_string(std::chrono::duration_cast<std::chrono::milliseconds>(now.time_since_epoch()).count());
}

int main() {
    setbuf(stdout, nullptr);
    setbuf(stderr, nullptr);

    const bool is128 = std::getenv("T14_SEC") && std::string(std::getenv("T14_SEC")) == "128";
    int depth = 29;
    if (const char* e = std::getenv("T14_DEPTH")) depth = atoi(e);
    int nkeys = 0;
    if (const char* e = std::getenv("T14_N")) nkeys = atoi(e);
    std::string tag = std::getenv("T14_TAG") ? std::getenv("T14_TAG") : timed_tag();

    if (std::getenv("T14_FIND_DEPTH")) {
        for (int d = 1; d <= 200; d++) {
            try {
                CCParams<CryptoContextCKKSRNS> p;
                p.SetMultiplicativeDepth(d);
                p.SetScalingModSize(59);
                p.SetFirstModSize(60);
                p.SetBatchSize(8);
                p.SetSecurityLevel(HEStd_128_classic);
                p.SetScalingTechnique(FLEXIBLEAUTO);
                p.SetKeySwitchTechnique(HYBRID);
                p.SetSecretKeyDist(UNIFORM_TERNARY);
                p.SetNumLargeDigits(4);
                p.SetDevices({0});
                auto cc = GenCryptoContext(p);
                printf("DEPTH %d OK ring=%u\n", d, cc->GetRingDimension());
            } catch (const std::exception& e) {
                printf("DEPTH %d FAIL %s\n", d, e.what());
            }
            fflush(stdout);
        }
        return 0;
    }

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

    CtxInfo ci;
    Mem m_base = measure();
    std::cerr << "RUN tag=" << tag << " sec=" << sec << " depth=" << depth << " nkeys=" << nkeys << std::endl;

    // context init
    Mem m_before = measure();
    try {
        ci.cc = GenCryptoContext(p);
        ci.ring_dim = ci.cc->GetRingDimension();
        Mem m_after = measure();
        write_record(ci, sec, tag, depth, nkeys, "context_init", m_before, m_after, "", "none", "GenCryptoContext");
        m_before = m_after;
    } catch (const std::exception& e) {
        Mem m_after = measure();
        write_record(ci, sec, tag, depth, nkeys, "context_init", m_before, m_after, e.what(), "exception", "GenCryptoContext failed");
        return 2;
    }
    ci.cc->Enable(PKE);
    ci.cc->Enable(KEYSWITCH);
    ci.cc->Enable(LEVELEDSHE);

    // keygen
    m_before = measure();
    try {
        ci.keys = ci.cc->KeyGen();
        Mem m_after = measure();
        write_record(ci, sec, tag, depth, nkeys, "keygen", m_before, m_after, "", "none", "KeyGen");
        m_before = m_after;
    } catch (const std::exception& e) {
        Mem m_after = measure();
        write_record(ci, sec, tag, depth, nkeys, "keygen", m_before, m_after, e.what(), "exception", "KeyGen failed");
        return 2;
    }

    // relin key
    m_before = measure();
    try {
        ci.cc->EvalMultKeyGen(ci.keys.secretKey);
        Mem m_after = measure();
        write_record(ci, sec, tag, depth, nkeys, "relin_key", m_before, m_after, "", "none", "EvalMultKeyGen");
        m_before = m_after;
    } catch (const std::exception& e) {
        Mem m_after = measure();
        write_record(ci, sec, tag, depth, nkeys, "relin_key", m_before, m_after, e.what(), "exception", "EvalMultKeyGen failed");
        return 2;
    }

    // rotation keys one at a time
    auto shifts = load_shifts("results/raw/t1_4_shifts.txt");
    for (int i = 0; i < nkeys && i < (int)shifts.size(); i++) {
        m_before = measure();
        try {
            ci.cc->EvalRotateKeyGen(ci.keys.secretKey, std::vector<int>{shifts[i]});
            Mem m_after = measure();
            char buf[128];
            snprintf(buf, sizeof(buf), "key=%d shift=%d", i + 1, shifts[i]);
            write_record(ci, sec, tag, depth, i + 1, "rotation_key_added", m_before, m_after, "", "none", buf);
            m_before = m_after;
        } catch (const std::exception& e) {
            Mem m_after = measure();
            char buf[128];
            snprintf(buf, sizeof(buf), "key=%d shift=%d", i + 1, shifts[i]);
            write_record(ci, sec, tag, depth, i + 1, "rotation_key_added", m_before, m_after, e.what(), "exception", buf);
            return 3;
        }
    }

    // bootstrap keygen (before LoadContext, as FIDESlib requires)
    m_before = measure();
    try {
        ci.cc->Enable(ADVANCEDSHE);
        ci.cc->Enable(FHE);
        ci.cc->EvalBootstrapSetup({3, 3}, {0, 0}, 8, 0);
        ci.cc->EvalBootstrapKeyGen(ci.keys.secretKey, 8);
        Mem m_after = measure();
        write_record(ci, sec, tag, depth, nkeys, "bootstrap_keygen", m_before, m_after, "", "none", "EvalBootstrapSetup + EvalBootstrapKeyGen, 8 slots");
        m_before = m_after;
    } catch (const std::exception& e) {
        Mem m_after = measure();
        write_record(ci, sec, tag, depth, nkeys, "bootstrap_keygen", m_before, m_after, e.what(), "exception", "bootstrap keygen failed");
        m_before = m_after;
    }

    // load context (uploads keys to GPU)
    m_before = measure();
    try {
        ci.cc->LoadContext(ci.keys.publicKey);
        Mem m_after = measure();
        write_record(ci, sec, tag, depth, nkeys, "load_context", m_before, m_after, "", "none", "LoadContext(publicKey)");
        m_before = m_after;
    } catch (const std::exception& e) {
        Mem m_after = measure();
        std::string kind = "exception";
        std::string what = e.what();
        if (what.find("out of memory") != std::string::npos || what.find("CUDA") != std::string::npos || !m_after.cuda_err.empty())
            kind = "cuda_oom";
        write_record(ci, sec, tag, depth, nkeys, "load_context", m_before, m_after, what, kind, "LoadContext failed");
        cudaError_t ce = cudaGetLastError();
        std::cerr << "LOADCTX_ERROR what=" << what << " cuda=" << cudaGetErrorString(ce) << std::endl;
        return 4;
    }

    Mem m_end = measure();
    std::cerr << "RUN_DONE gpu_mb=" << m_end.gpu_used << " smi_mb=" << m_end.smi_used
              << " host_rss_mb=" << m_end.rss << " host_avail_mb=" << m_end.avail << std::endl;
    return 0;
}
