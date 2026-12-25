#include <fideslib.hpp>
#include <openfhe.h>
#include <CKKS/Context.cuh>
#include <CKKS/KeySwitchingKey.cuh>

#include <cuda_runtime.h>
#include <unistd.h>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <map>
#include <set>
#include <sstream>
#include <string>
#include <vector>

using namespace fideslib;

static const char* LIB_COMMIT = "ba79c3c2f66b8c57ad615f3ea0fa6daacea223ad";
static const char* OUT_PATH = "results/raw/t1_6.jsonl";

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

static std::vector<int> load_shifts(const std::string& path) {
    std::vector<int> v;
    std::ifstream in(path);
    int x;
    while (in >> x) if (x != 0) v.push_back(x);
    return v;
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
    p.SetBatchSize(8);
    p.SetSecurityLevel(HEStd_128_classic);
    p.SetScalingTechnique(FLEXIBLEAUTO);
    p.SetKeySwitchTechnique(HYBRID);
    p.SetSecretKeyDist(UNIFORM_TERNARY);
    p.SetNumLargeDigits(4);
    if (use_gpu) p.SetDevices({0});
}

struct DepthResult {
    int depth = 0;
    bool ok = false;
    uint32_t ring_dim = 0;
    size_t q_limbs = 0;
    size_t p_limbs = 0;
    std::string error;
};

static DepthResult probe_depth(int depth, const std::string& step, bool log) {
    DepthResult r;
    r.depth = depth;
    lbcrypto::CCParams<lbcrypto::CryptoContextCKKSRNS> p;
    p.SetMultiplicativeDepth(depth);
    p.SetScalingModSize(59);
    p.SetFirstModSize(60);
    p.SetBatchSize(8);
    p.SetSecurityLevel(lbcrypto::HEStd_128_classic);
    p.SetScalingTechnique(lbcrypto::FLEXIBLEAUTO);
    p.SetKeySwitchTechnique(lbcrypto::HYBRID);
    p.SetSecretKeyDist(lbcrypto::UNIFORM_TERNARY);
    p.SetNumLargeDigits(4);
    try {
        auto cc = lbcrypto::GenCryptoContext(p);
        r.ring_dim = cc->GetRingDimension();
        auto cryptoParams = std::dynamic_pointer_cast<lbcrypto::CryptoParametersCKKSRNS>(
            cc->GetCryptoParameters());
        if (!cryptoParams) {
            r.error = "failed to get CryptoParametersCKKSRNS";
            r.ok = false;
        } else {
            auto elem = cryptoParams->GetElementParams();
            r.q_limbs = elem ? elem->GetParams().size() : 0;
            auto paramsP = cryptoParams->GetParamsP();
            r.p_limbs = paramsP ? paramsP->GetParams().size() : 0;
            r.ok = true;
        }
    } catch (const std::exception& e) {
        r.error = e.what();
        r.ok = false;
    } catch (...) {
        r.error = "unknown exception";
        r.ok = false;
    }
    printf("T16_SEARCH step=%s depth=%d ok=%d ring_dim=%u q_limbs=%zu p_limbs=%zu error=%s\n",
           step.c_str(), depth, r.ok ? 1 : 0, r.ring_dim, r.q_limbs, r.p_limbs,
           r.error.c_str());
    fflush(stdout);
    if (log) {
        std::ostringstream rec;
        rec << "{\"git_commit\":\"" << git_commit() << "\",\"milestone\":\"M1\",\"task\":\"T1.6\","
            << "\"gpu\":\"RTX 4060 Laptop\"," << gpu_clock_temp() << ","
            << "\"library\":\"FIDESlib\",\"library_commit\":\"" << LIB_COMMIT << "\","
            << "\"security\":\"HEStd_128_classic\","
            << "\"params\":{\"scale_bits\":59,\"first_bits\":60,\"dnum\":4,\"batch_size\":8},"
            << "\"metric\":\"depth_search\",\"step\":\"" << step << "\","
            << "\"depth\":" << depth << ",\"ring_dim\":" << r.ring_dim
            << ",\"q_limbs\":" << r.q_limbs << ",\"p_limbs\":" << r.p_limbs
            << ",\"fits_ring_65536\":" << ((r.ok && r.ring_dim == 65536) ? "true" : "false")
            << ",\"valid\":" << (r.ok ? "true" : "false")
            << ",\"error\":\"" << json_escape(r.error) << "\","
            << "\"n_runs\":1,\"notes\":\"GenCryptoContext with HEStd_128_classic, FLEXIBLEAUTO, HYBRID, UNIFORM_TERNARY; q_limbs=GetElementParams().GetParams().size(); p_limbs=GetParamsP().GetParams().size()\"}";
        write_line(rec.str());
    }
    return r;
}

static int run_search() {
    std::map<int, DepthResult> seen;
    std::vector<int> order;
    auto test = [&](int d, const std::string& step) -> DepthResult {
        auto it = seen.find(d);
        if (it != seen.end()) return it->second;
        DepthResult r = probe_depth(d, step, true);
        seen[d] = r;
        order.push_back(d);
        return r;
    };
    auto fits = [](const DepthResult& r) { return r.ok && r.ring_dim == 65536; };
    auto le65536 = [](const DepthResult& r) { return r.ok && r.ring_dim <= 65536; };

    // Find the first valid depth (small depths fail HYBRID dnum=4 tower splitting).
    int lo = 1;
    DepthResult rlo = test(lo, "lower_bound");
    while (!rlo.ok && lo < 64) {
        lo++;
        rlo = test(lo, "lower_bound");
    }
    if (!rlo.ok) {
        fprintf(stderr, "T16_SEARCH failure: no valid depth up to %d (error=%s)\n", lo, rlo.error.c_str());
        return 2;
    }

    // Bracket the upper depth where ringDim exceeds 65536 (ringDim grows with depth).
    int hi = lo;
    DepthResult rhi = rlo;
    while (rhi.ok && rhi.ring_dim <= 65536 && hi < 256) {
        lo = hi;
        rlo = rhi;
        hi *= 2;
        rhi = test(hi, "upper_probe");
    }
    if (rhi.ok && rhi.ring_dim <= 65536) {
        fprintf(stderr, "T16_SEARCH failure: no depth with ringDim > 65536 up to %d\n", hi);
        return 2;
    }

    // Binary search for the largest depth that still gives ringDim <= 65536.
    while (lo + 1 < hi) {
        int mid = lo + (hi - lo) / 2;
        DepthResult rm = test(mid, "binary_search");
        if (le65536(rm)) lo = mid;
        else hi = mid;
    }

    DepthResult best = seen[lo];
    DepthResult next = test(lo + 1, "boundary_check");
    printf("T16_SEARCH_RESULT max_depth=%d ring_dim=%u q_limbs=%zu p_limbs=%zu next_depth=%d next_ring_dim=%u next_ok=%d\n",
           lo, best.ring_dim, best.q_limbs, best.p_limbs, lo + 1, next.ring_dim,
           next.ok ? 1 : 0);
    fflush(stdout);

    std::ostringstream tested, rec;
    tested << "[";
    for (size_t i = 0; i < order.size(); i++) {
        if (i) tested << ",";
        tested << order[i];
    }
    tested << "]";
    rec << "{\"git_commit\":\"" << git_commit() << "\",\"milestone\":\"M1\",\"task\":\"T1.6\","
        << "\"gpu\":\"RTX 4060 Laptop\"," << gpu_clock_temp() << ","
        << "\"library\":\"FIDESlib\",\"library_commit\":\"" << LIB_COMMIT << "\","
        << "\"security\":\"HEStd_128_classic\","
        << "\"params\":{\"scale_bits\":59,\"first_bits\":60,\"dnum\":4,\"batch_size\":8},"
        << "\"metric\":\"depth_search_result\",\"value\":" << lo
        << ",\"max_depth\":" << lo << ",\"ring_dim\":" << best.ring_dim
        << ",\"q_limbs\":" << best.q_limbs << ",\"p_limbs\":" << best.p_limbs
        << ",\"next_depth\":" << (lo + 1) << ",\"next_ring_dim\":" << next.ring_dim
        << ",\"next_valid\":" << (next.ok ? "true" : "false")
        << ",\"tested_depths\":" << tested.str()
        << ",\"n_runs\":1,\"notes\":\"largest multDepth with HEStd_128_classic, 59/60-bit primes, dnum=4, batchSize=8, FLEXIBLEAUTO, HYBRID that gives ringDim 65536\"}";
    write_line(rec.str());
    if (!fits(best) || le65536(next)) return 3;
    return 0;
}

static void write_stage_record(const std::string& tag, int depth, int nkeys, uint32_t ring_dim,
                               const std::string& stage, const Mem& b, const Mem& a,
                               double ms, const std::string& error, const std::string& notes) {
    std::ostringstream rec;
    rec << "{\"git_commit\":\"" << git_commit() << "\",\"milestone\":\"M1\",\"task\":\"T1.6\","
        << "\"gpu\":\"RTX 4060 Laptop\"," << gpu_clock_temp() << ","
        << "\"library\":\"FIDESlib\",\"library_commit\":\"" << LIB_COMMIT << "\","
        << "\"security\":\"HEStd_128_classic\","
        << "\"params\":{\"ring_dim\":" << ring_dim << ",\"depth\":" << depth
        << ",\"scale_bits\":59,\"first_bits\":60,\"dnum\":4,\"batch_size\":8},"
        << "\"metric\":\"stage\",\"run_tag\":\"" << tag << "\",\"stage\":\"" << stage << "\","
        << "\"nkeys\":" << nkeys << ","
        << "\"gpu_used_before_mb\":" << b.gpu_used << ",\"gpu_used_after_mb\":" << a.gpu_used
        << ",\"gpu_free_mb\":" << a.gpu_free << ",\"nvidia_smi_mb\":" << a.smi_used
        << ",\"delta_gpu_mb\":" << (a.gpu_used - b.gpu_used)
        << ",\"host_rss_before_mb\":" << b.rss << ",\"host_rss_after_mb\":" << a.rss
        << ",\"delta_host_rss_mb\":" << (a.rss - b.rss)
        << ",\"host_avail_mb\":" << a.avail << ",\"ms\":" << ms
        << ",\"cuda_error\":\"" << json_escape(a.cuda_err)
        << "\",\"error\":\"" << json_escape(error) << "\","
        << "\"n_runs\":1,\"notes\":\"" << json_escape(notes) << "\"}";
    write_line(rec.str());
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

static int run_measure(int depth, int nkeys, const std::string& tag) {
    auto shifts = load_shifts("results/raw/t1_4_shifts.txt");
    if (nkeys > 0 && shifts.size() < (size_t)nkeys) {
        fprintf(stderr, "not enough shifts in results/raw/t1_4_shifts.txt: need %d have %zu\n",
                nkeys, shifts.size());
        return 2;
    }
    CCParams<CryptoContextCKKSRNS> p;
    base_params(p, depth, true);

    auto now = []() { return std::chrono::high_resolution_clock::now(); };
    auto ms_since = [](std::chrono::high_resolution_clock::time_point t0) {
        return std::chrono::duration<double, std::milli>(
                   std::chrono::high_resolution_clock::now() - t0)
            .count();
    };

    Mem m_before = measure();
    CryptoContext<DCRTPoly> cc = nullptr;
    uint32_t ring_dim = 0;
    auto t0 = now();
    try {
        cc = GenCryptoContext(p);
        ring_dim = cc->GetRingDimension();
    } catch (const std::exception& e) {
        Mem m_after = measure();
        write_stage_record(tag, depth, nkeys, ring_dim, "context_init", m_before, m_after,
                           ms_since(t0), e.what(), "GenCryptoContext failed");
        fprintf(stderr, "T16_MEASURE context_init failed: %s\n", e.what());
        return 2;
    }
    Mem m_after = measure();
    write_stage_record(tag, depth, nkeys, ring_dim, "context_init", m_before, m_after,
                       ms_since(t0), "", "GenCryptoContext");
    printf("T16_MEASURE tag=%s depth=%d nkeys=%d ring_dim=%u context_gpu_mb=%.3f context_delta_gpu_mb=%.3f\n",
           tag.c_str(), depth, nkeys, ring_dim, m_after.gpu_used, m_after.gpu_used - m_before.gpu_used);
    fflush(stdout);
    cc->Enable(PKE);
    cc->Enable(KEYSWITCH);
    cc->Enable(LEVELEDSHE);

    m_before = m_after;
    t0 = now();
    KeyPair<DCRTPoly> keys;
    try {
        keys = cc->KeyGen();
    } catch (const std::exception& e) {
        m_after = measure();
        write_stage_record(tag, depth, nkeys, ring_dim, "keygen", m_before, m_after,
                           ms_since(t0), e.what(), "KeyGen failed");
        fprintf(stderr, "T16_MEASURE keygen failed: %s\n", e.what());
        return 2;
    }
    m_after = measure();
    write_stage_record(tag, depth, nkeys, ring_dim, "keygen", m_before, m_after,
                       ms_since(t0), "", "KeyGen");
    m_before = m_after;

    t0 = now();
    try {
        cc->EvalMultKeyGen(keys.secretKey);
    } catch (const std::exception& e) {
        m_after = measure();
        write_stage_record(tag, depth, nkeys, ring_dim, "relin_key", m_before, m_after,
                           ms_since(t0), e.what(), "EvalMultKeyGen failed");
        fprintf(stderr, "T16_MEASURE relin_key failed: %s\n", e.what());
        return 2;
    }
    m_after = measure();
    write_stage_record(tag, depth, nkeys, ring_dim, "relin_key", m_before, m_after,
                       ms_since(t0), "", "EvalMultKeyGen");
    m_before = m_after;

    for (int i = 0; i < nkeys; i++) {
        m_before = m_after;
        t0 = now();
        try {
            cc->EvalRotateKeyGen(keys.secretKey, std::vector<int>{shifts[i]});
        } catch (const std::exception& e) {
            m_after = measure();
            std::ostringstream notes;
            notes << "key=" << (i + 1) << " shift=" << shifts[i];
            write_stage_record(tag, depth, i + 1, ring_dim, "rotation_key_added", m_before,
                               m_after, ms_since(t0), e.what(), notes.str());
            fprintf(stderr, "T16_MEASURE rotation_key_added failed: %s\n", e.what());
            return 3;
        }
        m_after = measure();
        std::ostringstream notes;
        notes << "key=" << (i + 1) << " shift=" << shifts[i];
        write_stage_record(tag, depth, i + 1, ring_dim, "rotation_key_added", m_before,
                           m_after, ms_since(t0), "", notes.str());
        printf("T16_ROTKEY tag=%s key=%d shift=%d host_rss_mb=%.3f delta_host_rss_mb=%.3f\n",
               tag.c_str(), i + 1, shifts[i], m_after.rss, m_after.rss - m_before.rss);
        fflush(stdout);
    }

    m_before = m_after;
    t0 = now();
    try {
        cc->LoadContext(keys.publicKey);
    } catch (const std::exception& e) {
        m_after = measure();
        std::string err = std::string(e.what());
        cudaError_t ce = cudaGetLastError();
        if (!m_after.cuda_err.empty()) err += std::string(" | cudaDevice=") + m_after.cuda_err;
        std::string cer = cudaGetErrorString(ce);
        if (!cer.empty() && cer != "no error") err += std::string(" | cudaGetLastError=") + cer;
        write_stage_record(tag, depth, nkeys, ring_dim, "load_context", m_before, m_after,
                           ms_since(t0), err, "LoadContext(publicKey) failed");
        fprintf(stderr, "T16_MEASURE load_context failed: %s\n", err.c_str());
        return 4;
    }
    m_after = measure();
    write_stage_record(tag, depth, nkeys, ring_dim, "load_context", m_before, m_after,
                       ms_since(t0), "", "LoadContext(publicKey)");
    printf("T16_LOADED tag=%s depth=%d nkeys=%d ring_dim=%u gpu_used_mb=%.3f gpu_free_mb=%.3f host_rss_mb=%.3f host_avail_mb=%.3f\n",
           tag.c_str(), depth, nkeys, ring_dim, m_after.gpu_used, m_after.gpu_free,
           m_after.rss, m_after.avail);
    fflush(stdout);

    GpuKeyMem gkm = gpu_key_mem(cc);
    if (gkm.ok) {
        double per_key_mb = gkm.n_rot_keys > 0 ? gkm.rot_key_bytes / gkm.n_rot_keys / (1024.0 * 1024.0) : 0.0;
        std::ostringstream rec;
        rec << "{\"git_commit\":\"" << git_commit() << "\",\"milestone\":\"M1\",\"task\":\"T1.6\","
            << "\"gpu\":\"RTX 4060 Laptop\"," << gpu_clock_temp() << ","
            << "\"library\":\"FIDESlib\",\"library_commit\":\"" << LIB_COMMIT << "\","
            << "\"security\":\"HEStd_128_classic\","
            << "\"params\":{\"ring_dim\":" << ring_dim << ",\"depth\":" << depth
            << ",\"scale_bits\":59,\"first_bits\":60,\"dnum\":4,\"batch_size\":8},"
            << "\"metric\":\"exact_gpu_key_memory\",\"run_tag\":\"" << tag << "\","
            << "\"nkeys\":" << nkeys << ",\"n_rot_keys_in_gpu_context\":" << gkm.n_rot_keys
            << ",\"rot_key_bytes_total\":" << gkm.rot_key_bytes
            << ",\"rot_key_bytes_per_key\":" << (gkm.n_rot_keys > 0 ? gkm.rot_key_bytes / gkm.n_rot_keys : 0.0)
            << ",\"rot_key_mb_per_key\":" << per_key_mb
            << ",\"eval_key_mb\":" << (gkm.eval_key_bytes / (1024.0 * 1024.0))
            << ",\"precomp_mb\":" << (gkm.precomp_bytes / (1024.0 * 1024.0))
            << ",\"aux_mb\":" << (gkm.aux_bytes / (1024.0 * 1024.0))
            << ",\"n_runs\":1,\"notes\":\"FIDESlib KeySwitchingKey::getMemoryUsage() summed over GPU context rotation keys; MB=MiB\"}";
        write_line(rec.str());
        printf("T16_KEYMEM tag=%s nkeys=%d gpu_ctx_rot_keys=%d rot_mb_per_key=%.6f eval_mb=%.3f precomp_mb=%.3f aux_mb=%.3f\n",
               tag.c_str(), nkeys, gkm.n_rot_keys, per_key_mb,
               gkm.eval_key_bytes / (1024.0 * 1024.0), gkm.precomp_bytes / (1024.0 * 1024.0),
               gkm.aux_bytes / (1024.0 * 1024.0));
        fflush(stdout);
    }

    if (nkeys <= 0) return 0;

    std::vector<double> a(8, 0.5), b(8, 0.25);
    Plaintext pa = cc->MakeCKKSPackedPlaintext(a);
    Plaintext pb = cc->MakeCKKSPackedPlaintext(b);
    auto ca = cc->Encrypt(keys.publicKey, pa);
    auto cb = cc->Encrypt(keys.publicKey, pb);

    // HMult warmup + 20
    try {
        for (int w = 0; w < 3; w++) {
            auto r = cc->EvalMult(ca, cb);
            (void)r;
            cudaDeviceSynchronize();
        }
        std::vector<double> times;
        const int N = 20;
        for (int r = 0; r < N; r++) {
            auto t1 = now();
            auto r1 = cc->EvalMult(ca, cb);
            (void)r1;
            cudaDeviceSynchronize();
            times.push_back(ms_since(t1));
        }
        double med = median_vec(times);
        double mn = *std::min_element(times.begin(), times.end());
        double mx = *std::max_element(times.begin(), times.end());
        std::ostringstream rec;
        rec << "{\"git_commit\":\"" << git_commit() << "\",\"milestone\":\"M1\",\"task\":\"T1.6\","
            << "\"gpu\":\"RTX 4060 Laptop\"," << gpu_clock_temp() << ","
            << "\"library\":\"FIDESlib\",\"library_commit\":\"" << LIB_COMMIT << "\","
            << "\"security\":\"HEStd_128_classic\","
            << "\"params\":{\"ring_dim\":" << ring_dim << ",\"depth\":" << depth
            << ",\"scale_bits\":59,\"first_bits\":60,\"dnum\":4,\"batch_size\":8},"
            << "\"metric\":\"hmult_median_ms\",\"run_tag\":\"" << tag << "\",\"nkeys\":" << nkeys
            << ",\"value\":" << med << ",\"median_ms\":" << med
            << ",\"min_ms\":" << mn << ",\"max_ms\":" << mx
            << ",\"n_runs\":" << N
            << ",\"notes\":\"EvalMult(ca,cb); 3 warmup; cudaDeviceSynchronize each run; input_shape [8]\"}";
        write_line(rec.str());
        printf("T16_HMULT tag=%s median_ms=%.6f min_ms=%.6f max_ms=%.6f n=%d\n",
               tag.c_str(), med, mn, mx, N);
        fflush(stdout);
    } catch (const std::exception& e) {
        std::ostringstream rec;
        rec << "{\"git_commit\":\"" << git_commit() << "\",\"milestone\":\"M1\",\"task\":\"T1.6\","
            << "\"gpu\":\"RTX 4060 Laptop\"," << gpu_clock_temp() << ","
            << "\"library\":\"FIDESlib\",\"library_commit\":\"" << LIB_COMMIT << "\","
            << "\"security\":\"HEStd_128_classic\","
            << "\"params\":{\"ring_dim\":" << ring_dim << ",\"depth\":" << depth
            << ",\"scale_bits\":59,\"first_bits\":60,\"dnum\":4,\"batch_size\":8},"
            << "\"metric\":\"hmult_median_ms\",\"run_tag\":\"" << tag << "\",\"nkeys\":" << nkeys
            << ",\"value\":null,\"n_runs\":0,\"error\":\"" << json_escape(e.what()) << "\"}";
        write_line(rec.str());
        fprintf(stderr, "T16_HMULT failed: %s\n", e.what());
    }

    // HRotate warmup + 20 using the first loaded rotation key.
    int rotShift = shifts[0];
    try {
        for (int w = 0; w < 3; w++) {
            auto r = cc->EvalRotate(ca, rotShift);
            (void)r;
            cudaDeviceSynchronize();
        }
        std::vector<double> times;
        const int N = 20;
        for (int r = 0; r < N; r++) {
            auto t1 = now();
            auto r1 = cc->EvalRotate(ca, rotShift);
            (void)r1;
            cudaDeviceSynchronize();
            times.push_back(ms_since(t1));
        }
        double med = median_vec(times);
        double mn = *std::min_element(times.begin(), times.end());
        double mx = *std::max_element(times.begin(), times.end());
        std::ostringstream rec;
        rec << "{\"git_commit\":\"" << git_commit() << "\",\"milestone\":\"M1\",\"task\":\"T1.6\","
            << "\"gpu\":\"RTX 4060 Laptop\"," << gpu_clock_temp() << ","
            << "\"library\":\"FIDESlib\",\"library_commit\":\"" << LIB_COMMIT << "\","
            << "\"security\":\"HEStd_128_classic\","
            << "\"params\":{\"ring_dim\":" << ring_dim << ",\"depth\":" << depth
            << ",\"scale_bits\":59,\"first_bits\":60,\"dnum\":4,\"batch_size\":8},"
            << "\"metric\":\"hrotate_median_ms\",\"run_tag\":\"" << tag << "\",\"nkeys\":" << nkeys
            << ",\"rot_shift\":" << rotShift
            << ",\"value\":" << med << ",\"median_ms\":" << med
            << ",\"min_ms\":" << mn << ",\"max_ms\":" << mx
            << ",\"n_runs\":" << N
            << ",\"notes\":\"EvalRotate(ca, first loaded shift); 3 warmup; cudaDeviceSynchronize each run; input_shape [8]\"}";
        write_line(rec.str());
        printf("T16_HROTATE tag=%s shift=%d median_ms=%.6f min_ms=%.6f max_ms=%.6f n=%d\n",
               tag.c_str(), rotShift, med, mn, mx, N);
        fflush(stdout);
    } catch (const std::exception& e) {
        std::ostringstream rec;
        rec << "{\"git_commit\":\"" << git_commit() << "\",\"milestone\":\"M1\",\"task\":\"T1.6\","
            << "\"gpu\":\"RTX 4060 Laptop\"," << gpu_clock_temp() << ","
            << "\"library\":\"FIDESlib\",\"library_commit\":\"" << LIB_COMMIT << "\","
            << "\"security\":\"HEStd_128_classic\","
            << "\"params\":{\"ring_dim\":" << ring_dim << ",\"depth\":" << depth
            << ",\"scale_bits\":59,\"first_bits\":60,\"dnum\":4,\"batch_size\":8},"
            << "\"metric\":\"hrotate_median_ms\",\"run_tag\":\"" << tag << "\",\"nkeys\":" << nkeys
            << ",\"rot_shift\":" << rotShift
            << ",\"value\":null,\"n_runs\":0,\"error\":\"" << json_escape(e.what()) << "\"}";
        write_line(rec.str());
        fprintf(stderr, "T16_HROTATE failed: %s\n", e.what());
    }
    return 0;
}

static int run_bootstrap(int depth, const std::string& tag) {
    CCParams<CryptoContextCKKSRNS> p;
    base_params(p, depth, true);
    auto now = []() { return std::chrono::high_resolution_clock::now(); };
    auto ms_since = [](std::chrono::high_resolution_clock::time_point t0) {
        return std::chrono::duration<double, std::milli>(
                   std::chrono::high_resolution_clock::now() - t0)
            .count();
    };

    Mem m_before = measure();
    auto t0 = now();
    CryptoContext<DCRTPoly> cc = nullptr;
    uint32_t ring_dim = 0;
    try {
        cc = GenCryptoContext(p);
        ring_dim = cc->GetRingDimension();
    } catch (const std::exception& e) {
        Mem m_after = measure();
        write_stage_record(tag, depth, 0, ring_dim, "context_init", m_before, m_after,
                           ms_since(t0), e.what(), "GenCryptoContext failed");
        fprintf(stderr, "T16_BOOT context_init failed: %s\n", e.what());
        return 2;
    }
    Mem m_after = measure();
    write_stage_record(tag, depth, 0, ring_dim, "context_init", m_before, m_after,
                       ms_since(t0), "", "GenCryptoContext");
    printf("T16_BOOT tag=%s depth=%d ring_dim=%u context_gpu_mb=%.3f\n",
           tag.c_str(), depth, ring_dim, m_after.gpu_used);
    fflush(stdout);
    cc->Enable(PKE);
    cc->Enable(KEYSWITCH);
    cc->Enable(LEVELEDSHE);

    m_before = m_after;
    t0 = now();
    KeyPair<DCRTPoly> keys;
    try {
        keys = cc->KeyGen();
        cc->EvalMultKeyGen(keys.secretKey);
    } catch (const std::exception& e) {
        m_after = measure();
        write_stage_record(tag, depth, 0, ring_dim, "keygen_relin", m_before, m_after,
                           ms_since(t0), e.what(), "KeyGen + EvalMultKeyGen failed");
        fprintf(stderr, "T16_BOOT keygen_relin failed: %s\n", e.what());
        return 2;
    }
    m_after = measure();
    write_stage_record(tag, depth, 0, ring_dim, "keygen_relin", m_before, m_after,
                       ms_since(t0), "", "KeyGen + EvalMultKeyGen");

    m_before = m_after;
    t0 = now();
    try {
        cc->Enable(ADVANCEDSHE);
        cc->Enable(FHE);
    } catch (const std::exception& e) {
        m_after = measure();
        write_stage_record(tag, depth, 0, ring_dim, "enable_fhe", m_before, m_after,
                           ms_since(t0), e.what(), "Enable(ADVANCEDSHE/FHE) failed");
        fprintf(stderr, "T16_BOOT enable_fhe failed: %s\n", e.what());
        return 2;
    }
    m_after = measure();
    write_stage_record(tag, depth, 0, ring_dim, "enable_fhe", m_before, m_after,
                       ms_since(t0), "", "Enable(ADVANCEDSHE) + Enable(FHE)");

    m_before = m_after;
    t0 = now();
    try {
        cc->EvalBootstrapSetup({3, 3}, {0, 0}, 8, 0);
    } catch (const std::exception& e) {
        m_after = measure();
        write_stage_record(tag, depth, 0, ring_dim, "bootstrap_setup", m_before, m_after,
                           ms_since(t0), e.what(),
                           "EvalBootstrapSetup({3,3},{0,0},8,0) failed");
        fprintf(stderr, "T16_BOOT bootstrap_setup failed: %s\n", e.what());
        return 3;
    }
    m_after = measure();
    write_stage_record(tag, depth, 0, ring_dim, "bootstrap_setup", m_before, m_after,
                       ms_since(t0), "", "EvalBootstrapSetup({3,3},{0,0},8,0)");
    printf("T16_BOOT stage=bootstrap_setup ok host_rss_mb=%.3f host_avail_mb=%.3f\n",
           m_after.rss, m_after.avail);
    fflush(stdout);

    m_before = m_after;
    t0 = now();
    try {
        cc->EvalBootstrapKeyGen(keys.secretKey, 8);
    } catch (const std::exception& e) {
        m_after = measure();
        write_stage_record(tag, depth, 0, ring_dim, "bootstrap_keygen", m_before, m_after,
                           ms_since(t0), e.what(),
                           "EvalBootstrapKeyGen(secretKey, 8) failed");
        fprintf(stderr, "T16_BOOT bootstrap_keygen failed: %s\n", e.what());
        return 3;
    }
    m_after = measure();
    write_stage_record(tag, depth, 0, ring_dim, "bootstrap_keygen", m_before, m_after,
                       ms_since(t0), "", "EvalBootstrapKeyGen(secretKey, 8)");
    printf("T16_BOOT stage=bootstrap_keygen ok gpu_mb=%.3f host_rss_mb=%.3f host_avail_mb=%.3f\n",
           m_after.gpu_used, m_after.rss, m_after.avail);
    fflush(stdout);

    m_before = m_after;
    t0 = now();
    try {
        cc->LoadContext(keys.publicKey);
    } catch (const std::exception& e) {
        m_after = measure();
        std::string err = std::string(e.what());
        cudaError_t ce = cudaGetLastError();
        if (!m_after.cuda_err.empty()) err += std::string(" | cudaDevice=") + m_after.cuda_err;
        std::string cer = cudaGetErrorString(ce);
        if (!cer.empty() && cer != "no error") err += std::string(" | cudaGetLastError=") + cer;
        write_stage_record(tag, depth, 0, ring_dim, "load_context", m_before, m_after,
                           ms_since(t0), err, "EvalBootstrapSetup + EvalBootstrapKeyGen + LoadContext failed");
        printf("T16_BOOT_RESULT fits=0 depth=%d ring_dim=%u error=%s\n", depth, ring_dim, err.c_str());
        fflush(stdout);
        fprintf(stderr, "T16_BOOT load_context failed: %s\n", err.c_str());
        return 4;
    }
    m_after = measure();
    write_stage_record(tag, depth, 0, ring_dim, "load_context", m_before, m_after,
                       ms_since(t0), "", "EvalBootstrapSetup + EvalBootstrapKeyGen + LoadContext succeeded");
    printf("T16_BOOT_RESULT fits=1 depth=%d ring_dim=%u gpu_used_mb=%.3f gpu_free_mb=%.3f nvidia_smi_mb=%.1f host_rss_mb=%.3f host_avail_mb=%.3f\n",
           depth, ring_dim, m_after.gpu_used, m_after.gpu_free, m_after.smi_used,
           m_after.rss, m_after.avail);
    fflush(stdout);
    return 0;
}

int main(int argc, char** argv) {
    setbuf(stdout, nullptr);
    setbuf(stderr, nullptr);
    if (argc < 2) {
        fprintf(stderr, "usage: %s search | measure <depth> <nkeys> [tag] | bootstrap <depth> [tag]\n", argv[0]);
        return 1;
    }
    std::string mode = argv[1];
    if (mode == "search") return run_search();
    if (mode == "measure") {
        if (argc < 4) { fprintf(stderr, "measure needs depth nkeys\n"); return 1; }
        int depth = atoi(argv[2]);
        int nkeys = atoi(argv[3]);
        std::string tag = argc >= 5 ? argv[4] : ("d" + std::to_string(depth) + "_k" + std::to_string(nkeys));
        return run_measure(depth, nkeys, tag);
    }
    if (mode == "bootstrap") {
        if (argc < 3) { fprintf(stderr, "bootstrap needs depth\n"); return 1; }
        int depth = atoi(argv[2]);
        std::string tag = argc >= 4 ? argv[3] : ("d" + std::to_string(depth) + "_boot");
        return run_bootstrap(depth, tag);
    }
    fprintf(stderr, "unknown mode: %s\n", mode.c_str());
    return 1;
}
