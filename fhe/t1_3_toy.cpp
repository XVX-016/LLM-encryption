#include <fideslib.hpp>

#include <cuda_runtime.h>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <iostream>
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

int main() {
    uint32_t multDepth = 2;
    uint32_t scaleModSize = 50;
    uint32_t batchSize = 8;

    CCParams<CryptoContextCKKSRNS> parameters;
    parameters.SetMultiplicativeDepth(multDepth);
    parameters.SetScalingModSize(scaleModSize);
    parameters.SetBatchSize(batchSize);
    parameters.SetDevices({0});

    CryptoContext<DCRTPoly> cc = GenCryptoContext(parameters);
    cc->Enable(PKE);
    cc->Enable(KEYSWITCH);
    cc->Enable(LEVELEDSHE);

    auto keys = cc->KeyGen();
    cc->EvalMultKeyGen(keys.secretKey);
    cc->EvalRotateKeyGen(keys.secretKey, {1, 2, 4});
    cc->LoadContext(keys.publicKey);

    std::vector<double> x = {0.25, 0.5, 0.75, 1.0, 2.0, 3.0, 4.0, 5.0};
    std::vector<double> y = {5.0, 4.0, 3.0, 2.0, 1.0, 0.75, 0.5, 0.25};

    Plaintext px = cc->MakeCKKSPackedPlaintext(x);
    Plaintext py = cc->MakeCKKSPackedPlaintext(y);
    auto cx = cc->Encrypt(keys.publicKey, px);
    auto cy = cc->Encrypt(keys.publicKey, py);

    // reference in double
    double refDot = 0.0;
    for (size_t i = 0; i < x.size(); i++) refDot += x[i] * y[i];
    std::vector<double> refPoly(x.size());
    for (size_t i = 0; i < x.size(); i++) refPoly[i] = 1.0 + 2.0 * x[i] + 3.0 * x[i] * x[i];

    // warmup
    for (int w = 0; w < 3; w++) {
        auto cprod = cc->EvalMult(cx, cy);
        auto crot = cc->EvalRotate(cprod, 1);
        (void)crot;
        auto cpoly = cc->EvalMult(cx, cx);
        (void)cpoly;
        cudaDeviceSynchronize();
    }

    const int N = 20;
    std::vector<double> dotTimes, polyTimes;
    double maxErrDot = 0.0, maxErrPoly = 0.0;

    for (int r = 0; r < N; r++) {
        // dot product
        auto t0 = std::chrono::high_resolution_clock::now();
        auto cprod = cc->EvalMult(cx, cy);
        // rotate-and-add reduction for 8 slots
        auto csum = cprod;
        for (int s = 1; s < 8; s <<= 1) {
            auto crot = cc->EvalRotate(csum, s);
            csum = cc->EvalAdd(csum, crot);
        }
        cudaDeviceSynchronize();
        auto t1 = std::chrono::high_resolution_clock::now();
        dotTimes.push_back(std::chrono::duration<double, std::milli>(t1 - t0).count());

        Plaintext res;
        cc->Decrypt(keys.secretKey, csum, &res);
        res->SetLength(batchSize);
        auto vals = res->GetRealPackedValue();
        double decDot = vals[0];
        maxErrDot = std::max(maxErrDot, std::fabs(decDot - refDot));

        // polynomial
        t0 = std::chrono::high_resolution_clock::now();
        auto cx2 = cc->EvalMult(cx, cx);
        auto c3x2 = cc->EvalMult(cx2, 3.0);
        auto c2x = cc->EvalMult(cx, 2.0);
        auto cpoly = cc->EvalAdd(cc->EvalAdd(c3x2, c2x), 1.0);
        (void)cpoly;
        cudaDeviceSynchronize();
        t1 = std::chrono::high_resolution_clock::now();
        polyTimes.push_back(std::chrono::duration<double, std::milli>(t1 - t0).count());
    }

    // redo polynomial correctly with 3*cx^2 + 2*x + 1 in a single measured pass for error
    {
        auto cx2 = cc->EvalMult(cx, cx);
        auto c3x2 = cc->EvalMult(cx2, 3.0);
        auto c2x = cc->EvalMult(cx, 2.0);
        auto cpoly = cc->EvalAdd(cc->EvalAdd(c3x2, c2x), 1.0);
        Plaintext res;
        cc->Decrypt(keys.secretKey, cpoly, &res);
        res->SetLength(batchSize);
        auto vals = res->GetRealPackedValue();
        for (size_t i = 0; i < x.size(); i++) {
            maxErrPoly = std::max(maxErrPoly, std::fabs(vals[i] - refPoly[i]));
        }
    }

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

    double medDot = median(dotTimes);
    double medPoly = median(polyTimes);
    double stdDot = stddev(dotTimes, medDot);
    double stdPoly = stddev(polyTimes, medPoly);

    std::cout << "dot median_ms=" << medDot << " std_ms=" << std::sqrt(0) << "\n";
    std::cout << "poly median_ms=" << medPoly << "\n";
    std::cout << "maxErrDot=" << maxErrDot << "\n";
    std::cout << "maxErrPoly=" << maxErrPoly << "\n";
    std::cout << "N_ring=" << cc->GetRingDimension() << "\n";
    std::cout << gpu_clock_temp() << "\n";

    // JSONL
    FILE* out = fopen("results/raw/t1_3.jsonl", "a");
    if (out) {
        fprintf(out, "{\"git_commit\":\"%s\",\"milestone\":\"M1\",\"task\":\"T1.3\",\"gpu\":\"RTX 4060 Laptop\",%s,\"library\":\"FIDESlib\",\"library_commit\":\"ba79c3c2f66b8c57ad615f3ea0fa6daacea223ad\",\"params\":{\"N\":%u,\"multDepth\":%u,\"scale_bits\":%u,\"security\":\"default_128\"},\"input_shape\":[8],\"metric\":\"dot_product_latency_ms\",\"value\":%.6f,\"std\":%.6f,\"n_runs\":%d,\"max_abs_err\":%.6e,\"notes\":\"dot product via EvalMult+rotate-sum; polynomial degree 2\"}\n",
            "bd2941e454fed0b83149358365a4ea47e56ab150", gpu_clock_temp().c_str(), cc->GetRingDimension(), multDepth, scaleModSize, medDot, stdDot, N, maxErrDot);
        fprintf(out, "{\"git_commit\":\"%s\",\"milestone\":\"M1\",\"task\":\"T1.3\",\"gpu\":\"RTX 4060 Laptop\",%s,\"library\":\"FIDESlib\",\"library_commit\":\"ba79c3c2f66b8c57ad615f3ea0fa6daacea223ad\",\"params\":{\"N\":%u,\"multDepth\":%u,\"scale_bits\":%u,\"security\":\"default_128\"},\"input_shape\":[8],\"metric\":\"polynomial_latency_ms\",\"value\":%.6f,\"std\":%.6f,\"n_runs\":%d,\"max_abs_err\":%.6e,\"notes\":\"p(x)=3x^2+2x+1\"}\n",
            "bd2941e454fed0b83149358365a4ea47e56ab150", gpu_clock_temp().c_str(), cc->GetRingDimension(), multDepth, scaleModSize, medPoly, stdPoly, N, maxErrPoly);
        fclose(out);
    }
    return 0;
}
