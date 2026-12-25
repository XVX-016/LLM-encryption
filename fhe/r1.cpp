// Single-process R1 through R4 validation. Only the selected GPU round is timed.
// The client keeps the secret key. The server retains both V ciphertexts.
#include <sys/socket.h>
#include <sys/wait.h>
#include <omp.h>
#include <cerrno>
#include <array>
#include <filesystem>
#include <sys/resource.h>
#include <malloc.h>
#include <iomanip>
#include <fideslib.hpp>
#include <openfhe.h>
#include <ciphertext-ser.h>
#include <cryptocontext-ser.h>
#include <key/key-ser.h>
#include <scheme/ckksrns/ckksrns-ser.h>
#include <CKKS/Context.cuh>
#include <CKKS/KeySwitchingKey.cuh>

#include <cuda_runtime.h>
#include <cuda_profiler_api.h>
#ifdef TRACE_LAYER
#include <cupti.h>
#include <mutex>
static void CUPTIAPI request_buffer(uint8_t** buf,size_t* size,size_t* count) {
    *size=8<<20; *count=0; *buf=(uint8_t*)std::malloc(*size);
}
static void CUPTIAPI consume_buffer(CUcontext ctx,uint32_t stream,uint8_t* buf,size_t,size_t valid) {
    static std::mutex lock;
    std::lock_guard guard(lock);
    FILE* f=fopen("fhe/build/p4/kernels21.tsv","a");
    if(!f) std::abort();
    CUpti_Activity* record=nullptr;
    while(cuptiActivityGetNextRecord(buf,valid,&record)==CUPTI_SUCCESS) {
        if(record->kind==CUPTI_ACTIVITY_KIND_CONCURRENT_KERNEL) {
            auto k=reinterpret_cast<CUpti_ActivityKernel9*>(record);
            fprintf(f,"%llu\t%s\n",(unsigned long long)(k->end-k->start),k->name);
        }
    }
    size_t dropped=0;
    cuptiActivityGetNumDroppedRecords(ctx,stream,&dropped);
    if(dropped) fprintf(f,"dropped\t%zu\n",dropped);
    fclose(f);
    std::free(buf);
}
#endif
#include <unistd.h>
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <set>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

using namespace fideslib;

static const int ROWS = 32;
static const int IN_DIM = 128;
static const int HEAD_DIM = 64;
static const int RING_DIM_TARGET = 16384;
static const int SLOTS = RING_DIM_TARGET / 2;  // 8192
static const int BLK = 64;                     // slots per block
static const int NBLK = SLOTS / BLK;           // 128
static const int B = 10;
static const int Q = (IN_DIM + B - 1) / B;     // 13
static const int N_RUNS = 20;
static const int BLOCK_SUM_KS[6] = {1, 2, 4, 8, 16, 32};

static double gpu_used_mb() {
    size_t fr = 0, tot = 0;
    if (cudaMemGetInfo(&fr, &tot) != cudaSuccess) return -1.0;
    return (double)(tot - fr) / (1024.0 * 1024.0);
}

static double median_vec(std::vector<double> v) {
    std::sort(v.begin(), v.end());
    size_t n = v.size();
    if (n == 0) return -1.0;
    if (n % 2 == 0) return (v[n / 2 - 1] + v[n / 2]) / 2.0;
    return v[n / 2];
}


using CT = Ciphertext<DCRTPoly>;
using Context = CryptoContext<DCRTPoly>;
using Vec = std::vector<double>;
constexpr double divisor = 8;
// Select a single layer per process. Keep its references and measured rows isolated.
static int layer = 0;
static std::string root = "fhe/build/r1/";
std::string log_path(int round) {
    if (layer == 1) return "results/raw/layer1.jsonl";
    return "results/raw/r"+std::to_string(round)+".jsonl";
}
Vec read(const std::string& path, size_t n) {
    Vec x(n);
    if (!std::ifstream(path+".bin", std::ios::binary).read((char*)x.data(), n*sizeof(double)))
        throw std::runtime_error(path);
    return x;
}
std::string folder(int i, int h) {
    return root + std::to_string(i) + "_" + std::to_string(h) + "/";
}
// Pre-rotated diagonal plaintext for k = q*B + r.
// Unrotated P_k[b*64+l] = W[(b+k) mod 128, b] for b<64, lanes l<32; else 0.
// Giant step absorbed into the plaintext: D' = rot(P_k, -q*B blocks).
static void build_plaintext(const std::vector<double>& W, int k, double divisor, std::vector<double>& buf, int width=HEAD_DIM) {
    buf.assign(SLOTS, 0.0);
    int q = k / B;
    for (int blk = 0; blk < NBLK; blk++) {
        int src = ((blk - q * B) % NBLK + NBLK) % NBLK;
        if (src >= width) continue;
        int c = src;
        int i = (c + k) % IN_DIM;
        double val = W[(size_t)i * width + c] / divisor;
        for (int r = 0; r < ROWS; r++) buf[(size_t)blk * BLK + r] = val;
    }
}


struct Projection {
    std::vector<Plaintext> diag;
    Plaintext bias;
};
struct Output {
    CT q, k, v;
    std::vector<CT> scores;
};
using Weights = std::array<std::array<Projection,3>,2>;
using Round = std::array<Output,2>;

Weights encode(Context cc, int index) {
    Weights weights;
    for (int h : {0,1}) for (int j : {0,1,2}) {
        auto dir = folder(index,h);
        char n = "qkv"[j];
        auto w = read(dir+"w"+n, IN_DIM*HEAD_DIM);
        auto b = read(dir+"b"+n, HEAD_DIM);
        double factor = j == 2 ? 1.0 : divisor;
        auto& proj = weights[h][j];
        Vec buf;
        for (int k=0; k<IN_DIM; ++k) {
            build_plaintext(w,k,factor,buf);
            proj.diag.push_back(cc->MakeCKKSPackedPlaintext(buf));
        }
        buf.assign(SLOTS,0);
        for (int d=0; d<HEAD_DIM; ++d)
            std::fill_n(buf.begin()+d*BLK,ROWS,b[d]/factor);
        proj.bias = cc->MakeCKKSPackedPlaintext(buf,1,1);
    }
    return weights;
}

bool hoist_attention=false;
std::vector<CT> make_baby(Context cc, CT ct_x, int stride=BLK) {
    if (hoist_attention && stride==BLK) {
        std::vector<int32_t> shifts;
        for(int r=1;r<B;++r) shifts.push_back(stride*r);
        auto digits=cc->EvalFastRotationPrecompute(ct_x);
        auto rotated=cc->EvalFastRotation(ct_x,shifts,cc->GetCyclotomicOrder(),digits);
        rotated.insert(rotated.begin(),ct_x);
        return rotated;
    }
    std::vector<Ciphertext<DCRTPoly>> baby(B);
    baby[0] = ct_x;
    for (int r = 1; r < B; r++) baby[r] = cc->EvalRotate(ct_x, stride * r);
    return baby;
}
CT run_proj(Context cc, const std::vector<Ciphertext<DCRTPoly>>& baby,
                    std::vector<Plaintext>& diags, Plaintext& bias, int stride=BLK, bool add_bias=true) {
    Ciphertext<DCRTPoly> y = nullptr;
    for (int q = 0; q < Q; q++) {
        Ciphertext<DCRTPoly> inner = nullptr;
        for (int r = 0; r < B; r++) {
            int k = q * B + r;
            if (k >= IN_DIM) break;
            auto prod = cc->EvalMult(baby[r], diags[k]);
            if (!inner) inner = prod;
            else inner = cc->EvalAdd(inner, prod);
        }
        if (q > 0) inner = cc->EvalRotate(inner, stride * q * B);
        if (!y) y = inner;
        else y = cc->EvalAdd(y, inner);
    }
    auto proj = cc->Rescale(y);
    return add_bias ? cc->EvalAdd(proj, bias) : proj;
}


Round evaluate(Context cc, CT ct_x, Weights& weights) {
    auto baby = make_baby(cc,ct_x);
    Round out;
    for (int h : {0,1}) {
        auto project = [&](Projection& p) { return run_proj(cc,baby,p.diag,p.bias); };
        auto& o = out[h];
        o.q = project(weights[h][0]);
        o.k = project(weights[h][1]);
        o.v = project(weights[h][2]);
        for (int s=1-ROWS; s<ROWS; ++s) {
            auto k = s ? cc->EvalRotate(o.k, s<0 ? SLOTS+s : s) : o.k;
            auto product = cc->EvalMult(o.q,k);
            auto sum = cc->Rescale(product);
            for (int step : BLOCK_SUM_KS) {
                auto rotated = cc->EvalRotate(sum,BLK*step);
                sum = cc->EvalAdd(sum,rotated);
            }
            o.scores.push_back(sum);
        }
    }
    return out;
}

// Exercise the actual binary format in each direction, outside GPU timing.
CT transfer(Context cc, CT src, size_t& bytes) {
    const auto file = "/tmp/cipherlm-r1-"+std::to_string(getpid())+".bin";
    if (!Serial::SerializeToFile(file,src,BINARY)) throw std::runtime_error("serialize");
    bytes += std::filesystem::file_size(file);
    auto copy = std::make_shared<CiphertextImpl<DCRTPoly>>(std::move(cc));
    if (!Serial::DeserializeFromFile(file,copy,BINARY)) throw std::runtime_error("deserialize");
    return copy;
}

double compare(const std::string& dir, char name, const Vec& got) {
    auto ref = read(dir+name+"_ref",got.size());
    double err = 0;
    for (size_t i=0;i<got.size();++i) {
        double delta = std::abs(ref[i]-got[i]);
        if (!std::isfinite(delta)) throw std::runtime_error("nonfinite output");
        err = std::max(err,delta);
    }
    if (!std::ofstream(dir+name+"_got.bin",std::ios::binary).write(
            (const char*)got.data(),got.size()*sizeof(double)))
        throw std::runtime_error("write failed");
    return err;
}

void sync_gpu() {
    auto rc = cudaDeviceSynchronize();
    if (rc != cudaSuccess) throw std::runtime_error(cudaGetErrorString(rc));
}

Projection encode_output(Context cc) {
    Projection wo;
    auto w=read(root+"wo",IN_DIM*IN_DIM);
    auto b=read(root+"bo",IN_DIM);
    Vec lanes;
    for (int k=0;k<IN_DIM;++k) {
        build_plaintext(w,k,divisor,lanes,IN_DIM);
        wo.diag.push_back(cc->MakeCKKSPackedPlaintext(lanes,1,2));
    }
    lanes.assign(SLOTS,0);
    for (int d=0;d<IN_DIM;++d)
        std::fill_n(lanes.begin()+d*BLK,ROWS,b[d]/divisor);
    wo.bias=cc->MakeCKKSPackedPlaintext(lanes,2,2);
    return wo;
}

// Server evaluation. V stays encrypted from the original input through Wo.
struct AttentionOutput { CT context, dense; };
AttentionOutput evaluate_r2(Context cc, CT v0, CT v1, const std::vector<CT>& probs, Projection& wo) {
    auto upper=cc->EvalRotate(v1,SLOTS/2);
    auto v=cc->EvalAdd(v0,upper);
    CT sum;
    for (int s=1-ROWS;s<ROWS;++s) {
        auto aligned=s ? cc->EvalRotate(v,s<0 ? SLOTS+s : s) : v;
        auto term=cc->EvalMult(aligned,probs.at(s+ROWS-1));
        sum=sum ? cc->EvalAdd(sum,term) : term;
    }
    auto baby=make_baby(cc,sum);
    return {sum,run_proj(cc,baby,wo.diag,wo.bias)};
}

// Client harness: probabilities must come from this run's returned score bytes.
template<class Decode>
void validate_r2(Context cc, Round& r1, Projection& wo, int index, PublicKey<DCRTPoly> pk,
                 Decode decode, std::atomic<double>& peak, int mhz, double temp, size_t key_count) {
    auto dir=folder(index,0);
    int id, head, tokens;
    if (!(std::ifstream(dir+"case.txt")>>id>>head>>tokens) || id!=index || head!=0 || tokens<=0)
        throw std::runtime_error("invalid SST-2 case");
    int valid=std::min(tokens,ROWS);
    size_t score_bytes=0, upload=0, download=0;
    Vec p(2*ROWS*ROWS);
    for (int h : {0,1}) {
        auto& retained=r1[h];
        for (int s=1-ROWS;s<ROWS;++s) {
            auto values=decode(transfer(cc,retained.scores.at(s+ROWS-1),score_bytes));
            for (int r=0;r<ROWS;++r) if (r+s>=0 && r+s<ROWS)
                p[(h*ROWS+r)*ROWS+r+s]=values.at(r)*divisor*divisor/std::sqrt(HEAD_DIM);
        }
        for (int r=0;r<ROWS;++r) {
            auto row=p.begin()+(h*ROWS+r)*ROWS;
            double mx=*std::max_element(row,row+valid), total=0;
            for (int j=0;j<valid;++j) total+=(row[j]=std::exp(row[j]-mx));
            for (int j=0;j<ROWS;++j) row[j]=j<valid ? row[j]/total : 0;
        }
        retained.scores.clear();
        retained.q.reset();
        retained.k.reset();
    }
    double ep=compare(dir,'p',p);
    std::vector<CT> probs;
    for (int s=1-ROWS;s<ROWS;++s) {
        Vec lanes(SLOTS);
        for (int d=0;d<IN_DIM;++d) for (int r=0;r<ROWS;++r)
            if (r+s>=0 && r+s<ROWS)
                lanes[d*BLK+r]=p[((d/HEAD_DIM)*ROWS+r)*ROWS+r+s];
        auto pt=cc->MakeCKKSPackedPlaintext(lanes);
        auto encrypted=cc->Encrypt(pk,pt);
        auto received=transfer(cc,encrypted,upload);
        cc->LoadCiphertext(received);
        probs.push_back(received);
    }
    auto level=r1[0].v->GetLevel();
    if (level!=1 || r1[1].v->GetLevel()!=level) throw std::runtime_error("unexpected V level");
    AttentionOutput out;
    Vec times;
    for (int run=-3;run<N_RUNS;++run) {
        out={};
        sync_gpu();
        auto start=std::chrono::steady_clock::now();
        out=evaluate_r2(cc,r1[0].v,r1[1].v,probs,wo);
        sync_gpu();
        double ms=std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-start).count();
        if (run>=0) times.push_back(ms);
    }
    auto unpack=[&](CT ct,double factor) {
        auto lanes=decode(ct);
        Vec got(ROWS*IN_DIM);
        for (int r=0;r<ROWS;++r) for(int d=0;d<IN_DIM;++d)
            got[r*IN_DIM+d]=lanes.at(d*BLK+r)*factor;
        return got;
    };
    auto context_level=out.context->GetLevel(), dense_level=out.dense->GetLevel();
    double ey=compare(dir,'y',unpack(transfer(cc,out.dense,download),divisor));
    // Local correctness oracle only. Context is never sent in the R2 response.
    double ea=compare(dir,'a',unpack(out.context,1));
    bool ok=std::max({ep,ea,ey})<1e-3;
    std::cout<<"R2 errors P context dense "<<ep<<" "<<ea<<" "<<ey<<std::endl;
    struct rusage usage{};
    getrusage(RUSAGE_SELF,&usage);
    std::ofstream log(log_path(2),std::ios::app);
    log<<std::setprecision(17)<<"{\"task\":\"P3.2\",\"model\":\"prajjwal1/bert-tiny\",\"layer\":"<<layer<<","
        <<"\"gpu\":\"RTX 4060 Laptop\",\"gpu_clock_mhz\":"<<mhz<<",\"gpu_temp_c\":"<<temp
        <<",\"index\":"<<index<<",\"security\":\"HEStd_128_classic\",\"dnum\":2,\"scale_bits\":59"
        <<",\"ring_dim\":"<<cc->GetRingDimension()<<",\"r2_depth\":2,\"chain_depth\":3"
        <<",\"v_level\":"<<level<<",\"context_level\":"<<context_level<<",\"dense_level\":"<<dense_level
        <<",\"layout_rotations\":1,\"layout_levels\":0,\"row_rotations\":"<<probs.size()-1
        <<",\"rotations\":"<<probs.size()+B-1+Q-1<<",\"relinearizations\":"<<probs.size()
        <<",\"joint_rotation_keys\":"<<key_count<<",\"r1_score_bytes\":"<<score_bytes
        <<",\"upload_bytes\":"<<upload<<",\"download_bytes\":"<<download
        <<",\"gpu_peak_mib\":"<<peak.load()<<",\"rss_peak_mib\":"<<usage.ru_maxrss/1024.0
        <<",\"runs\":"<<times.size()<<",\"warmups\":3,\"median_ms\":"<<median_vec(times)
        <<",\"errors_pay\":["<<ep<<","<<ea<<","<<ey<<"],\"ok\":"<<std::boolalpha<<ok<<"}"<<std::endl;
    if (!log || !ok) throw std::runtime_error("R2 log or correctness failure");
}

constexpr int FFN=512;

// Pre-rotate each output tile's diagonals to absorb the giant steps.
// There are no guard lanes in this round. X repeats every 128 blocks.
std::vector<Projection> encode_up(Context cc, int width) {
    auto w=read(root+"up_w",IN_DIM*FFN);
    auto b=read(root+"up_b",FFN);
    std::vector<Projection> tiles(FFN/width);
    Vec buf(width*ROWS);
    for (int tile=0;tile<FFN/width;++tile) {
        auto& proj=tiles[tile];
        for (int k=0;k<IN_DIM;++k) {
            int giant=(k/B)*B;
            for (int block=0;block<width;++block) {
                int c=tile*width+(block+width-giant)%width;
                double val=w[((c+k)%IN_DIM)*FFN+c]/divisor;
                std::fill_n(buf.begin()+block*ROWS,ROWS,val);
            }
            proj.diag.push_back(cc->MakeCKKSPackedPlaintext(buf));
        }
        for (int block=0;block<width;++block)
            std::fill_n(buf.begin()+block*ROWS,ROWS,b[tile*width+block]/divisor);
        proj.bias=cc->MakeCKKSPackedPlaintext(buf,2,0);
    }
    return tiles;
}

std::vector<CT> evaluate_r3(Context cc, CT x, std::vector<Projection>& tiles) {
    auto baby=make_baby(cc,x,ROWS);
    std::vector<CT> result;
    for (auto& tile:tiles)
        result.push_back(run_proj(cc,baby,tile.diag,tile.bias,ROWS));
    return result;
}

double check_ffn(const std::string& dir, const std::string& name, int width, const Vec& got, bool contraction=false) {
    auto ref=read(dir+name+(contraction ? std::to_string(width) : "")+"_ref",got.size());
    double err=0;
    for (size_t j=0;j<got.size();++j) {
        auto delta=std::abs(got[j]-ref[j]);
        if (!std::isfinite(delta)) throw std::runtime_error("nonfinite FFN output");
        err=std::max(err,delta);
    }
    if (!std::ofstream(dir+name+std::to_string(width)+".bin",std::ios::binary)
          .write(reinterpret_cast<const char*>(got.data()),got.size()*sizeof(double)))
        throw std::runtime_error("write FFN output");
    return err;
}

template<class Decode>
void validate_r3(Context cc, std::vector<Projection>& tiles, int width, int index,
                 PublicKey<DCRTPoly> pk, Decode decode, std::atomic<double>& peak,
                 int mhz, double temp, size_t key_count) {
    auto dir=folder(index,0);
    auto x=read(dir+"ln1",ROWS*IN_DIM);
    Vec packed(ROWS*width);
    for (int c=0;c<width;++c) for (int r=0;r<ROWS;++r)
        packed[c*ROWS+r]=x[r*IN_DIM+c%IN_DIM];
    auto pt=cc->MakeCKKSPackedPlaintext(packed);
    size_t upload=0,download=0;
    auto encrypted=cc->Encrypt(pk,pt);
    auto input=transfer(cc,encrypted,upload);
    cc->LoadCiphertext(input);
    std::vector<CT> outputs;
    using Clock=std::chrono::steady_clock;
    using Millis=std::chrono::duration<double,std::milli>;
    Vec times;
    for (int run=-3;run<N_RUNS;++run) {
        outputs.clear();
        sync_gpu();
        auto start=Clock::now();
        outputs=evaluate_r3(cc,input,tiles);
        sync_gpu();
        if (run>=0) times.push_back(Millis(Clock::now()-start).count());
    }
    Vec z(ROWS*FFN), y(ROWS*FFN);
    for (int t=0;t<FFN/width;++t) {
        auto lanes=decode(transfer(cc,outputs.at(t),download));
        for(int c=0;c<width;++c) for(int r=0;r<ROWS;++r)
            z[r*FFN+t*width+c]=lanes.at(c*ROWS+r)*divisor;
    }
    // Client-only exact GELU, after restoring original units and output order.
    auto start=Clock::now();
    for(size_t j=0;j<z.size();++j)
        y[j]=0.5*z[j]*(1.0+std::erf(z[j]/std::sqrt(2.0)));
    double gelu_ms=Millis(Clock::now()-start).count();
    double ez=check_ffn(dir,"up",width,z);
    double ey=check_ffn(dir,"gelu",width,y);
    bool ok=std::max(ez,ey)<1e-3;
    struct rusage usage{};
    getrusage(RUSAGE_SELF,&usage);
    std::ofstream log(log_path(3),std::ios::app);
    log<<std::setprecision(17)<<"{\"task\":\"P3.3\",\"model\":\"prajjwal1/bert-tiny\",\"layer\":"<<layer<<","
        <<"\"gpu\":\"RTX 4060 Laptop\",\"gpu_clock_mhz\":"<<mhz<<",\"gpu_temp_c\":"<<temp
        <<",\"index\":"<<index<<",\"security\":\"HEStd_128_classic\",\"dnum\":1,\"scale_bits\":59"
        <<",\"width\":"<<width<<",\"ring_dim\":"<<cc->GetRingDimension()<<",\"depth_used\":1"
        <<",\"output_ciphertexts\":"<<outputs.size()<<",\"weight_divisor\":"<<divisor
        <<",\"layout_rotations\":0,\"layout_levels\":0,\"rotations\":"<<B-1+tiles.size()*(Q-1)
        <<",\"rotation_keys\":"<<key_count<<",\"relinearizations\":0,\"pt_mults\":"<<IN_DIM*tiles.size()
        <<",\"upload_bytes\":"<<upload<<",\"download_bytes\":"<<download
        <<",\"gpu_peak_mib\":"<<peak.load()<<",\"rss_peak_mib\":"<<usage.ru_maxrss/1024.0
        <<",\"warmups\":3,\"runs\":"<<times.size()<<",\"median_ms\":"<<median_vec(times)
        <<",\"gelu_ms\":"<<gelu_ms<<",\"up_error\":"<<ez<<",\"gelu_error\":"<<ey
        <<",\"ok\":"<<std::boolalpha<<ok<<"}"<<std::endl;
    std::cout<<"R3 "<<width<<" median "<<median_vec(times)<<" errors "<<ez<<" "<<ey<<std::endl;
    if (!log || !ok) throw std::runtime_error("R3 log or correctness failure");
}

// Each group of 128 blocks produces a partial contraction. A cyclic reduction
// combines the groups after summing tiles. Add the learned bias exactly once.
std::vector<Projection> encode_down(Context cc, int width) {
    auto w=read(root+"down_w",FFN*IN_DIM);
    auto b=read(root+"down_b",IN_DIM);
    std::vector<Projection> tiles(FFN/width);
    Vec buf(width*ROWS);
    for (int tile=0;tile<FFN/width;++tile) {
        for (int k=0;k<IN_DIM;++k) {
            int giant=(k/B)*B;
            for (int block=0;block<width;++block) {
                int j=(block+width-giant)%width;
                int src=tile*width+(j+k)%width;
                double val=w[src*IN_DIM+j%IN_DIM]/divisor;
                std::fill_n(buf.begin()+block*ROWS,ROWS,val);
            }
            tiles[tile].diag.push_back(cc->MakeCKKSPackedPlaintext(buf));
        }
    }
    for (int j=0;j<width;++j)
        std::fill_n(buf.begin()+j*ROWS,ROWS,b[j%IN_DIM]/divisor);
    tiles.front().bias=cc->MakeCKKSPackedPlaintext(buf,2,0);
    return tiles;
}

CT evaluate_r4(Context cc, const std::vector<CT>& inputs, std::vector<Projection>& tiles, int width) {
    CT sum;
    for (size_t t=0;t<tiles.size();++t) {
        auto baby=make_baby(cc,inputs.at(t),ROWS);
        auto part=run_proj(cc,baby,tiles[t].diag,tiles[t].bias,ROWS,false);
        sum=sum ? cc->EvalAdd(sum,part) : part;
    }
    for (int step=IN_DIM;step<width;step*=2) {
        auto shifted=cc->EvalRotate(sum,step*ROWS);
        sum=cc->EvalAdd(sum,shifted);
    }
    return cc->EvalAdd(sum,tiles.front().bias);
}

template<class Decode>
void validate_r4(Context cc, std::vector<Projection>& tiles, int width, int index,
                 PublicKey<DCRTPoly> pk, Decode decode, std::atomic<double>& peak,
                 int mhz, double temp, size_t key_count) {
    auto dir=folder(index,0);
    auto x=read(dir+"gelu"+std::to_string(width),ROWS*FFN);
    auto residual=read(dir+"ln1",ROWS*IN_DIM);
    auto gamma=read(root+"down_gamma",IN_DIM);
    auto beta=read(root+"down_beta",IN_DIM);
    double eps=read(root+"down_eps",1).at(0);
    size_t upload=0,download=0;
    std::vector<CT> inputs;
    for (int t=0;t<FFN/width;++t) {
        Vec packed(ROWS*width);
        for (int c=0;c<width;++c) for (int r=0;r<ROWS;++r)
            packed[c*ROWS+r]=x[r*FFN+t*width+c];
        auto pt=cc->MakeCKKSPackedPlaintext(packed);
        auto encrypted=cc->Encrypt(pk,pt);
        auto input=transfer(cc,encrypted,upload);
        cc->LoadCiphertext(input);
        inputs.push_back(input);
    }
    using Clock=std::chrono::steady_clock;
    using Millis=std::chrono::duration<double,std::milli>;
    CT output;
    Vec times;
    for (int run=-3;run<N_RUNS;++run) {
        output.reset();
        sync_gpu();
        auto start=Clock::now();
        output=evaluate_r4(cc,inputs,tiles,width);
        sync_gpu();
        if (run>=0) times.push_back(Millis(Clock::now()-start).count());
    }
    auto lanes=decode(transfer(cc,output,download));
    Vec z(ROWS*IN_DIM), y(ROWS*IN_DIM);
    for (int r=0;r<ROWS;++r) for (int c=0;c<IN_DIM;++c)
        z[r*IN_DIM+c]=lanes.at(c*ROWS+r)*divisor;

    // Client keeps the attention sublayer output locally for the skip connection.
    auto start=Clock::now();
    for (int r=0;r<ROWS;++r) {
        int base=r*IN_DIM;
        double mean=0, variance=0;
        for (int c=0;c<IN_DIM;++c) {
            int i=base+c;
            y[i]=z[i]+residual[i];
            mean+=y[i];
        }
        mean/=IN_DIM;
        for (int c=0;c<IN_DIM;++c) {
            double centered=y[base+c]-mean;
            variance+=centered*centered;
        }
        double inv=1.0/std::sqrt(variance/IN_DIM+eps);
        for (int c=0;c<IN_DIM;++c)
            y[base+c]=(y[base+c]-mean)*inv*gamma[c]+beta[c];
    }
    double client_ms=Millis(Clock::now()-start).count();
    double ez=check_ffn(dir,"down",width,z,true);
    double ey=check_ffn(dir,"ln2",width,y,true);
    auto ref=read(dir+"layer"+std::to_string(width)+"_ref",y.size());
    double layer_error=0;
    for (size_t i=0;i<y.size();++i) {
        if (!std::isfinite(ref[i])) throw std::runtime_error("invalid layer reference");
        layer_error=std::max(layer_error,std::abs(y[i]-ref[i]));
    }
    bool ok=std::max({ez,ey,layer_error})<1e-3;
    struct rusage usage{};
    getrusage(RUSAGE_SELF,&usage);
    int folds=0;
    for (int step=IN_DIM;step<width;step*=2) ++folds;
    std::ofstream log(log_path(4),std::ios::app);
    log<<std::setprecision(17)<<"{\"task\":\"P3.4\",\"model\":\"prajjwal1/bert-tiny\",\"layer\":"<<layer<<","
        <<"\"gpu\":\"RTX 4060 Laptop\",\"gpu_clock_mhz\":"<<mhz<<",\"gpu_temp_c\":"<<temp
        <<",\"index\":"<<index<<",\"security\":\"HEStd_128_classic\",\"dnum\":1,\"scale_bits\":59"
        <<",\"width\":"<<width<<",\"ring_dim\":"<<cc->GetRingDimension()<<",\"depth_used\":1"
        <<",\"input_ciphertexts\":"<<inputs.size()<<",\"output_ciphertexts\":1,\"weight_divisor\":"<<divisor
        <<",\"layout_rotations\":0,\"layout_levels\":0,\"reduction_rotations\":"<<folds
        <<",\"rotations\":"<<tiles.size()*(B+Q-2)+folds<<",\"rotation_keys\":"<<key_count
        <<",\"relinearizations\":0,\"pt_mults\":"<<IN_DIM*tiles.size()
        <<",\"upload_bytes\":"<<upload<<",\"download_bytes\":"<<download
        <<",\"gpu_peak_mib\":"<<peak.load()<<",\"rss_peak_mib\":"<<usage.ru_maxrss/1024.0
        <<",\"warmups\":3,\"runs\":"<<times.size()<<",\"median_ms\":"<<median_vec(times)
        <<",\"residual_ln_ms\":"<<client_ms<<",\"down_error\":"<<ez<<",\"ln2_error\":"<<ey
        <<",\"layer_error\":"<<layer_error<<",\"ok\":"<<std::boolalpha<<ok<<"}"<<std::endl;
    std::cout<<"R4 "<<width<<" median "<<median_vec(times)<<" errors "<<ez<<" "<<ey<<" "<<layer_error<<std::endl;
    if (!log || !ok) throw std::runtime_error("R4 log or correctness failure");
}


// Integrated P4.1 mode. fork() happens before key generation or CUDA startup.
// The fixed request sequence carries no token IDs, masks or activation sizes.
namespace pipeline {
using Clock = std::chrono::steady_clock;
using Batch = std::vector<CT>;
constexpr int WIDTH = SLOTS / ROWS;
const std::string base="fhe/build/p4/";
const std::string client_dir=base+"client/";
double elapsed(Clock::time_point start) {
    return std::chrono::duration<double,std::milli>(Clock::now()-start).count();
}
void require(bool ok, const char* what) {
    if (!ok) throw std::runtime_error(what);
}
void save(const std::string& path, const Vec& v) {
    std::ofstream f(path+".bin",std::ios::binary);
    f.write(reinterpret_cast<const char*>(v.data()),v.size()*sizeof(double));
    require(f.good(),"client output");
}

// Files contain only FIDESlib binary objects. A Unix socket signals readiness
// after a complete batch and returns the server's compute time.
using WireCT=lbcrypto::Ciphertext<lbcrypto::DCRTPoly>;
bool direct_client=false;
bool monitor=false, expand=false, trace_phases=false;
double current_rss() {
    long pages=0,rss=0;
    if(!(std::ifstream("/proc/self/statm")>>pages>>rss)) return -1;
    return rss*sysconf(_SC_PAGESIZE)/1048576.;
}
double pool_usage(cudaMemPoolAttr attr) {
    cudaMemPool_t pool{};
    uint64_t value=0;
    if(cudaDeviceGetDefaultMemPool(&pool,0)!=cudaSuccess ||
       cudaMemPoolGetAttribute(pool,attr,&value)!=cudaSuccess) return -1;
    return value/1048576.;
}
struct Wire {
    std::string dir;
    int fd;
    void signal(double value) const {
        require(::send(fd,&value,sizeof value,MSG_NOSIGNAL)==sizeof value,"IPC send");
    }
    double wait() const {
        double value;
        require(::recv(fd,&value,sizeof value,MSG_WAITALL)==sizeof value,"IPC peer closed");
        return value;
    }
    size_t write_ct(int i, const CT& ct, double* timer=nullptr) const {
        auto file=dir+std::to_string(i)+".ct";
        auto tick=Clock::now();
        if (direct_client) {
            ct->EnsureUpToDateCPUCopy();
            auto& native=std::any_cast<const WireCT&>(ct->cpu);
            require(lbcrypto::Serial::SerializeToFile(file,native,lbcrypto::SerType::BINARY),"direct write");
        } else require(Serial::SerializeToFile(file,ct,BINARY),"serialize ciphertext");
        if (timer) *timer+=elapsed(tick);
        return std::filesystem::file_size(file);
    }
    CT read_ct(Context cc,int i,size_t& bytes,double* timer=nullptr) const {
        auto file=dir+std::to_string(i)+".ct";
        bytes+=std::filesystem::file_size(file);
        auto ct=std::make_shared<CiphertextImpl<DCRTPoly>>(std::move(cc));
        auto tick=Clock::now();
        if (direct_client) {
            WireCT native;
            require(lbcrypto::Serial::DeserializeFromFile(file,native,lbcrypto::SerType::BINARY),"direct read");
            // Same host-only state as api/Serialize.cpp. Newly constructed CT.
            ct->cpu=native;
            ct->original_level=ct->parent_context->multiplicative_depth-native->GetLevel();
        } else require(Serial::DeserializeFromFile(file,ct,BINARY),"deserialize ciphertext");
        if (timer) *timer+=elapsed(tick);
        return ct;
    }
};

// Public transport settings selected before fork. Independent baselines
// preserve the original ciphertext graph and context.
bool compact=false, packed=false, fold=false;
bool capture=false;

// Each pair keeps head 0 at [0,32) and head 1 at the end.
// Discard partial feature sums before rotating complete blocks together.
CT fold_scores(Context cc,Batch& scores,Plaintext& mask) {
    for(auto& pair:scores) pair=cc->EvalMult(pair,mask);
    for(size_t stride=1;stride<scores.size();stride*=2)
        for(size_t d=0;d+stride<scores.size();d+=2*stride)
            scores[d]=cc->EvalAdd(scores[d],cc->EvalRotate(scores[d+stride],BLK*stride));
    return scores.front();
}
unsigned target_limbs=2;

size_t limbs(const CT& ct) {
    const auto& parts=ct->GetElements();
    require(parts.size()==2,"expected relinearized ciphertext");
    return parts.front().GetNumOfElements();
}

CT for_download(Context cc, const CT& src) {
    if (!compact) return src;
    // FIDESlib's SerializeToFile uses the same OpenFHE CPU representation.
    src->EnsureUpToDateCPUCopy();
    using Native = lbcrypto::Ciphertext<lbcrypto::DCRTPoly>;
    auto& native=std::any_cast<Native&>(src->cpu);
    if (native->GetElements().front().GetNumOfElements()<=target_limbs) return src;
    auto wire=std::make_shared<CiphertextImpl<DCRTPoly>>(std::move(cc));
    wire->cpu=native->GetCryptoContext()->Compress(native,target_limbs,1);
    return wire;
}

struct Model {
    Weights qkv;
    Projection wo;
    std::vector<Projection> up,down;
};

double peak_rss_mib() {
    struct rusage u{};
    require(getrusage(RUSAGE_SELF,&u)==0,"getrusage");
    return u.ru_maxrss/1024.0;
}

void server(const Wire& wire, int count, bool single) {
    // One host worker for the long-lived GPU execution path. The CPU client
    // keeps its original parallelism. CUDA kernels still use the full GPU.
    if (single) omp_set_num_threads(1);
    wire.wait();
    std::atomic<double> peak{0},reserved_at_peak{0},used_at_peak{0};
    std::atomic<int> phase{-2}; // startup -2, waiting -1, otherwise example*8 + layer*4 + round-1
    std::ofstream samples;
    if(trace_phases) {
        samples.open("results/raw/p24.csv");
        require(samples.good(),"phase sample file");
        samples<<"unix_us,phase,device_mib,reserved_mib,used_mib\n";
    }
    std::jthread sampler([&](std::stop_token stop) {
        while (!stop.stop_requested()) {
            const int p=phase.load();
            const double device=gpu_used_mb();
            if(trace_phases) {
                auto now=std::chrono::system_clock::now().time_since_epoch();
                samples<<std::chrono::duration_cast<std::chrono::microseconds>(now).count()
                       <<','<<p<<','<<device<<','<<pool_usage(cudaMemPoolAttrReservedMemCurrent)
                       <<','<<pool_usage(cudaMemPoolAttrUsedMemCurrent)<<'\n';
            }
            if(device>peak.load()) {
                if(monitor) {
                    reserved_at_peak.store(pool_usage(cudaMemPoolAttrReservedMemCurrent));
                    used_at_peak.store(pool_usage(cudaMemPoolAttrUsedMemCurrent));
                }
                peak.store(device);
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(2));
        }
    });
    Context cc;
    PublicKey<DCRTPoly> pk;
    require(Serial::DeserializeFromFile(wire.dir+"context",cc,BINARY),"context import");
    require(Serial::DeserializeFromFile(wire.dir+"public",pk,BINARY),"public key import");
    std::ifstream mult(wire.dir+"mult",std::ios::binary), rot(wire.dir+"rot",std::ios::binary);
    require(cc->DeserializeEvalMultKey(mult,BINARY),"mult key import");
    require(cc->DeserializeEvalAutomorphismKey(rot,BINARY),"rotation key import");
    cc->SetDevices({0});
    cc->LoadContext(pk);
    Plaintext mask, select;
    if(expand) {
        Vec lanes(SLOTS);
        for(int b:{63,127}) std::fill_n(lanes.begin()+b*BLK,ROWS,1.);
        select=cc->MakeCKKSPackedPlaintext(lanes);
    }
    if (fold) {
        Vec lanes(SLOTS);
        std::fill_n(lanes.begin(),ROWS,1.);
        std::fill_n(lanes.end()-ROWS,ROWS,1.);
        mask=cc->MakeCKKSPackedPlaintext(lanes,1,2);
    }
    std::array<Model,2> model;
    for (int h : {0,1}) {
        root=base+"public/"+std::to_string(h)+"/";
        model[h]={encode(cc,0),encode_output(cc),encode_up(cc,WIDTH),encode_down(cc,WIDTH)};
    }
    sync_gpu();
    wire.signal(0);
    const int sizes[]={1,expand?1:2*ROWS-1,1,FFN/WIDTH};
    phase=-1;
    for (int example=0;example<count;++example) for (auto& m:model) {
        std::array<CT,2> v;
        for(int r=0;r<4;++r) {
            wire.wait();
            phase=example*8+(&m==&model.front()?0:4)+r;
            bool profile=example==0 && &m==&model.front() && std::getenv("CIPHERLM_PROFILE");
#ifdef TRACE_LAYER
            if(profile && r==0 && cuptiActivityEnable(CUPTI_ACTIVITY_KIND_CONCURRENT_KERNEL)!=CUPTI_SUCCESS)
                throw std::runtime_error("CUPTI unavailable");
#else
            if(profile && r==0) cudaProfilerStart();
#endif
            Batch in,out;
            size_t bytes=0;
            for(int i=0;i<sizes[r];++i) {
                auto ct=wire.read_ct(cc,i,bytes);
                cc->LoadCiphertext(ct);
                in.push_back(ct);
            }
            sync_gpu();
            auto start=Clock::now();
            if (r==0) {
                auto heads=evaluate(cc,in.front(),m.qkv);
                for(int j : {0,1}) {
                    v[j]=heads[j].v;
                    if (!packed)
                        out.insert(out.end(),heads[j].scores.begin(),heads[j].scores.end());
                }
                if (packed) {
                    // Q is zero on lanes 32..63 in every block. A positive
                    // rotation puts head one's block zero at the end.
                    for (size_t d=0;d<heads[0].scores.size();++d)
                        out.push_back(cc->EvalAdd(heads[0].scores[d],cc->EvalRotate(heads[1].scores[d],ROWS)));
                }
                if(fold) out={fold_scores(cc,out,mask)};
            } else if(r==1) {
                if(expand) {
                    auto x=in.front();
                    in.clear();
                    for(int d=0;d<2*ROWS-1;++d) {
                        x=cc->EvalRotate(x,BLK);
                        auto z=cc->EvalMult(x,select);
                        for(int step:BLOCK_SUM_KS)
                            z=cc->EvalAdd(z,cc->EvalRotate(z,BLK*step));
                        in.push_back(z);
                    }
                }
                out.push_back(evaluate_r2(cc,v[0],v[1],in,m.wo).dense);
                v={};
            } else if(r==2) {
                out=evaluate_r3(cc,in.front(),m.up);
            } else {
                out.push_back(evaluate_r4(cc,in,m.down,WIDTH));
            }
            sync_gpu();
            double ms=elapsed(start);
            auto send=Clock::now();
            for(size_t i=0;i<out.size();++i) wire.write_ct(i,for_download(cc,out[i]));
            double serialize_ms=elapsed(send);
            // Finish all device work from serialization before releasing
            // this batch and allowing the client to reuse the wire files.
            if (single) sync_gpu();
#ifdef TRACE_LAYER
            if(profile && r==3) {
                cuptiActivityDisable(CUPTI_ACTIVITY_KIND_CONCURRENT_KERNEL);
                cuptiActivityFlushAll(0);
            }
#else
            if(profile && r==3) cudaProfilerStop();
#endif
            phase=-1;
            wire.signal(ms);
            // Local profiling metadata is separate from serialized tensor payloads.
            wire.signal(peak.load());
            wire.signal(peak_rss_mib());
            wire.signal(serialize_ms);
            if(monitor && r==3 && &m==&model.back()) {
                in.clear();
                out.clear();
                sync_gpu();
                wire.signal(gpu_used_mb());
                wire.signal(current_rss());
                wire.signal(pool_usage(cudaMemPoolAttrUsedMemCurrent));
                wire.signal(pool_usage(cudaMemPoolAttrReservedMemCurrent));
                wire.signal(cc->device_ciphertexts.size());
                wire.signal(cc->device_plaintexts.size());
                auto heap=mallinfo2();
                wire.signal(heap.uordblks/1048576.);
                wire.signal(heap.fordblks/1048576.);
                wire.signal(pool_usage(cudaMemPoolAttrUsedMemHigh));
                wire.signal(pool_usage(cudaMemPoolAttrReservedMemHigh));
                wire.signal(reserved_at_peak.load());
                wire.signal(used_at_peak.load());
                wire.signal(peak.load());
            }
        }
    }
}

Context cpu_context() {
    CCParams<CryptoContextCKKSRNS> p;
    p.SetSecurityLevel(HEStd_128_classic);
    p.SetMultiplicativeDepth(3);
    p.SetNumLargeDigits(2);
    p.SetScalingModSize(59);
    p.SetFirstModSize(60);
    p.SetScalingTechnique(FLEXIBLEAUTO);
    p.SetKeySwitchTechnique(HYBRID);
    p.SetSecretKeyDist(UNIFORM_TERNARY);
    p.SetBatchSize(SLOTS);
    p.SetDevices({});
    Context cc=GenCryptoContext(p);
    cc->Enable(PKE);
    cc->Enable(KEYSWITCH);
    cc->Enable(LEVELEDSHE);
    require(cc->GetRingDimension()==RING_DIM_TARGET,"unexpected ring");
    return cc;
}

size_t publish(const Wire& wire, Context cc, const KeyPair<DCRTPoly>& keys) {
    std::set<int32_t> steps{SLOTS/2};
    for (int stride : {BLK,ROWS}) {
        for(int r=1;r<B;++r) steps.insert(stride*r);
        for(int q=1;q<Q;++q) steps.insert(stride*B*q);
    }
    for(int k:BLOCK_SUM_KS) steps.insert(BLK*k);
    for(int s=1;s<ROWS;++s) {
        steps.insert(s);
        steps.insert(SLOTS-s);
    }
    cc->EvalMultKeyGen(keys.secretKey);
    cc->EvalRotateKeyGen(keys.secretKey,std::vector<int32_t>(steps.begin(),steps.end()));
    require(Serial::SerializeToFile(wire.dir+"context",cc,BINARY),"context export");
    require(Serial::SerializeToFile(wire.dir+"public",keys.publicKey,BINARY),"public key export");
    {
        std::ofstream mult(wire.dir+"mult",std::ios::binary),rot(wire.dir+"rot",std::ios::binary);
        require(cc->SerializeEvalMultKey(mult,BINARY),"mult key export");
        require(cc->SerializeEvalAutomorphismKey(rot,BINARY),"rotation key export");
    }
    size_t bytes=0;
    for(auto name:{"context","context.dev","public","rot","mult"})
        bytes+=std::filesystem::file_size(wire.dir+name);
    wire.signal(0);
    wire.wait();
    return bytes;
}

using PlainBatch=std::vector<Vec>;
struct Client {
    Wire wire;
    Context cc=cpu_context();
    KeyPair<DCRTPoly> keys=cc->KeyGen();
    std::ofstream log{base+"metrics.jsonl"};
    double plain_ms[2][4]{};
    std::array<double,13> mem{};
    PlainBatch exchange(int layer, int r, const PlainBatch& inputs, int responses) {
        double encrypt_ms=0,decrypt_ms=0,encode_wire=0,decode_wire=0;
        size_t up_limbs=0,down_limbs=0;
        auto start=Clock::now();
        size_t upload=0,download=0;
        for(size_t i=0;i<inputs.size();++i) {
            require(inputs[i].size()==SLOTS,"wrong input shape");
            auto tick=Clock::now();
            auto pt=cc->MakeCKKSPackedPlaintext(inputs[i]);
            auto ct=cc->Encrypt(keys.publicKey,pt);
            encrypt_ms+=elapsed(tick);
            size_t n=limbs(ct);
            require(i==0 || up_limbs==n,"mixed input levels");
            up_limbs=n;
            upload+=wire.write_ct(i,ct,&encode_wire);
        }
        double send_ms=elapsed(start);
        wire.signal(0);
        double gpu;
        try {
            gpu=wire.wait();
        } catch (...) {
            std::cerr<<"Waiting for layer "<<layer<<" round "<<r<<std::endl;
            throw;
        }
        double peak=wire.wait(), server_rss=wire.wait(), serialize_ms=wire.wait();
        if(monitor && layer==1 && r==4) for(auto& value:mem) value=wire.wait();
        start=Clock::now();
        PlainBatch result;
        for(int i=0;i<responses;++i) {
            CT ct=wire.read_ct(cc,i,download,&decode_wire);
            size_t n=limbs(ct);
            require(i==0 || down_limbs==n,"mixed response levels");
            down_limbs=n;
            auto tick=Clock::now();
            Plaintext pt;
            cc->Decrypt(keys.secretKey,ct,&pt);
            pt->SetLength(SLOTS);
            result.push_back(pt->GetRealPackedValue());
            decrypt_ms+=elapsed(tick);
            require(result.back().size()>=SLOTS,"short ciphertext decode");
        }
        double receive_ms=elapsed(start);
        if(layer || r!=1) log<<",";
        log<<"{\"layer\":"<<layer<<",\"round\":"<<r<<",\"upload\":"<<upload
           <<",\"download\":"<<download<<",\"gpu_ms\":"<<gpu
           <<",\"serialize_ms\":"<<encode_wire<<",\"deserialize_ms\":"<<decode_wire
           <<",\"up_ct\":"<<inputs.size()<<",\"down_ct\":"<<responses
           <<",\"up_limbs\":"<<up_limbs<<",\"down_limbs\":"<<down_limbs
           <<",\"server_write_ms\":"<<serialize_ms
           <<",\"encrypt_ms\":"<<encrypt_ms<<",\"decrypt_ms\":"<<decrypt_ms
           <<",\"gpu_peak_mib\":"<<peak<<",\"server_rss_peak_mib\":"<<server_rss
           <<",\"encrypt_and_write_ms\":"<<send_ms<<",\"read_and_decrypt_ms\":"<<receive_ms<<"}";
        return result;
    }
    Vec encoder(Vec x,int h,int valid,const std::string& prefix) {
        auto start=Clock::now();
        const int diagonals=2*ROWS-1;
        Vec lanes(SLOTS);
        for(int c=0;c<IN_DIM;++c) for(int r=0;r<ROWS;++r)
            lanes[c*BLK+r]=x[r*IN_DIM+c];
        double packing=elapsed(start);
        auto scores=exchange(h,1,{lanes},fold ? 1 : (packed?1:2)*diagonals);
        if(capture) save(prefix+"scores",scores.front());
        start=Clock::now();
        PlainBatch probs(expand?1:diagonals,Vec(SLOTS));
        for(int head:{0,1}) for(int r=0;r<ROWS;++r) {
            Vec row(valid);
            for(int j=0;j<valid;++j) {
                int d=j-r+ROWS-1;
                int lane=(r+SLOTS-(packed?head*ROWS:0)-(fold?d*BLK:0))%SLOTS;
                row[j]=scores[fold?0:(packed?0:head*diagonals)+d][lane]*divisor*divisor/std::sqrt(HEAD_DIM);
            }
            double mx=*std::max_element(row.begin(),row.end());
            double total=0;
            for(auto& val:row) total+=(val=std::exp(val-mx));
            if(expand) {
                for(int j=0;j<valid;++j)
                    probs[0][((1-head)*HEAD_DIM+j-r+ROWS-1)*BLK+r]=row[j]/total;
            } else for(int j=0;j<valid;++j) for(int d=0;d<HEAD_DIM;++d)
                probs[j-r+ROWS-1][(head*HEAD_DIM+d)*BLK+r]=row[j]/total;
        }
        plain_ms[h][0]=packing+elapsed(start);
        auto attention=exchange(h,2,probs,1);
        start=Clock::now();
        auto norm=[&](const Vec& skip,const Vec& packed,int stride,const std::string& prefix){
            auto path=client_dir+std::to_string(h)+"/"+prefix;
            auto g=read(path+"_gamma",IN_DIM),b=read(path+"_beta",IN_DIM);
            double eps=read(path+"_eps",1)[0];
            Vec out(ROWS*IN_DIM);
            for(int r=0;r<ROWS;++r) {
                int off=r*IN_DIM;
                double mean=0,var=0;
                for(int d=0;d<IN_DIM;++d) {
                    out[off+d]=skip[off+d]+packed[d*stride+r]*divisor;
                    mean+=out[off+d];
                }
                mean/=IN_DIM;
                for(int d=0;d<IN_DIM;++d) {
                    double diff=out[off+d]-mean;
                    var+=diff*diff;
                }
                double inv=1/std::sqrt(var/IN_DIM+eps);
                for(int d=0;d<IN_DIM;++d)
                    out[off+d]=(out[off+d]-mean)*inv*g[d]+b[d];
            }
            return out;
        };
        auto skip=norm(x,attention.front(),BLK,"attn");
        for(int c=0;c<WIDTH;++c) for(int r=0;r<ROWS;++r)
            lanes[c*ROWS+r]=skip[r*IN_DIM+c%IN_DIM];
        plain_ms[h][1]=elapsed(start);
        auto expansion=exchange(h,3,{lanes},FFN/WIDTH);
        if(capture) {
            save(prefix+"up_x",skip);
            for(size_t i=0;i<expansion.size();++i) save(prefix+"up"+std::to_string(i),expansion[i]);
        }
        start=Clock::now();
        for(auto& tile:expansion) for(auto& val:tile) {
            double z=val*divisor;
            val=0.5*z*(1.0+std::erf(z/std::sqrt(2.0)));
        }
        plain_ms[h][2]=elapsed(start);
        auto result=exchange(h,4,expansion,1);
        if(capture) {
            for(size_t i=0;i<expansion.size();++i) save(prefix+"gelu"+std::to_string(i),expansion[i]);
            save(prefix+"down",result.front());
        }
        start=Clock::now();
        auto normalized=norm(skip,result.front(),ROWS,"ffn");
        plain_ms[h][3]=elapsed(start);
        return normalized;
    }
    void run(int count,pid_t server_pid,int offset) {
        auto setup=publish(wire,cc,keys);
        std::ostringstream setup_files;
        for(auto name:{"context","context.dev","public","rot","mult"})
            setup_files<<",\"setup_"<<name<<"\":"<<std::filesystem::file_size(wire.dir+name);
        for(int i=0;i<count;++i) {
            int valid=0,clock=0;
            double temp=0;
            auto id=std::to_string(i+offset);
            std::ifstream(client_dir+"valid"+id)>>valid;
            require(valid>=1 && valid<=ROWS,"invalid client mask length");
            FILE* smi=popen("nvidia-smi --query-gpu=clocks.sm,temperature.gpu --format=csv,noheader,nounits","r");
            require(smi && fscanf(smi,"%d, %lf",&clock,&temp)==2,"telemetry");
            pclose(smi);
            auto x=read(client_dir+"x"+id,ROWS*IN_DIM);
            log<<std::setprecision(17)<<"{\"client_pid\":"<<getpid()<<",\"server_pid\":"<<server_pid
               <<",\"gpu_clock_mhz\":"<<clock<<",\"gpu_temp_c\":"<<temp<<",\"setup_bytes\":"<<setup<<setup_files.str()
               <<",\"security\":\"HEStd_128_classic\",\"ring_dim\":"<<cc->GetRingDimension()
               <<",\"depth\":3,\"dnum\":2,\"rounds\":[";
            auto start=Clock::now();
            for(int h:{0,1}) {
                x=encoder(std::move(x),h,valid,client_dir+"audit"+id+"_"+std::to_string(h)+"_");
                save(client_dir+"hidden"+id+"_"+std::to_string(h),x);
            }
            log<<"],\"encoder_wall_ms\":"<<elapsed(start);
            if(monitor) {
                log<<",\"client_rss_mib\":"<<current_rss();
                int j=0;
                for(auto key:{"vram","rss","pool_used","pool_reserved","live_ct","live_pt","heap_used","heap_free","pool_used_high","pool_reserved_high","reserved_at_peak","used_at_peak","device_high"})
                    log<<",\""<<key<<"\":"<<mem[j++];
            }
            log<<",\"client_rss_peak_mib\":"<<peak_rss_mib()
               <<",\"client_plain_ms\":[";
            for (int h : {0,1}) for (int r=0;r<4;++r)
                log<<(h || r ? "," : "")<<plain_ms[h][r];
            log<<"]}"<<std::endl;
            require(log.good(),"pipeline log");
            std::cout<<"P4_COMPLETE "<<i<<std::endl;
        }
    }
};

// The child receives only a wire directory, a fixed request count and a socket.
// No keys or input activations exist in this process at fork time.
bool join_server(pid_t pid) {
    int status = 0;
    pid_t result;
    do { result = waitpid(pid,&status,0); } while (result<0 && errno==EINTR);
    if (result!=pid) {
        std::perror("waitpid GPU server");
        return false;
    }
    if (WIFSIGNALED(status)) {
        std::cerr<<"GPU server terminated by signal "<<WTERMSIG(status)<<std::endl;
        return false;
    }
    if (!WIFEXITED(status) || WEXITSTATUS(status)!=0) {
        std::cerr<<"GPU server failed, wait status "<<status<<std::endl;
        return false;
    }
    return true;
}

int run(int count,int offset,bool single=false) {
    require(count>0 && offset>=0,"invalid request range");
    char path[]="/tmp/cipherlm-p4-XXXXXX";
    require(mkdtemp(path)!=nullptr,"private wire directory");
    int pair[2];
    require(socketpair(AF_UNIX,SOCK_STREAM,0,pair)==0,"socketpair");
    pid_t pid=fork();
    require(pid>=0,"fork");
    if(pid==0) {
#ifdef TRACE_LAYER
        if(cuptiActivityRegisterCallbacks(request_buffer,consume_buffer)!=CUPTI_SUCCESS) std::abort();
#endif
        direct_client=false; // FIDESlib on both server directions for interop
        close(pair[0]);
        server({std::string(path)+"/",pair[1]},count,single);
        close(pair[1]);
        return 0;
    }
    close(pair[1]);
    try {
        Client client{{std::string(path)+"/",pair[0]}};
        client.run(count,pid,offset);
    } catch(...) {
        close(pair[0]);
        join_server(pid);
        throw;
    }
    close(pair[0]);
    require(join_server(pid),"GPU server exit");
    return 0;
}
} // namespace pipeline


int main(int argc, char** argv) try {
    if (argc==4 && std::string(argv[1])=="--transport") {
        std::string mode=argv[3];
        hoist_attention=mode=="hoist";
        if(hoist_attention || mode=="scalar") mode="upload";
        pipeline::direct_client=mode=="direct" || mode=="directfull";
        pipeline::trace_phases=mode=="phase";
        if(pipeline::trace_phases) mode="uploadmem";
        pipeline::monitor=mode=="uploadmem" || mode=="mem200" || mode=="mem872";
        pipeline::expand=mode=="upload" || mode=="uploadmem";
        pipeline::fold=pipeline::expand || pipeline::monitor || mode=="fold" || mode=="foldfull" || pipeline::direct_client;
        pipeline::capture=mode=="fold" || mode=="direct";
        pipeline::target_limbs=(mode=="minimum" || mode=="both" || pipeline::fold) ? 1 : 2;
        pipeline::compact=mode=="compact" || pipeline::target_limbs==1;
        pipeline::packed=mode=="packed" || mode=="both" || pipeline::fold;
        if (!(pipeline::compact || pipeline::packed || mode=="base" || mode=="profile")) throw std::runtime_error("bad transport");
        return pipeline::run(std::stoi(argv[2]),0,true);
    }
    if (argc==3 && std::string(argv[1])=="--pipeline-single")
        return pipeline::run(std::stoi(argv[2]),0,true);
    if ((argc==3 || argc==4) && std::string(argv[1])=="--pipeline")
        return pipeline::run(std::stoi(argv[2]),argc==4 ? std::stoi(argv[3]) : 0);
    if (argc > 1 && std::string(argv[1]) == "--layer1") {
        layer = 1;
        root = "fhe/build/layer1/";
        ++argv;
        --argc;
    }
    bool r2 = argc == 2 && std::string(argv[1]) == "--r2";
    bool r4=argc==2 && (std::string(argv[1])=="--r4" || std::string(argv[1])=="--r4-wide");
    int width=r4 ? (std::string(argv[1])=="--r4" ? 256 : 512) : 0;
    if (argc==2 && std::string(argv[1])=="--r3") width=256;
    if (argc==2 && std::string(argv[1])=="--r3-wide") width=512;
    if (argc!=1 && !r2 && !width) throw std::runtime_error("usage: r1_bench [--layer1] [--r2|--r3|--r3-wide|--r4|--r4-wide]");
    int slots=width ? width*ROWS : SLOTS;
    int stride=width ? ROWS : BLK;
    std::ifstream indices(root+"indices.txt");
    int index;
    if (!(indices>>index)) throw std::runtime_error("missing reference indices in "+root);
    std::atomic<double> peak{0};
    std::jthread sampler([&](std::stop_token stop){
        while (!stop.stop_requested()) {
            peak.store(std::max(peak.load(),gpu_used_mb()));
            std::this_thread::sleep_for(std::chrono::milliseconds(2));
        }
    });
    CCParams<CryptoContextCKKSRNS> p;
    // V consumes the first level before R2. T1.10 depth 3, dnum 2 keeps ring 16384.
    p.SetMultiplicativeDepth(width ? 1 : (r2 ? 3 : 2));
    p.SetScalingModSize(59);
    p.SetFirstModSize(60);
    p.SetBatchSize(slots);
    // One wide ciphertext needs twice as many slots as the depth-one minimum.
    if (width==512) p.SetRingDim(2*slots);
    p.SetSecurityLevel(HEStd_128_classic);
    p.SetScalingTechnique(FLEXIBLEAUTO);
    p.SetKeySwitchTechnique(HYBRID);
    p.SetSecretKeyDist(UNIFORM_TERNARY);
    p.SetNumLargeDigits(r2 ? 2 : 1);
    p.SetDevices({0});
    auto cc = GenCryptoContext(p);

    cc->Enable(PKE);
    cc->Enable(KEYSWITCH);
    cc->Enable(LEVELEDSHE);


    std::set<int32_t> shift_set;
    for (int r = 1; r < B; r++) shift_set.insert(stride * r);
    for (int q = 1; q < Q; q++) {
        if (q * B < IN_DIM) shift_set.insert(stride * q * B);
    }
    if (r4) {
        for (int step=IN_DIM;step<width;step*=2) shift_set.insert(step*ROWS);
    }
    if (!width) {
        for (int s = -(ROWS - 1); s <= (ROWS - 1); s++) {
            if (s == 0) continue;
            shift_set.insert(s > 0 ? s : SLOTS + s);
        }
        for (int k : BLOCK_SUM_KS) shift_set.insert(BLK * k);
        if (r2) shift_set.insert(SLOTS/2);
    }
    if (cc->GetRingDimension()!=2*slots) throw std::runtime_error("ring size");
    std::vector<int32_t> shifts(shift_set.begin(),shift_set.end());
    auto keys = cc->KeyGen();
    cc->EvalMultKeyGen(keys.secretKey);
    cc->EvalRotateKeyGen(keys.secretKey,shifts);
    cc->LoadContext(keys.publicKey);
    Weights weights;
    std::vector<Projection> up;
    if (r4) up=encode_down(cc,width);
    else if (width) up=encode_up(cc,width);
    else weights=encode(cc,index);
    Projection wo;
    if (r2) wo = encode_output(cc);
    auto decode = [&](CT ct) {
        Plaintext pt;
        cc->Decrypt(keys.secretKey,ct,&pt);
        pt->SetLength(slots);
        return Vec(pt->GetRealPackedValue());
    };
    do {
        int mhz;
        double temp;
        FILE* smi = popen("nvidia-smi --query-gpu=clocks.sm,temperature.gpu --format=csv,noheader,nounits","r");
        if (!smi || fscanf(smi,"%d, %lf",&mhz,&temp)!=2) throw std::runtime_error("telemetry");
        pclose(smi);
        std::cout<<"index "<<index<<" MHz "<<mhz<<" temperature "<<temp<<std::endl;
        if (width) {
            if (r4) validate_r4(cc,up,width,index,keys.publicKey,decode,peak,mhz,temp,shifts.size());
            else validate_r3(cc,up,width,index,keys.publicKey,decode,peak,mhz,temp,shifts.size());
            continue;
        }
        auto x = read(folder(index,0)+"x",ROWS*IN_DIM);
        Vec packed(SLOTS);
        for (int r=0;r<ROWS;++r) for (int c=0;c<IN_DIM;++c)
            packed[c*BLK+r]=x[r*IN_DIM+c];
        auto pt = cc->MakeCKKSPackedPlaintext(packed);
        auto enc = cc->Encrypt(keys.publicKey,pt);
        size_t upload=0, download=0;
        auto input = transfer(cc,enc,upload);
        cc->LoadCiphertext(input);
        if (r2) {
            auto retained=evaluate(cc,input,weights);
            validate_r2(cc, retained, wo, index, keys.publicKey, decode, peak, mhz, temp, shifts.size());
            continue;
        }
        Vec times;
        Round out;
        for (int run=-3;run<N_RUNS;++run) {
            out = {};
            sync_gpu();
            auto t=std::chrono::steady_clock::now();
            out=evaluate(cc,input,weights);
            sync_gpu();
            auto ms=std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-t).count();
            if (run>=0) times.push_back(ms);
        }
        // Only scores are returned. Q/K/V decryption is a local test oracle.
        double errors[2][4]{};
        bool ok=true;
        // FLEXIBLEAUTO can defer a rescale. Record the observed levels separately
        // from the multiplicative depth of the computation graph.
        auto score_level=out[0].scores.front()->GetLevel();
        auto v_level=out[0].v->GetLevel();
        auto score_degree=out[0].scores.front()->GetNoiseScaleDeg();
        auto v_degree=out[0].v->GetNoiseScaleDeg();
        std::cout << "score level/degree " << score_level << "/" << score_degree
                  << " V " << v_level << "/" << v_degree << std::endl;
        for (int h : {0,1}) {
            auto dir=folder(index,h);
            auto& head=out[h];
            Vec scores(ROWS*ROWS);
            for (int s=1-ROWS;s<ROWS;++s) {
                auto& diag=head.scores.at(s+ROWS-1);
                if (diag->GetLevel()!=score_level || diag->GetNoiseScaleDeg()!=score_degree) throw std::runtime_error("score level");
                auto lanes=decode(transfer(cc,diag,download));
                for (int r=0;r<ROWS;++r) if (r+s>=0 && r+s<ROWS)
                    scores[r*ROWS+r+s]=lanes.at(r)*divisor*divisor;
            }
            errors[h][2]=compare(dir,'s',scores);
            auto projection_error=[&](CT ct,char name) {
                if (ct->GetLevel()!=v_level || ct->GetNoiseScaleDeg()!=v_degree) throw std::runtime_error("projection level");
                auto lanes=decode(ct);
                Vec got(ROWS*HEAD_DIM);
                for (int r=0;r<ROWS;++r) for(int d=0;d<HEAD_DIM;++d)
                    got[r*HEAD_DIM+d]=lanes.at(d*BLK+r)*(name=='v'?1:divisor);
                return compare(dir,name,got);
            };
            errors[h][0]=projection_error(head.q,'q');
            errors[h][1]=projection_error(head.k,'k');
            errors[h][3]=projection_error(head.v,'v');
            for(double err:errors[h]) ok &= err<1e-3;
        }
        struct rusage usage{};
        getrusage(RUSAGE_SELF,&usage);
        int diagonals=2*(2*ROWS-1), align=diagonals-2;
        int rotations=B-1+6*(Q-1)+align+diagonals*std::size(BLOCK_SUM_KS);
        std::ofstream log(log_path(1),std::ios::app);
        log<<std::setprecision(17)<<"{\"task\":\"P3.1\",\"model\":\"prajjwal1/bert-tiny\",\"layer\":"<<layer<<","
            <<"\"gpu\":\"RTX 4060 Laptop\",\"gpu_clock_mhz\":"<<mhz<<",\"gpu_temp_c\":"<<temp
            <<",\"index\":"<<index<<",\"security\":\"HEStd_128_classic\",\"dnum\":1,\"scale_bits\":59"
            <<",\"ring_dim\":"<<cc->GetRingDimension()<<",\"depth_used\":2,\"v_level\":"<<v_level
            <<",\"score_level\":"<<score_level<<",\"score_degree\":"<<score_degree<<",\"v_degree\":"<<v_degree
            <<",\"layout_rotations\":"<<align<<",\"layout_levels\":0,\"rotations\":"<<rotations
            <<",\"relinearizations\":"<<diagonals<<",\"rotation_keys\":"<<shifts.size()
            <<",\"upload_bytes\":"<<upload<<",\"download_bytes\":"<<download
            <<",\"score_ciphertexts\":"<<diagonals<<",\"gpu_peak_mib\":"<<peak.load()
            <<",\"rss_peak_mib\":"<<usage.ru_maxrss/1024.0<<",\"runs\":"<<times.size()
            <<",\"warmups\":3,\"median_ms\":"<<median_vec(times)<<",\"errors_qksv\":[";
        for (int h : {0,1}) {
            log<<(h?",[":"[");
            for (int j=0;j<4;++j) log<<(j?",":"")<<errors[h][j];
            log<<"]";
        }
        log<<"],\"ok\":"<<std::boolalpha<<ok<<"}"<<std::endl;
        if (!log || !ok) throw std::runtime_error("log or correctness failure");
    } while (indices>>index);
    return 0;
} catch(const std::exception& e) {
    std::cerr<<"R1 failure: "<<e.what()<<std::endl;
    return 1;
}
