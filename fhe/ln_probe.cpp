#include <fideslib.hpp>
#include <cuda_runtime.h>
#include <fstream>
#include <chrono>
#include <algorithm>
using namespace fideslib;
using CT = Ciphertext<DCRTPoly>;
using Vec = std::vector<double>;
using Clock = std::chrono::steady_clock;

int main(){
    const int slots=16384;
    std::ifstream in("probe.in",std::ios::binary);
    auto read=[&](int n){
        Vec v(n);
        if(!in.read(reinterpret_cast<char*>(v.data()),8*n)) throw std::runtime_error("input");
        return v;
    };
    auto x=read(slots),g=read(slots),b=read(slots),c=read(24),a=read(2);
    CCParams<CryptoContextCKKSRNS> p;
    p.SetSecurityLevel(HEStd_128_classic);
    p.SetRingDim(2*slots);
    p.SetBatchSize(slots);
    p.SetScalingModSize(59);
    p.SetFirstModSize(60);
    p.SetScalingTechnique(FLEXIBLEAUTO);
    p.SetKeySwitchTechnique(HYBRID);
    p.SetSecretKeyDist(UNIFORM_TERNARY);
    p.SetMultiplicativeDepth(7);
    p.SetNumLargeDigits(3);
    p.SetDevices({0});
    auto cc=GenCryptoContext(p);
    cc->Enable(PKE);
    cc->Enable(KEYSWITCH);
    cc->Enable(LEVELEDSHE);
    auto keys=cc->KeyGen();
    cc->EvalMultKeyGen(keys.secretKey);
    std::vector<int32_t> steps;
    for(int i=32;i<4096;i*=2) steps.push_back(i);
    cc->EvalRotateKeyGen(keys.secretKey,steps);
    cc->LoadContext(keys.publicKey);
    auto gamma=cc->MakeCKKSPackedPlaintext(g,1,1);
    auto encrypt=[&](Vec v){
        auto pt=cc->MakeCKKSPackedPlaintext(v);
        return cc->Encrypt(keys.publicKey,pt);
    };
    auto decrypt=[&](CT v){
        Plaintext pt;
        cc->Decrypt(keys.secretKey,v,&pt);
        pt->SetLength(slots);
        return Vec(pt->GetRealPackedValue());
    };
    auto sum=[&](CT v){
        for(auto k:steps) v=cc->EvalAdd(v,cc->EvalRotate(v,k));
        return v;
    };
    auto tick=[](){
        if(cudaDeviceSynchronize()!=cudaSuccess) throw std::runtime_error("CUDA sync");
        return Clock::now();
    };
    Vec times;
    for(int run=-3;run<20;run++){
        auto input=encrypt(x);
        auto start=tick();
        auto centered=cc->EvalSub(input,cc->EvalMult(sum(input),1./128));
        auto z=cc->EvalAdd(cc->EvalMult(sum(cc->EvalMult(centered,centered)),a[0]),a[1]);
        auto scaled=cc->EvalMult(centered,gamma);
        auto split=tick();
        // Local client refresh of both live tensors, outside server timing.
        std::vector<CT> t(24);
        t[1]=encrypt(decrypt(z));
        auto y=encrypt(decrypt(scaled));
        auto resume=tick();
        CT poly;
        for(int n=1;n<24;n++){
            if(n>1){
                auto product=cc->EvalMult(t[n/2],t[(n+1)/2]);
                auto twice=cc->EvalAdd(product,product);
                t[n]=n%2 ? cc->EvalSub(twice,t[1]) : cc->EvalSub(twice,1.);
            }
            auto term=cc->EvalMult(t[n],c[n]);
            poly=poly ? cc->EvalAdd(poly,term) : term;
        }
        auto result=cc->EvalMult(cc->EvalAdd(poly,c[0]),y);
        auto bias=cc->MakeCKKSPackedPlaintext(b,result->GetNoiseScaleDeg(),result->GetLevel());
        result=cc->EvalAdd(result,bias);
        auto end=tick();
        if(run>=0) times.push_back(std::chrono::duration<double,std::milli>((split-start)+(end-resume)).count());
        if(run==19){
            auto out=decrypt(result);
            std::ofstream("probe.out",std::ios::binary).write(reinterpret_cast<char*>(out.data()),8*slots);
            std::sort(times.begin(),times.end());
            std::ofstream("probe.json")<<"{\"median_ms\":"<<(times[9]+times[10])/2
                <<",\"runs\":20,\"warmups\":3,\"level\":"<<result->GetLevel()
                <<",\"degree\":"<<result->GetNoiseScaleDeg()<<"}";
        }
    }
}
