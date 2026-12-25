#include <fideslib.hpp>
#include <openfhe.h>
using namespace fideslib;
constexpr int SLOTS=8192;
std::vector<double> reference(int depth, const std::vector<double>& x){
            lbcrypto::CCParams<lbcrypto::CryptoContextCKKSRNS> op;
            op.SetMultiplicativeDepth(depth);
            op.SetScalingModSize(59);
            op.SetFirstModSize(60);
            op.SetBatchSize(SLOTS);
            op.SetSecurityLevel(lbcrypto::HEStd_128_classic);
            op.SetScalingTechnique(lbcrypto::FLEXIBLEAUTO);
            op.SetKeySwitchTechnique(lbcrypto::HYBRID);
            op.SetSecretKeyDist(lbcrypto::UNIFORM_TERNARY);
            op.SetNumLargeDigits(1);
            auto occ = lbcrypto::GenCryptoContext(op);
    occ->Enable(lbcrypto::PKE);
    occ->Enable(lbcrypto::KEYSWITCH);
    occ->Enable(lbcrypto::LEVELEDSHE);
    auto k=occ->KeyGen();
    occ->EvalMultKeyGen(k.secretKey);
    auto a=occ->Encrypt(k.publicKey,occ->MakeCKKSPackedPlaintext(x));
    lbcrypto::Plaintext out;
    occ->Decrypt(k.secretKey,occ->EvalMult(a,a),&out);
    out->SetLength(SLOTS);
    return out->GetRealPackedValue();
}
int main(int argc,char** argv){
    int depth=std::stoi(argv[1]);
    std::vector<double> x(SLOTS);
    for(int i=0;i<SLOTS;i++) x[i]=(i%97-48)/64.;
    auto expected=reference(depth,x);
        CCParams<CryptoContextCKKSRNS> p;
        p.SetMultiplicativeDepth(depth);
        p.SetScalingModSize(59);
        p.SetFirstModSize(60);
        p.SetBatchSize(SLOTS);
        p.SetSecurityLevel(HEStd_128_classic);
        p.SetScalingTechnique(FLEXIBLEAUTO);
        p.SetKeySwitchTechnique(HYBRID);
        p.SetSecretKeyDist(UNIFORM_TERNARY);
        p.SetNumLargeDigits(1);
        p.SetDevices({0});
        auto cc = GenCryptoContext(p);
        cc->Enable(PKE);
        cc->Enable(KEYSWITCH);
        cc->Enable(LEVELEDSHE);
    auto keys=cc->KeyGen();
    cc->EvalMultKeyGen(keys.secretKey);
    std::vector<int32_t> shifts{1};
    cc->EvalRotateKeyGen(keys.secretKey,shifts);
    cc->LoadContext(keys.publicKey);
    auto pt=cc->MakeCKKSPackedPlaintext(x);
    auto a=cc->Encrypt(keys.publicKey,pt);
    Plaintext out;
    auto b=cc->EvalMult(a,a);
    cc->Decrypt(keys.secretKey,b,&out);
    out->SetLength(SLOTS);
    auto y=out->GetRealPackedValue();
    double err=0;
    for(int i=0;i<SLOTS;i++){
        double e=std::abs(expected.at(i)-y.at(i));
        if(!std::isfinite(e)) return 2;
        err=std::max(err,e);
    }
    std::cout<<"{\"ring\":"<<cc->GetRingDimension()<<",\"depth\":"<<depth<<",\"max_abs_err\":"<<err<<"}\n";
    return err>=1e-3;
}

