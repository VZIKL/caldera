// Fixed b8 geometry; the reference iterates over value rows rather than the kernel's interleaved state.
#include "models/qwen4exp/kernels/dspine2_ops.cuh"
#include "basalt/models/qwen4exp/kernels/q80_vhead.hpp"
#include "basalt/kernels/native_mmvq.hpp"
#include "basalt/kernels/elementwise.hpp"
#include <algorithm>
#include <cmath>
#include <chrono>
#include <cstdio>
#include <numeric>
#include <random>
#include <stdexcept>
#include <vector>
using namespace basalt::core::dspine_ops;
namespace {
void ck(cudaError_t e) { if (e!=cudaSuccess) throw std::runtime_error(cudaGetErrorString(e)); }
template<class T> struct Buffer {
    std::vector<T> h;
    T* d=nullptr;
    explicit Buffer(size_t n): h(n) { ck(cudaMalloc((void**)&d,n*sizeof(T))); }
    ~Buffer() { (void)cudaFree(d); }
    void up() { ck(cudaMemcpy(d,h.data(),h.size()*sizeof(T),cudaMemcpyHostToDevice)); }
    void down() { ck(cudaMemcpy(h.data(),d,h.size()*sizeof(T),cudaMemcpyDeviceToHost)); }
};
std::mt19937 rng(42);
void fill(Buffer<float>& x,float sd=0.08f) {
    std::normal_distribution<float> r(0,sd);
    for (auto& v:x.h) v=r(rng);
    x.up();
}
struct Error {
    double abs=0, peak=0;
    void compare(double v,double ref) {
        if (!std::isfinite(v)) throw std::runtime_error("nonfinite result");
        abs=std::max(abs,std::fabs(v-ref)); peak=std::max(peak,std::fabs(ref));
    }
    void check(const char* label) {
        std::printf("%s max abs %.8g rel %.8g\n",label,abs,abs/peak);
        if (abs>1e-5 || abs/peak>1e-4) throw std::runtime_error(label);
    }
};
void selection(int n,int k,bool cells) {
    const int rows=cells?readers:(k==16?6:B), stride=cells?(n/4+2)*8:n, cap=cells?id_stride:k;
    Buffer<float> x(rows*stride); Buffer<int> ids(rows*cap), steps(readers*basalt::kernels::kStepCount);
    fill(x);
    for (int i=0;i<2*k && i<stride;++i) x.h[i]=0.2f;
    if (cells) x.h[stride+n/4]=1.f; // A partial last block must win only its live cells.
    if (!cells) {
        std::fill_n(x.h.begin()+stride,n,0.f);
        x.h[3*stride-1]=2.f;
    }
    x.up();
    auto run=[&] {
        if (cells) select_prefix(x.d,stride,n,steps.d,ids.d,nullptr);
        else basalt::kernels::vocab_topk_ids(x.d,rows,n,k,ids.d,nullptr);
    };
    run();
    ck(cudaDeviceSynchronize());
    auto start=std::chrono::steady_clock::now();
    for(int i=0;i<100;++i) run();
    ck(cudaDeviceSynchronize());
    double us=std::chrono::duration<double,std::micro>(std::chrono::steady_clock::now()-start).count()/100;
    ids.down();
    for (int r=0;r<rows;++r) {
        auto score=[&](int i) { return x.h[r*stride+(cells?i/4:i)]; };
        std::vector<int> order(n); std::iota(order.begin(),order.end(),0);
        std::partial_sort(order.begin(),order.begin()+k,order.end(),[&](int a,int b) {
            return score(a)==score(b)?a<b:score(a)>score(b);
        });
        order.resize(k); std::sort(order.begin(),order.end());
        auto begin=ids.h.begin()+r*cap;
        if (!std::equal(order.begin(),order.end(),begin)) throw std::runtime_error("radix top-k mismatch");
    }
    std::printf("select %d x %d/%d: %.2f us total\n",rows,k,n,us);
}
void gdn(bool update) {
    Buffer<float> st(128*32*128),q(B*H),kv(B*6144),a(B*32),b(B*32),bias(32),log_a(32),out(B*4096);
    fill(st);fill(q);fill(kv);fill(a);fill(b);fill(bias);fill(log_a);
    recurrence<<<dim3(32,4),128>>>(st.d,q.d,update?kv.d:nullptr,a.d,b.d,bias.d,log_a.d,out.d);out.down();
    Error err;
    for(int h=0;h<32;++h) for(int v=0;v<128;++v) {
        double r[128];
        for(int i=0;i<128;++i) r[i]=st.h[(i*32+h%2*16+h/2)*128+v];
        for(int t=0;t<B;++t) {
            int j=t*32+h;
            if(update) {
                double g=std::pow(1+std::exp(double(a.h[j])+bias.h[h]),-std::exp(double(log_a.h[h])));
                auto k=&kv.h[t*6144+h/2*128];
                double delta=kv.h[t*6144+H+h*128+v];
                for(int i=0;i<128;++i) {r[i]*=g;delta-=k[i]*r[i];}
                for(int i=0;i<128;++i) r[i]+=k[i]*delta/(1+std::exp(-double(b.h[j])));
            }
            double y=0;for(int i=0;i<128;++i) y+=r[i]*q.h[t*H+h/2*128+i];
            err.compare(out.h[j*128+v],y/std::sqrt(128.));
        }
    }
    err.check(update?"GDN in-block":"GDN readonly");
}
void attention(int n) {
    Buffer<float> q(B*8192),k((n+B)*512),v((n+B)*512),scores(B*16*(H+B)),sink(16),out(B*4096);
    fill(q);fill(k);fill(v);fill(sink);
    attention_scores<<<dim3((n+B+7)/8,B*16),256>>>(q.d,k.d,scores.d,n);
    attend<<<B*16,256>>>(q.d,v.d,scores.d,sink.d,out.d,n);out.down();
    Error err;
    for(int h=0;h<B*16;++h) {
        double y[256]={},z=std::exp(double(sink.h[h%16]));
        for(int i=0;i<=n+h/16;++i) {
            int j=i*512+h%16/8*256;double x=0;
            for(int d=0;d<256;++d) x+=double(q.h[h*512+d])*k.h[j+d];
            double p=std::exp(x/16);z+=p;
            for(int d=0;d<256;++d) y[d]+=p*v.h[j+d];
        }
        for(int d=0;d<256;++d) err.compare(out.h[h*256+d],y[d]/z/(1+std::exp(-double(q.h[h*512+256+d]))));
    }
    err.check("QSA + sink + causal gate");
}
void bridge_test() {
    Buffer<float> logits(6*C),temp(1),emb(96*H),mean(6*H);
    Buffer<int> ids(96),core(C),tokens(96);
    fill(logits);fill(temp);fill(emb);
    for (int i=0;i<C;++i) core.h[i]=(i*191)%V;
    core.up();
    basalt::kernels::vocab_topk_ids(logits.d,6,C,16,ids.d,nullptr);
    bridge_ids<<<1,96>>>(ids.d,core.d,tokens.d);
    bridge_mean<<<48,256>>>(logits.d,ids.d,temp.d,emb.d,mean.d);
    ids.down();tokens.down();mean.down();
    Error err;
    const double beta=0.5+11.5/(1+std::exp(-double(temp.h[0])));
    for (int r=0;r<6;++r) {
        double z=0, y[H]={};
        for (int j=r*16;j<(r+1)*16;++j) {
            int i=ids.h[j];
            if (i<0 || i>=C || tokens.h[j]!=core.h[i]) throw std::runtime_error("bridge id mismatch");
            double p=std::exp(beta*logits.h[r*C+i]); z+=p;
            for (int d=0;d<H;++d) y[d]+=p*emb.h[j*H+d];
        }
        for (int d=0;d<H;++d) err.compare(mean.h[r*H+d],y[d]/z);
    }
    err.check("QSP bridge softmax");
    Buffer<float> q(B*512),k(B*512),v(B*512),out(B*512);
    fill(q);fill(k);fill(v);
    spine<<<dim3(8,B),64>>>(q.d,k.d,v.d,out.d);out.down();
    Error causal;
    for (int t=0;t<B;++t) for (int h=0;h<8;++h) {
        double z=0,y[64]={}; int i=t*512+h*64;
        for (int u=0;u<=t;++u) {
            int j=u*512+h*64; double dot=0;
            for (int d=0;d<64;++d) dot+=double(q.h[i+d])*k.h[j+d];
            double p=std::exp(dot/8.-0.25*std::exp2(h/7.)*(t-u));z+=p;
            for (int d=0;d<64;++d) y[d]+=p*v.h[j+d];
        }
        for (int d=0;d<64;++d) causal.compare(out.h[i+d],y[d]/z);
    }
    causal.check("QSP causal spine");
}
void tail_test() {
    Buffer<float> scores(K);Buffer<int> ids(K);Buffer<ResultRow> out(1);
    fill(scores);scores.h[0]=scores.h[K-1]=4; scores.up();
    for (int i=0;i<K;++i) ids.h[i]=V-1-i;
    ids.up();pick<<<1,256>>>(ids.d,scores.d,out.d);out.down();
    if (out.h[0].id!=V-K) throw std::runtime_error("tail tie break");
    double z=0; for (double v:scores.h) z+=std::exp(v-4);
    Error err;err.compare(out.h[0].conf,1/z);err.check("tail confidence");
}
void indexed_head() {
    using namespace basalt::kernels;
    constexpr int n=1024;
    Buffer<float> x(H),all(n),part(99); Buffer<int> ids(99);
    Buffer<uint8_t> w(n*64*34),xq(native_q8_1_bytes(H));fill(x);
    for(int i=0;i<n*64;++i) {
        w.h[i*34+1]=0x24;
        for(int j=2;j<34;++j) w.h[i*34+j]=rng()%256;
    }
    w.up();for(auto& i:ids.h) i=rng()%n;ids.h[0]=-1;ids.up();
    cudaStream_t stream;ck(cudaStreamCreate(&stream));
    q80p_pack(w.d,H,n,stream);native_quantize_q8_1(x.d,xq.d,H,1,stream);
    q80p_mmvq(w.d,xq.d,all.d,H,n,1,stream);
    q80p_mmvq_rows(w.d,ids.d,xq.d,part.d,H,99,stream);ck(cudaStreamSynchronize(stream));part.down();all.down();
    for(int i=0;i<99;++i) if(part.h[i]!=all.h[std::max(ids.h[i],0)]) throw std::runtime_error("indexed Q8_0 head mismatch");
    std::puts("indexed Q8_0 exact");
    constexpr int rb=H/256*210;
    Buffer<uint8_t> q6(n*rb),sel(99*rb);
    for (int i=0;i<n*H/256;++i) {
        for (int j=0;j<208;++j) q6.h[i*210+j]=rng()%256;
        q6.h[i*210+209]=0x24;
    }
    q6.up();ids.h[0]=n-1;ids.up();
    native_mmvq(14,q6.d,xq.d,all.d,H,n,1,stream);
    gather_rows(q6.d,rb,ids.d,99,sel.d,stream);
    native_mmvq(14,sel.d,xq.d,part.d,H,99,1,stream);
    Buffer<float> mapped(99);
    native_q6_k_mmvq_rows(q6.d,ids.d,xq.d,mapped.d,H,99,stream);
    ck(cudaStreamSynchronize(stream));ck(cudaStreamDestroy(stream));all.down();part.down();mapped.down();
    if (part.h != mapped.h) throw std::runtime_error("Q6_K direct and gathered head mismatch");
    for(int i=0;i<99;++i) if(part.h[i]!=all.h[ids.h[i]]) throw std::runtime_error("indexed Q6_K head mismatch");
    std::puts("indexed Q6_K exact");
}
}
int main() try {
    selection(8192,16,false);selection(V,K,false);selection(4099,16,false);
    for(int pos:{2049,2050,2051,2052,16385,262195,262196,271352}) selection(pos-512,1536,true);
    gdn(false);gdn(true);attention(1);attention(2048);indexed_head();bridge_test();tail_test();
    return 0;
} catch(const std::exception& e) { std::puts(e.what());return 1; }
