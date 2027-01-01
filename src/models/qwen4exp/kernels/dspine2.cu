#include "qsa_split.hpp"
// Qwen4 DSpine2-b8. Equations: Tencent/DSpine, dspine_mlx/qwen4/drafter.py.
#include "basalt/models/qwen4exp/decode/dspine2.hpp"
#include "basalt/models/qwen4exp/decode/dflash2_checks.hpp"
#include "basalt/models/qwen4exp/decode/native_head.hpp"
#include "basalt/models/qwen4exp/decode/session.hpp"
#include "basalt/models/qwen4exp/kernels/q80_vhead.hpp"
#include "basalt/core/diag.hpp"
#include "basalt/core/loader.hpp"
#include "basalt/kernels/bf16_gemv.hpp"
#include "basalt/kernels/elementwise.hpp"
#include "basalt/kernels/native_mmvq.hpp"
#include "dspine2_ops.cuh"
#include "dspine_gdn.cuh"
#include "basalt/kernels/q8_1_fm.cuh"
#include "basalt/kernels/dp4a.hpp"
#include "dspine_project.cuh"
#include <algorithm>
#include <cstring>
#include <stdexcept>

namespace basalt::core {
namespace {
using namespace dspine_ops;
// Without this rounding boundary clang folds the product into Q8_1's first sum.
static __device__ __forceinline__ float product309(float x,float y) {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__HIP_PLATFORM_AMD__)
    float v;
    asm("v_mul_f32 %0, %1, %2" : "=v"(v) : "v"(x), "v"(y));
    return v;
#else
    return __fmul_rn(x, y);
#endif
}
using kernels::Q81Fm;
static_assert(sizeof(Q81Fm)==36);
template<bool Gate>
static __global__ void post309(const float* x, const float* other, Q81Fm* y) {
    const int i=blockIdx.x*blockDim.x+threadIdx.x;
    const float v=Gate?product309(silu(x[i]),other[i]):x[i]+other[i];
    kernels::q8_1_store_fm(v,y,i/32,i&31);
}
// Evaluate the same four chains as native_small_q80_kernel<false>, one wave per row.
struct W310 {half d; int8_t qs[32];};
static_assert(sizeof(W310)==34);
static __global__ void wave310(const W310* w,const Q81Fm* x,float* out){
    int lane=threadIdx.x%32,row=blockIdx.x*4+threadIdx.x/32,k=2*(lane%4);
    float sum=0;
#pragma unroll
    for(int chain=0;chain<4;chain++){
        float part=0;
#pragma unroll
        for(int j=0;j<4;j++){
            int b=lane/4+8*chain+32*j;
            auto& v=w[row*128+b];int a,c;
            memcpy(&a,v.qs+4*k,4);memcpy(&c,v.qs+4*k+4,4);
            auto u=reinterpret_cast<const int*>(x[b].qs);
            int dot=DP4A(a,u[k],0);dot=DP4A(c,u[k+1],dot);
            float d=__half2float(v.d)*__low2float(x[b].ds);
            part=j?fmaf(d,float(dot),part):product309(d,float(dot));
        }
        sum+=part;
    }
#pragma unroll
    for(int m=16;m;m>>=1)sum+=__shfl_xor_sync(0xffffffff,sum,m,32);
    if(!lane)out[row]=sum;
}

#include "dspine_group.cuh"
static __global__ void tail_norm(const float* x, const Bf* w, float* y) {
    norm_stage(x,w,y+blockIdx.x*H,H,H,nullptr);
}
struct AuxWeights { const Bf* row[5]; };
static __global__ void aux_norms(const float* tap, AuxWeights w, float* cat) {
    norm_stage(tap,w.row[blockIdx.x],cat,H,H,nullptr);
}
constexpr size_t q8_row = H / 32 * 34;
static_assert(C * (sizeof(int32_t) + q8_row) <= Dspine2::scratch_bytes);
// Only the large seven-row projections with 2048 input channels use the Q8 plane kernel.
int plane_rows(const std::string& name) {
    if (name.ends_with(".mlp.gate_proj.weight") || name.ends_with(".mlp.up_proj.weight")) return 6144;
    if (name.ends_with(".qsa_reader.q_proj.weight")) return 8192;
    if (name.ends_with(".gdn_reader.in_proj_z.weight")) return 4096;
    return 0;
}
// Native Q8_0, not bit planes: these projections each have a single input row.
int native_width(const std::string& name) {
    if (name=="context_proj.weight") return 12288;
    if (name=="tail_corrector.gate_proj.weight" || name=="tail_corrector.up_proj.weight" ||
        name=="tail_corrector.down_proj.weight") return 4096;
    return 0;
}
constexpr size_t native_elements = 12288 * 2048 + 4096 * (4096 * 2 + 2048);
// 10 gate/up, 5 QSA query and 3 GDN z projections. Q8_0 stores 34 bytes per 32 elements.
constexpr size_t plane_elements = (10 * 6144 + 5 * 8192 + 3 * 4096) * Dspine2::H;
size_t upload_limit(bool q8) {
    const size_t extra = exp_flag("dspine_tail_q8") != 0 ? native_elements / 32 * 30 - 4 * 16 : 0;
    return Dspine2::weight_bytes - (q8 ? plane_elements / 32 * (64 - 34) - 18 * 16 + extra : 0);
}
void check(cudaError_t rc) {
    if (rc != cudaSuccess) throw std::runtime_error(cudaGetErrorString(rc));
}
} // namespace

size_t Dspine2::plan_bytes(int64_t cells) {
    return upload_limit(exp_flag("dspine_q8") != 0) + 256 + scratch_bytes +
           (5 * width * (cells / 4 + 2) + (width + 3 + 3) * ld) * sizeof(float);
}

Dspine2::~Dspine2() { if (arena_) (void)cudaFree(arena_); }

bool Dspine2::load(const FileRange& section, const Json& meta, const ModelGeometry& g, const SessionState& ss, std::string& err) try {
    if (g.n_layers!=40 || g.n_embd!=H || g.qsa_interval!=4 || g.ssm_k_heads!=16 || g.ssm_v_heads!=32 ||
        g.ssm_state_size!=128 || g.ssm_d_conv!=4 || g.ssm_conv_channels!=8192 || g.ssm_value_dim!=4096 ||
        g.idx_block!=4 || g.idx_top_k!=2048 ||
        g.head_dim!=256 || g.n_head_kv!=2 || g.n_head!=16 || g.n_rot!=64 || !ss.qsa_states || !ss.gdn_state ||
        ss.qsa_ord0 || ss.gdn_ord0 || section.bytes!=weight_bytes)
        throw std::runtime_error("expected Qwen4-35B-A3B and Tencent DSpine2-b8");
    auto d=meta.get("dspine2");
    const auto* tensors=d ? d->get("tensors") : nullptr;
    uint64_t off;
    if (!tensors || tensors->members.size()!=181 || !dflash2_span(tensors->get("bridge.core_ids"),C*8,weight_bytes,off))
        throw std::runtime_error("invalid DSpine2 tensor directory");
    q8_ = exp_flag("dspine_q8") != 0;
    const bool tail_q8 = q8_ && exp_flag("dspine_tail_q8") != 0;
    std::vector<Weight*> native;
    std::vector<Weight*> spans;
    weights_.reserve(tensors->members.size());
    size_t elements=0, planes=0;
    for (const auto& [name,t] : tensors->members) {
        auto shape=t.get("shape"), dtype=t.get("dtype");
        const int unit=name=="bridge.core_ids" ? 8 : dtype && dtype->s=="BF16" ? 2 : 4;
        if (!dtype || dtype->s!=(unit==8 ? "I64" : unit==2 ? "BF16" : "F32") || !shape || !shape->is_array() ||
            shape->count!=shape->items.size()) throw std::runtime_error("invalid tensor type or rank: "+name);
        uint64_t size=unit, offset;
        for (const auto& dim : shape->items) {
            if (dim.type!=Json::Type::Int || dim.neg || !dim.u || dim.u>weight_bytes/size)
                throw std::runtime_error("invalid tensor shape: "+name);
            size*=dim.u;
        }
        // BF16 matrix kernels read pairs via uint32_t loads.
        if (!dflash2_span(&t,size,weight_bytes,offset) || offset%4 || size%4)
            throw std::runtime_error("invalid tensor span: "+name);
        const int rows=q8_ ? plane_rows(name) : 0;
        if (rows) {
            if (unit!=2 || shape->count!=2 || shape->items[0].u!=uint64_t(rows) || shape->items[1].u!=H)
                throw std::runtime_error("invalid projection: "+name);
            elements+=size/2;
            ++planes;
        }
        auto [it,inserted]=weights_.emplace(name,Weight{offset,size/unit,unit,rows});
        if (!inserted) throw std::runtime_error("duplicate DSpine2 tensor: "+name);
        if (const int in=tail_q8 ? native_width(name) : 0) {
            const int out=name=="context_proj.weight" || name=="tail_corrector.down_proj.weight" ? H : 4096;
            if (unit!=2 || shape->count!=2 || shape->items[0].u!=uint64_t(out) || shape->items[1].u!=uint64_t(in))
                throw std::runtime_error("invalid single-row projection: "+name);
            native.push_back(&it->second);
        }
        spans.push_back(&it->second);
    }
    if (tail_q8 && native.size()!=4) throw std::runtime_error("missing Q8 tail projections");
    if (q8_ && (planes!=18 || elements!=plane_elements)) throw std::runtime_error("invalid DSpine2 planes");
    std::sort(spans.begin(),spans.end(),[](const Weight* a,const Weight* b){return a->offset<b->offset;});
    size_t end=0;
    for (const Weight* t : spans) {
        if (t->offset<end) throw std::runtime_error("overlapping DSpine2 tensors");
        end=t->offset+t->count*t->unit;
    }
    std::vector<uint8_t> bytes;
    if (!read_range(section,bytes,err)) return false;
    std::vector<int32_t> core(C);
    for (int i=0; i<C; ++i) {
        int64_t id;
        std::memcpy(&id,bytes.data()+off+i*8,8);
        if (id<0 || id>=V) throw std::runtime_error("invalid bridge token");
        core[i]=int32_t(id);
    }
    // Compact the private upload in source order. Read a plane before rounding its destination up to uint4 alignment.
    size_t uploaded=weight_bytes;
    if (q8_) {
        uploaded=0;
        std::vector<uint16_t> src;
        for (Weight* t : spans) {
            if (uploaded>t->offset) throw std::runtime_error("DSpine2 upload overlaps unread tensor");
            const auto* input=bytes.data()+t->offset;
            if (t->plane_rows || std::find(native.begin(),native.end(),t)!=native.end()) {
                src.resize(t->count);
                std::memcpy(src.data(),input,t->count*2);
                t->offset=(uploaded+15)&~size_t(15);
                quantize_bf16_q8_0(src.data(),t->count,bytes.data()+t->offset);
                uploaded=t->offset+t->count/32*34;
            } else {
                t->offset=uploaded;
                std::memmove(bytes.data()+uploaded,input,t->count*t->unit);
                uploaded+=t->count*t->unit;
            }
        }
        // Compact the tail gate and up matrices into one row range, in the private upload only.
        if (tail_q8) {
            auto& g=weights_.at("tail_corrector.gate_proj.weight");
            auto& n=weights_.at("tail_corrector.h_norm.weight");
            const auto& u=weights_.at("tail_corrector.up_proj.weight");
            if (n.count==H && n.unit==2 && g.offset+4096*4096/32*34==n.offset && n.offset+H*2==u.offset) {
                std::rotate(bytes.begin()+g.offset,bytes.begin()+n.offset,bytes.begin()+u.offset);
                n.offset=g.offset; g.offset+=H*2;
            }
        }
        if (uploaded>upload_limit(true)) throw std::runtime_error("DSpine2 upload exceeds plan");
    }
    const int64_t cells=ss.qsa_states[0].max_cells;
    blocks_=cells/4+2;
    check(cudaMalloc((void**)&arena_,plan_bytes(cells)));
    check(cudaMemcpy(arena_,bytes.data(),uploaded,cudaMemcpyHostToDevice));
    for (const Weight* t : spans)
        if (t->plane_rows) kernels::q80p_pack(arena_+t->offset,H,t->plane_rows,nullptr);
    if (planes) check(cudaStreamSynchronize(nullptr));
    work_=reinterpret_cast<float*>(arena_+((uploaded+255)&~size_t(255)));
    check(cudaMemcpy(work_,core.data(),C*sizeof(int32_t),cudaMemcpyHostToDevice));
    taps_=work_+scratch_bytes/4;
    history_=taps_+(width+3)*ld;
    scores_=history_+3*ld;
    return true;
} catch (const std::exception& ex) { err=std::string("dspine2 load: ")+ex.what(); return false; }

bool Dspine2::bind(const NativeHead& head,int64_t vocab,int max_t,std::string& err) {
    const bool q6 = head.type()==14 && !head.planes() && head.row_bytes()==H/256*210;
    if (!native_embed() || !(q6 || (head.planes() && head.type()==8 && head.row_bytes()==q8_row)) || !head.weights() || vocab!=V || max_t>width) {
        err="dspine2: expected a native embedding, a Q6_K or Q8_0 head and windows <= 8"; return false;
    }
    head_=head.weights();
    q6_row_=q6 ? head.row_bytes() : 0;
    {
        // Both bridge hops use the same 8192 rows, independent of the request.
        kernels::gather_rows(static_cast<const uint8_t*>(head_),head.row_bytes(),reinterpret_cast<int32_t*>(work_),C,
                             reinterpret_cast<uint8_t*>(work_+C),nullptr);
        auto rc=cudaStreamSynchronize(nullptr);
        if (rc!=cudaSuccess) { err=cudaGetErrorString(rc); return false; }
    }
    return true;
}

bool Dspine2::commit(bool prompt,int rows,int64_t start,cudaStream_t s,std::string& err) try {
    if (rows<1 || rows>(prompt?3:width) || start<0) throw std::runtime_error("bad commit span");
    const size_t row=ld*sizeof(float);
    if (rows<3) {
        if (start!=end_) check(cudaMemsetAsync(history_,0,(3-rows)*row,s));
        else for (int i=0;i<3-rows;++i)
            check(cudaMemcpyAsync(history_+i*ld,history_+(i+rows)*ld,row,cudaMemcpyDeviceToDevice,s));
    }
    int n=std::min(3,rows);
    check(cudaMemcpyAsync(history_+(3-n)*ld,taps(prompt)+(rows-n)*ld,n*row,cudaMemcpyDeviceToDevice,s));
    end_=start+rows;
    return true;
} catch (const std::exception& ex) { err=std::string("dspine2 commit: ")+ex.what(); return false; }

bool Dspine2::draft(int anchor,int64_t pos,int kept,const SessionState& ss,cudaStream_t s,
                    int32_t* tokens,float* confidence,std::string& err,
                    const std::function<bool()>& before_gdn, const std::function<void()>& after_launch) try {
    using namespace basalt::kernels;
    if (anchor<0 || anchor>=V || pos!=end_ || pos<1 || pos>ss.qsa_states[0].max_cells || kept<1 || kept>width || !head_)
        throw std::runtime_error("anchor does not follow a committed window");
    const auto* core=reinterpret_cast<const int32_t*>(work_);
    size_t used=C+C*(q6_row_ ? q6_row_ : q8_row)/4; // Bridge ids and packed rows.
    auto tmp=[&](size_t n) {
        float* a=work_+used;
        used+=(n+63)&~size_t(63);
        if (used>scratch_bytes/4) throw std::runtime_error("scratch exhausted");
        return a;
    };
    auto ints=[&](size_t n) { return reinterpret_cast<int*>(tmp(n)); };
    auto weight=[&](const std::string& name,int count,int bytes=2) {
        const auto it=weights_.find(name);
        if (it==weights_.end() || it->second.count!=size_t(count) || it->second.unit!=bytes)
            throw std::runtime_error("invalid tensor "+name);
        return arena_+it->second.offset;
    };
    auto w=[&](const std::string& name,int n=H) { return reinterpret_cast<const Bf*>(weight(name,n)); };
    auto fp=[&](const std::string& name,int n) { return reinterpret_cast<const float*>(weight(name,n,4)); };
    auto* xq=tmp(B*H);
    const bool tail_q8=q8_ && exp_flag("dspine_tail_q8") != 0;
    auto linear=[&](const std::string& name,const float* x,float* y,int in,int out,int rows=B,const float* history=nullptr) {
        const auto key=name+".weight";
        const auto* matrix=w(key,in*out);
        if (const int plane=q8_ ? plane_rows(key) : 0) {
            if (in!=H || rows!=B || out!=plane) throw std::runtime_error("invalid plane GEMV: "+key);
            native_quantize_q8_1(x,xq,H,B,s);
            q80p_mmvq(matrix,xq,y,H,out,B,s);
        } else if (const int cols=tail_q8 ? native_width(key) : 0) {
            if (in!=cols || rows!=1 || native_q8_1_bytes(in,1)>sizeof(float)*B*H)
                throw std::runtime_error("invalid Q8 single-row GEMV: "+key);
            native_quantize_q8_1(x,xq,in,1,s);
            native_mmvq(8,matrix,xq,y,in,out,1,s);
        } else if (rows==10 && in==2048 && (out==2048 || out==6144)) {
            static_assert(ld==8*H && H==2048 && B==7);
            if (!x || !matrix || !y || !history || ((reinterpret_cast<uintptr_t>(x)|reinterpret_cast<uintptr_t>(history))&7u))
                throw std::invalid_argument("invalid ten-row BF16 buffers");
            ten_gdn<3,true><<<(out+2)/3,256,0,s>>>(x,in,matrix,y,out,rows,out,history);
            check(cudaGetLastError());
        } else if (rows==7 && out==2048 && (in==4096 || in==6144)) {
            if (!x || !matrix || !y || (reinterpret_cast<uintptr_t>(x)&7u) || (reinterpret_cast<uintptr_t>(matrix)&3u))
                throw std::invalid_argument("invalid seven-row BF16 buffers");
            if (in==4096) seven_out<4096,2><<<1024,256,0,s>>>((const float2*)x,(const uint32_t*)matrix,y);
            else seven_out<6144,2><<<1024,256,0,s>>>((const float2*)x,(const uint32_t*)matrix,y);
            check(cudaGetLastError());
        } else bf16_gemv_fp32_mmvf_multi(x,in,matrix,y,out,in,out,rows,s);
    };
    auto two_bf16=[&](const std::string& u,const std::string& v,const float* input,float* y0,float* y1,int out,int rows=B) {
        const auto ku=u+".weight", kv=v+".weight";
        if ((q8_ && (plane_rows(ku) || plane_rows(kv))) || (tail_q8 && (native_width(ku) || native_width(kv))))
            throw std::runtime_error("expected BF16 projection pair");
        bf16_gemv_fp32_mmvf_pair(input,H,w(ku,H*out),y0,out,out,w(kv,H*out),y1,out,out,H,rows,s);
    };
    auto rms=[&](const std::string& name,const float* x,float* y,int rows=B,float* mag=nullptr) {
        norm<<<rows,256,0,s>>>(x,w(name+".weight"),y,H,H,mag);
    };
    auto copy=[&](float* y,const float* x,int n=H) {
        check(cudaMemcpyAsync(y,x,n*sizeof(float),cudaMemcpyDeviceToDevice,s));
    };
    auto *raw=tmp(H), *h=tmp(B*H), *hn=tmp(B*H), *ctx=tmp(5*H), *cat=tmp(6*H), *mag=tmp(1);
    auto *a=tmp(B*8192), *b=tmp(B*8192), *c=tmp(B*8192), *sub=tmp(B*H), *x=tmp(B*H), *dyn=tmp(B*512);
    auto *tap=history_+2*ld;
    auto *ids=ints(B*K), *prefix=ints(readers*id_stride);
    // No attention is in flight on s during prefix selection or after the last layer.
    constexpr size_t att_count=B*16*(H+B);
    auto *att=tmp(att_count);
    if (pos>H) {
        auto* steps=ints(readers*kStepCount);
        const int n=int(pos)-local_cells;
        const float* sc=scores_+(kept-1)*blocks_;
        prefix_steps<<<1,readers,0,s>>>(n,steps);
        if (!split_select(sc,steps,readers,width*blocks_,n/4+1,id_stride,prefix,att,att_count*sizeof(float),s))
            qsa_block_topk(sc,steps,readers,width*blocks_,id_stride,qsa_real_shapes(),prefix,s,n/4+1);
    }
    native_embed()->gather_one(anchor,raw,s);
    AuxWeights aux;
    for (int i=0;i<5;++i) aux.row[i]=w("aux_fusion.norms."+std::to_string(i)+".weight");
    aux_norms<<<5,256,0,s>>>(tap,aux,cat);
    linear("aux_fusion.down",cat,a,5*H,512,1);
    activate<<<2,256,0,s>>>(a,nullptr);
    linear("aux_fusion.up",a,b,512,H,1);
    add<<<8,256,0,s>>>(b,tap+5*H,nullptr,H,nullptr);
    rms("mtp_slot0.enorm",raw,cat,1,mag);
    rms("mtp_slot0.hnorm",b,cat+H,1);
    linear("mtp_slot0.eh_proj",cat,a,2*H,H,1);
    copy(h,raw);
    add<<<8,256,0,s>>>(h,a,w("mtp_slot0.gate"),H,nullptr);
    rms("slot_init.enorm",raw,cat,1);
    rms("slot_init.hnorm",b,cat+H,1);
    linear("slot_init.down",cat,a,2*H,3072,1);
    activate<<<12,256,0,s>>>(a,nullptr);
    slots<<<48,256,0,s>>>(a,w("slot_init.up",6*512*H),w("slot_init.slot_embed",6*H),mag,h+H);
    linear("context_proj",tap,a,6*H,H,1);
    context<<<40,256,0,s>>>(tap,a,fp("layer_fusion_weights",30),b);
    rms("context_norm",b,ctx,5);
    // Bridge and final logits are consumed after attention, before the next KV gather on s.
    constexpr int kv_cells=(H+B)*512;
    static_assert(B*V<=2*kv_cells && 6*C<=2*kv_cells);
    auto *keys=tmp(2*kv_cells), *vals=keys+kv_cells, *logits=keys;
    auto *emb=tmp(6*16*H), *ein=tmp(B*H), *proj=tmp(10*6144);
    auto *q=tmp(B*H), *kv=tmp(B*6144), *z=tmp(B*4096), *ga=tmp(B*32), *gb=tmp(B*32);
    auto *mapped=ints(6*16);
    for (int l=0;l<readers;++l) {
        std::string p="layers."+std::to_string(l)+".", qa=p+"qsa_reader.";
        linear(p+"ctx_inject_proj",ctx+l*H,a,H,H,1);
        add<<<56,256,0,s>>>(h,a,w(p+"ctx_inject_gate"),0,nullptr);
        auto prepare=[&](const std::string& part,const std::string& layernorm) {
            rms(p+layernorm,h,hn);
            linear(p+part+"_conv.kernel_projection",hn,dyn,H,512);
            conv2<<<56,256,0,s>>>(hn,dyn,w(p+part+"_conv.base_kernel",4*H),x,false);
        };
        prepare("attn","input_layernorm");
        linear(qa+"q_proj",x,a,H,8192);
        two_bf16(qa+"k_proj",qa+"v_proj",x,b,c,512);
        qk_both<<<B*18,256,0,s>>>(a,b,w(qa+"q_norm.weight",256),w(qa+"q_scale",4096),w(qa+"k_norm.weight",256),pos);
        const auto& st=ss.qsa_states[5+l];
        if (!st.kv_int8 || st.kv_mode!=0 || st.kv_rot || !st.page_table || !st.k_q || !st.v_q ||
            !st.k_scale || !st.v_scale || st.max_cells!=ss.qsa_states[0].max_cells)
            throw std::runtime_error("requires resident unrotated INT8 KV");
        Pool pool{st.page_table,st.k_q,st.v_q,st.k_scale,st.v_scale};
        int n=std::min<int64_t>(pos,H);
        gather<<<n+B,256,0,s>>>(pool,pos,prefix+l*id_stride,b,c,keys,vals);
        grouped_scores<4><<<dim3((n+B+7)/8,B*16/4),256,0,s>>>(a,keys,att,n);
        attend<<<B*16,256,0,s>>>(a,vals,att,fp(qa+"sink_logits",16),b,n);
        linear(qa+"o_proj",b,sub,4096,H);
        linear(qa+"o_adapt_down",sub,a,H,256);
        activate<<<B,256,0,s>>>(a,nullptr);
        linear(qa+"o_adapt_up",a,b,256,H);
        add<<<56,256,0,s>>>(sub,b,nullptr,H,nullptr);
        if (l>=2) {
            auto gp=p+"gdn_reader.";
            bool update=l>2;
            const float* history=history_+(l==4?7:6)*H;
            linear(gp+"q_proj",x,proj,H,H,10,history);
            filter4<<<dim3(16,B),128,0,s>>>(proj,w(gp+"conv_q_weight",4*H),H,q);
            linear(gp+"in_proj_z",x,z,H,4096);
            if (update) {
                linear(gp+"kv_proj",x,proj,H,6144,10,history);
                filter4<<<dim3(48,B),128,0,s>>>(proj,w(gp+"conv_kv_weight",4*6144),6144,kv);
                two_bf16(gp+"in_proj_a",gp+"in_proj_b",x,ga,gb,32);
            }
            if (l==2 && !before_gdn()) return false;
            auto state=ss.gdn_state+(l==4?29:26)*(128*32*128+3*8192);
            recurrence<<<dim3(32,4),128,0,s>>>(state,q,update?kv:nullptr,ga,gb,update?fp(gp+"dt_bias",32):nullptr,
                                               update?fp(gp+"A_log",32):nullptr,a);
            gate_gdn<<<B*32,128,0,s>>>(a,z,w(gp+"norm.weight",128));
            linear(gp+"out_proj",a,b,4096,H);
            combine<<<56,256,0,s>>>(sub,b,fp(p+"clsm_gate.base_scale",H));
        }
        conv2<<<56,256,0,s>>>(sub,dyn,w(p+"attn_conv.base_kernel",4*H),h,true);
        if (l>=3) {
            int hop=l-3;
            auto name=[&](std::string key){return "bridge."+key+"."+std::to_string(hop);};
            rms(name("read_norms"),h,hn,6);
            two_bf16(name("read_gate"),name("read_down"),hn,a,b,384,6);
            activate<<<9,256,0,s>>>(a,b);
            linear(name("read_up"),a,b,384,H,6);
            add<<<48,256,0,s>>>(hn,b,nullptr,H,fp("bridge.read_res_scales",2)+hop);
            native_quantize_q8_1(hn,xq,H,6,s);
            if (q6_row_) native_mmvq(14,work_+C,xq,logits,H,C,6,s);
            else q80p_mmvq(work_+C,xq,logits,H,C,6,s);
            vocab_topk_ids(logits,6,C,16,ids,s);
            bridge_ids<<<1,96,0,s>>>(ids,core,mapped);
            native_embed()->gather_dev(mapped,96,emb,s);
            copy(ein,raw);
            bridge_mean<<<48,256,0,s>>>(logits,ids,fp("bridge.raw_inv_temp",2)+hop,emb,ein+H);
            rms(name("state_norms"),h,hn);
            linear("bridge.pfx_q",hn,a,H,512);
            rms(name("emb_norms"),ein,hn);
            two_bf16("bridge.pfx_k","bridge.pfx_v",hn,b,c,512);
            spine<<<dim3(8,B),64,0,s>>>(a,b,c,hn);
            linear(name("write_projs"),hn,sub,512,H);
            write_bridge<<<B,256,0,s>>>(h,sub,fp("bridge.write_scales",2)+hop);
        }
        prepare("mlp","post_attention_layernorm");
        if (q8_) {
            native_quantize_q8_1(x,xq,H,B,s);
            q80p_mmvq(w(p+"mlp.gate_proj.weight",H*6144),xq,a,H,6144,B,s);
            q80p_mmvq(w(p+"mlp.up_proj.weight",H*6144),xq,b,H,6144,B,s);
        } else {
            linear(p+"mlp.gate_proj",x,a,H,6144);
            linear(p+"mlp.up_proj",x,b,H,6144);
        }
        activate<<<B*24,256,0,s>>>(a,b);
        linear(p+"mlp.down_proj",a,sub,6144,H);
        conv2<<<56,256,0,s>>>(sub,dyn,w(p+"mlp_conv.base_kernel",4*H),h,true);
    }
    rms("norm",h,hn);
    native_quantize_q8_1(hn,xq,H,B,s);
    if (q6_row_) native_mmvq(14,head_,xq,logits,H,V,B,s);
    else q80p_mmvq(head_,xq,logits,H,V,B,s);
    if (!split_select(logits,nullptr,B,V,V,K,ids,att,att_count*sizeof(float),s))
        vocab_topk_ids(logits,B,V,K,ids,s);
    // c is dead after the bridge and has B*8192 floats. Leave space for each next embedding.
    auto* gate=tail_q8?w("tail_corrector.gate_proj.weight",4096*4096):nullptr;
    const bool joined=tail_q8 && gate+4096*4096/32*17==w("tail_corrector.up_proj.weight",4096*4096);
    const auto* tail_down=joined && !q6_row_ && native_mmvq_multi_exact()
        ? w("tail_corrector.down_proj.weight",4096*H) : nullptr;
    if (joined) tail_norm<<<B,256,0,s>>>(hn,w("tail_corrector.h_norm.weight"),c);
    else rms("tail_corrector.h_norm",hn,h);
    auto result=reinterpret_cast<ResultRow*>(tmp(B*2));
    for (int i=0;i<B;++i) {
        if (i) native_embed()->gather_dev(&result[i-1].id,1,raw,s);
        if (joined) {
            auto* input=c+i*2*H;
            rms("tail_corrector.embed_norm",raw,input+H,1);
            native_quantize_q8_1(input,xq,2*H,1,s);
            if (tail_down) {
                auto* qx=reinterpret_cast<Q81Fm*>(xq);
                wave310<<<2048,128,0,s>>>(reinterpret_cast<const W310*>(gate),qx,a);
                check(cudaGetLastError());
                post309<true><<<16,256,0,s>>>(a,a+4096,qx);
                check(cudaGetLastError());
                wave310<<<512,128,0,s>>>(reinterpret_cast<const W310*>(tail_down),qx,b);
                check(cudaGetLastError());
                post309<false><<<8,256,0,s>>>(b,hn+i*H,qx);
                check(cudaGetLastError());
            } else {
                native_mmvq(8,gate,xq,a,2*H,8192,1,s);
                activate<<<16,256,0,s>>>(a,a+4096);
            }
        } else {
            copy(cat,h+i*H);
            rms("tail_corrector.embed_norm",raw,cat+H,1);
            linear("tail_corrector.gate_proj",cat,a,4096,4096,1);
            linear("tail_corrector.up_proj",cat,b,4096,4096,1);
            activate<<<16,256,0,s>>>(a,b);
        }
        if (!tail_down) {
            linear("tail_corrector.down_proj",a,b,4096,H,1);
            add<<<8,256,0,s>>>(b,hn+i*H,nullptr,H,nullptr);
            native_quantize_q8_1(b,xq,H,1,s);
        }
        if (q6_row_) native_q6_k_mmvq_rows(head_,ids+i*K,xq,logits,H,K,s);
        else q80p_mmvq_rows(head_,ids+i*K,xq,logits,H,K,s);
        pick<<<1,256,0,s>>>(ids+i*K,logits,result+i);
    }
    check(cudaGetLastError());
    after_launch();  // The pageable result copy can already block the host.
    ResultRow host[B];
    check(cudaMemcpyAsync(host,result,sizeof(host),cudaMemcpyDeviceToHost,s));
    check(cudaStreamSynchronize(s));
    for (int i=0;i<B;++i) {
        if (host[i].id<0 || host[i].id>=V || !(host[i].conf>0 && host[i].conf<=1)) throw std::runtime_error("invalid proposal");
        tokens[i]=host[i].id; confidence[i]=host[i].conf;
    }
    return true;
} catch (const std::exception& ex) { err=std::string("dspine2 forward: ")+ex.what(); return false; }
} // namespace basalt::core
