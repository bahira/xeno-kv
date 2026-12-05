// xeno_rope_kv.c - KV-cache RoPE modelled by an exact AR(2) attractor per coordinate.
// Part III frontier module (see usecases/part3/xeno_common.h).
#include "xeno_common.h"

int main(void) {
    const size_t H=8, T=1024, D=128, TOT=H*T*D;
    uint16_t *K16 = aligned_alloc(64, TOT*2), *K16_rec = aligned_alloc(64, TOT*2);
    uint64_t rng = 2026;
    for(size_t h=0;h<H;h++){
        float hk[128];
        for(size_t d=0;d<D;d++){ rng=rng*6364136223846793005ULL+1; hk[d]=0.5f*(((int64_t)(rng>>52)-2048)/2048.0f); }
        for(size_t t=0;t<T;t++){
            for(size_t d=0;d<D;d++){ rng=rng*6364136223846793005ULL+1; hk[d]=0.985f*hk[d]+0.03f*(((int64_t)(rng>>52)-2048)/2048.0f); }
            for(size_t j=0;j<D/2;j++){
                double ang = (double)t / pow(10000.0, 2.0*j/D);
                float ca=(float)cos(ang), sa=(float)sin(ang), ke=hk[2*j], ko=hk[2*j+1];
                size_t id=(h*T+t)*D+2*j;
                K16[id]=xeno_f32_bf16(ke*ca-ko*sa); K16[id+1]=xeno_f32_bf16(ke*sa+ko*ca);
            }
        }
    }
    uint8_t *head_buf[8];
    for(size_t h=0;h<H;h++) head_buf[h]=aligned_alloc(64, T*D*4);

    double t0=xeno_now_sec(); size_t tot_c=0;
    #pragma omp parallel for schedule(static) reduction(+:tot_c)
    for(size_t h=0;h<H;h++){
        uint8_t *out=head_buf[h]; float *coeffs=(float*)out; uint16_t *kinit=(uint16_t*)(out+D*8);
        size_t pn=(T-2)*D; uint8_t *lo=malloc(pn), *hi=malloc(pn), *sc=malloc(pn*2);
        for(size_t d=0;d<D;d++){
            double s00=0,s01=0,s11=0,r0=0,r1=0;
            for(size_t t=2;t<256;t++){
                float x1=xeno_bf16_f32(K16[(h*T+t-1)*D+d]), x2=xeno_bf16_f32(K16[(h*T+t-2)*D+d]), y=xeno_bf16_f32(K16[(h*T+t)*D+d]);
                s00+=x1*x1; s01+=x1*x2; s11+=x2*x2; r0+=x1*y; r1+=x2*y;
            }
            double det=(s00+1e-6)*(s11+1e-6)-s01*s01;
            float a=(float)((r0*(s11+1e-6)-r1*s01)/det), b=(float)((r1*(s00+1e-6)-r0*s01)/det);
            coeffs[2*d]=a; coeffs[2*d+1]=b; kinit[d]=K16[(h*T+0)*D+d]; kinit[D+d]=K16[(h*T+1)*D+d];
            for(size_t t=2;t<T;t++){
                uint16_t pb=xeno_f32_bf16(fmaf(a,xeno_bf16_f32(K16[(h*T+t-1)*D+d]),b*xeno_bf16_f32(K16[(h*T+t-2)*D+d])));
                uint16_t zz=xeno_zz16((int16_t)((uint16_t)xeno_phi_bf16(K16[(h*T+t)*D+d])-(uint16_t)xeno_phi_bf16(pb)));
                size_t id=(t-2)*D+d; lo[id]=zz&0xFF; hi[id]=zz>>8;
            }
        }
        size_t he=D*8+D*4+8;
        uint32_t s1=(uint32_t)xeno_tans11_comp(lo,pn,out+he,sc), s2=(uint32_t)xeno_tans11_comp(hi,pn,out+he+s1,sc);
        memcpy(out+D*8+D*4,&s1,4); memcpy(out+D*8+D*4+4,&s2,4); tot_c+=he+s1+s2;
        free(lo); free(hi); free(sc);
    }
    double te=xeno_now_sec()-t0;

    t0=xeno_now_sec();
    #pragma omp parallel for schedule(static)
    for(size_t h=0;h<H;h++){
        const uint8_t *in=head_buf[h]; const float *coeffs=(const float*)in; const uint16_t *kinit=(const uint16_t*)(in+D*8);
        uint32_t s1,s2; memcpy(&s1,in+D*8+D*4,4); memcpy(&s2,in+D*8+D*4+4,4);
        size_t he=D*8+D*4+8, pn=(T-2)*D; uint8_t *lo=malloc(pn), *hi=malloc(pn);
        xeno_tans11_decomp(in+he,pn,lo); xeno_tans11_decomp(in+he+s1,pn,hi);
        for(size_t d=0;d<D;d++){ K16_rec[(h*T+0)*D+d]=kinit[d]; K16_rec[(h*T+1)*D+d]=kinit[D+d]; }
        for(size_t t=2;t<T;t++) for(size_t d=0;d<D;d++){
            uint16_t pb=xeno_f32_bf16(fmaf(coeffs[2*d],xeno_bf16_f32(K16_rec[(h*T+t-1)*D+d]),coeffs[2*d+1]*xeno_bf16_f32(K16_rec[(h*T+t-2)*D+d])));
            size_t id=(t-2)*D+d; uint16_t zz=(uint16_t)lo[id]|((uint16_t)hi[id]<<8);
            K16_rec[(h*T+t)*D+d]=xeno_inv_phi_bf16((int16_t)((uint16_t)xeno_phi_bf16(pb)+(uint16_t)xeno_unzz16(zz)));
        }
        free(lo); free(hi);
    }
    double td=xeno_now_sec()-t0;
    printf("[XENO-RoPE-KV] memcmp=%s | %.2f%% | Enc=%.1f MiB/s Dec=%.1f MiB/s\n",
           memcmp(K16,K16_rec,TOT*2)==0?"OK":"FAIL", 100.0*tot_c/(TOT*2), (TOT*2/1048576.0)/te, (TOT*2/1048576.0)/td);
    return 0;
}
