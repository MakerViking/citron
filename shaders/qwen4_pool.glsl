// Normalize and rotate the mean at the first position of its four-key pool.
// Decode (op 29), verification rows (op 45) and prefill (qwen4_pool_prompt)
// share this code and must agree bit for bit, so the arithmetic is `precise`:
// otherwise each kernel's compile may fuse it differently (RADV on RDNA2 does).
// first is the (t,h,w) M-RoPE position of the pool's first member (slot pos-3).
#include "mrope.glsl"
void write_pool(float ss,uint pos,uvec3 first,uint dest,uint norm,uint eps,uint rope,uint freq) {
    precise float biased=sum64(ss)/128.0+uintBitsToFloat(eps);
    float inv=inversesqrt(biased);
    for(uint i=lane;i<128;i+=64) {
        precise float scaled=pooled_dims[i]*(inv*readf(norm+i));
        pooled_dims[i]=scaled;
    }
    barrier();
    vec2 r;
    for(uint j=0;j<2;j++) {
        uint i=2*lane+j;
        r[j]=pooled_dims[i];
        if(i<rope) {
            uint pair=i%(rope/2), other=i<rope/2 ? i+rope/2 : i-rope/2;
            precise float exponent=-2.0*float(pair)/float(rope);
            precise float angle=float(mrope_position(first,pair))*pow(uintBitsToFloat(freq),exponent);
            precise float rotated=r[j]*cos(angle)+(i<rope/2 ? -1 : 1)*pooled_dims[other]*sin(angle);
            r[j]=rotated;
        }
    }
    w[dest+pos/4*64+lane]=packHalf2x16(r);
}
