#ifndef MROPE_GLSL
#define MROPE_GLSL
// Interleaved M-RoPE (ggml IMROPE) for Qwen4's sections [11,11,10,0] over 64
// rotary dims: pair k takes h when k%3==1 (k<33), w when k%3==2 (k<30) and t
// otherwise (k%3==0, k<33; the fourth section is empty). With t==h==w this
// is 1-D RoPE at that position.
uint mrope_position(uvec3 thw,uint pair) {
    uint sector=pair%3u;
    return sector==1u && pair<33u ? thw.y : sector==2u && pair<30u ? thw.z : thw.x;
}

// A row's rope position: its KV slot plus the signed deltas the host wrote
// (lib/citron/mrope.rb), words 0..2 for the row and 3..5 for the first member
// of its indexer pool. A zero address means no deltas.
uvec3 mrope_shift(uint at,uint word) {
    return at==0u ? uvec3(0u) : uvec3(w[at+word],w[at+word+1u],w[at+word+2u]);
}
#endif
