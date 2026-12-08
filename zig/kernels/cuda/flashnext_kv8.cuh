// --kv-cache fp8 (cuda_kv.zig): a KV head row is KS = HD + 16 bytes (codes, s_k, s_v, zeros); values a row of HD codes.
namespace fn_attn {

constexpr int KS = HD + 16;

// A block's largest value, whatever the order (fmaxf drops a NaN: the codes carry it).
__device__ __forceinline__ float block_max(float v, float* scratch) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
    const int warps = blockDim.x >> 5;
    if ((threadIdx.x & 31) == 0) scratch[threadIdx.x >> 5] = v;
    __syncthreads();
    float m = scratch[0];
    for (int w = 1; w < warps; ++w) m = fmaxf(m, scratch[w]);
    __syncthreads();
    return m;
}

// The scale's biased exponent (1 to 254, a zero row 2^-126) is cuda_kv.zig scaleExponent; both are exact powers of two.
__device__ __forceinline__ int kv8_exponent(float amax) {
    const unsigned bits = __float_as_uint(amax);
    const int e = static_cast<int>((bits >> 23) & 0xFFu) + ((bits & 0x7FFFFFu) != 0u ? 1 : 0);
    return min(max(e - 8, 1), 254);
}

// x (already times the reciprocal scale) to its e4m3 code: nearest, ties to even, saturating at 448.
__device__ __forceinline__ unsigned char kv8_code(float x) {
    return static_cast<unsigned char>(__nv_cvt_float_to_fp8(x, __NV_SATFINITE, __NV_E4M3));
}

// A position's KV head: thread d of HD quantizes its key k and value v (bf16 values); thread 0 writes the two scales.
__device__ __forceinline__ void kv8_store(unsigned char* __restrict__ KC, unsigned char* __restrict__ VC, long long slot, float k,
                                          float v, float* scratch) {
    const int d = threadIdx.x;
    const int ek = kv8_exponent(block_max(fabsf(k), scratch));
    const int ev = kv8_exponent(block_max(fabsf(v), scratch));
    KC[slot * KS + d] = kv8_code(__fmul_rn(k, __uint_as_float(static_cast<unsigned>(254 - ek) << 23)));
    VC[slot * HD + d] = kv8_code(__fmul_rn(v, __uint_as_float(static_cast<unsigned>(254 - ev) << 23)));
    if (d == 0) *reinterpret_cast<uint4*>(KC + slot * KS + HD) = make_uint4(static_cast<unsigned>(ek) << 23, static_cast<unsigned>(ev) << 23, 0u, 0u);
}

// Eight e4m3 codes (two words of a row) times s as eight bf16: every product is a bf16 value, so the widening is exact.
__device__ __forceinline__ uint4 kv8_widen8(uint32_t w0, uint32_t w1, float s) {
    const __nv_fp8x2_storage_t* p0 = reinterpret_cast<const __nv_fp8x2_storage_t*>(&w0);
    const __nv_fp8x2_storage_t* p1 = reinterpret_cast<const __nv_fp8x2_storage_t*>(&w1);
    uint4 r;
    uint32_t* out = reinterpret_cast<uint32_t*>(&r);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float2 f = __half22float2(__half2(__nv_cvt_fp8x2_to_halfraw2(i < 2 ? p0[i] : p1[i - 2], __NV_E4M3)));
        const __nv_bfloat162 b = __floats2bfloat162_rn(__fmul_rn(f.x, s), __fmul_rn(f.y, s));
        out[i] = *reinterpret_cast<const uint32_t*>(&b);
    }
    return r;
}

// Position pos's KV head kvh in a paged cache: its page's byte start in `page`, its slot there.
__device__ __forceinline__ int kv8_page_slot(const Pg& pg, int pos, int nkv, int kvh, long long& page) {
    page = static_cast<long long>(pg.pt[pos / pg.ptok]) * (2 * pg.ps);
    return (pos % pg.ptok) * nkv + kvh;
}

// A position's KV head row quantized into its slot; PAGED: the slot of its page.
template <bool PAGED>
__device__ __forceinline__ void kv8_store_row(unsigned char* KC, unsigned char* VC, const Pg& pg, int pos, int nkv, int kvh, float k, float v,
                                              float* scratch) {
    long long page = 0;
    const long long slot = PAGED ? kv8_page_slot(pg, pos, nkv, kvh, page) : static_cast<long long>(pos) * nkv + kvh;
    kv8_store(KC + page, VC + page, slot, k, v, scratch);
}

// The tile's keys (pass 0) or values (pass 1) widened into the one buffer; absent keys are zero codes, scale 0.
template <bool PAGED>
__device__ __forceinline__ void stage_kv8_tile(const unsigned char* kc, const unsigned char* vc, __nv_bfloat16 (*tiles)[HD + 8],
                                               const int* key_ids, const long long* key_page, const int* key_slot, int hk, int nkv, int pass) {
#pragma unroll
        for (int i = 0; i < TK * (HD / 16) / 128; ++i) {
            const int e = threadIdx.x + i * 128, k = e / (HD / 16), c = e % (HD / 16), key = key_ids[k];
            uint4 w = make_uint4(0u, 0u, 0u, 0u);
            float s = 0.0f;
            if (key >= 0) {
                const long long page = PAGED ? key_page[k] : 0;
                const long long slot = PAGED ? static_cast<long long>(key_slot[k]) : static_cast<long long>(key) * nkv + hk;
                const unsigned char* krow = kc + page + slot * KS;
                w = *reinterpret_cast<const uint4*>((pass == 0 ? krow : vc + page + slot * HD) + 16 * c);
                s = *reinterpret_cast<const float*>(krow + HD + 4 * pass);
            }
            *reinterpret_cast<uint4*>(&tiles[k][16 * c]) = kv8_widen8(w.x, w.y, s);
            *reinterpret_cast<uint4*>(&tiles[k][16 * c + 8]) = kv8_widen8(w.z, w.w, s);
        }
        qmm_frag::commit();  // the group holding the queries' copies (the first call), then an empty one
}

// fn_attn_prep[_media]_kv8 write e4m3 rows; the reads widen to bf16 exactly, the bf16 kernels' arguments.
extern "C" __global__ void __launch_bounds__(256) fn_attn_prep_kv8(const __nv_bfloat16* __restrict__ P, const int* __restrict__ POS0,
                                                               const float* __restrict__ QW, const float* __restrict__ KW,
                                                               const float* __restrict__ IW, const float* __restrict__ INV,
                                                               __nv_bfloat16* __restrict__ Q, unsigned char* __restrict__ KC,
                                                               unsigned char* __restrict__ VC, __nv_bfloat16* __restrict__ IQ,
                                                               __nv_bfloat16* __restrict__ IKC, float eps, int PW, int NQ, int NKV,
                                                               int NI, int IHD, int HALF) {
    fn_attn_prep_body<false, true>(P, POS0, QW, KW, IW, INV, Q, reinterpret_cast<__nv_bfloat16*>(KC), reinterpret_cast<__nv_bfloat16*>(VC), IQ, IKC, eps, PW, NQ, NKV, NI, IHD, HALF, nullptr, 0, 0, Pg{});
}


// fn_attn_prep_media into fp8 caches: the same grid and arguments as fn_attn_prep_media's.
extern "C" __global__ void __launch_bounds__(256) fn_attn_prep_media_kv8(const __nv_bfloat16* __restrict__ P, const int* __restrict__ POS0,
                                                               const float* __restrict__ QW, const float* __restrict__ KW,
                                                               const float* __restrict__ IW, const float* __restrict__ INV,
                                                               __nv_bfloat16* __restrict__ Q, unsigned char* __restrict__ KC,
                                                               unsigned char* __restrict__ VC, __nv_bfloat16* __restrict__ IQ,
                                                               __nv_bfloat16* __restrict__ IKC, float eps, int PW, int NQ, int NKV,
                                                               int NI, int IHD, int HALF, const int* rope3, int n, int delta) {
    fn_attn_prep_body<false, true>(P, POS0, QW, KW, IW, INV, Q, reinterpret_cast<__nv_bfloat16*>(KC), reinterpret_cast<__nv_bfloat16*>(VC), IQ, IKC, eps, PW, NQ, NKV, NI, IHD, HALF, rope3, n, delta, Pg{});
}

// fn_attn_chunks_one over fp8 caches: KC [cap, HK, KS] and VC [cap, HK, HD] bytes; every other argument the same.
extern "C" __global__ void __launch_bounds__(128) fn_attn_chunks_kv8(const __nv_bfloat16* __restrict__ Q, const unsigned char* __restrict__ KC,
                                                                     const unsigned char* __restrict__ VC, const int* __restrict__ POS0,
                                                                     float* __restrict__ PO, float* __restrict__ PM, float* __restrict__ PL,
                                                                     const int* __restrict__ IDS, const int* __restrict__ NKR,
                                                                     const int* __restrict__ SPR, int H, int HK, int G, int CH, int NCH,
                                                                     float SCALE, int IDW, int QSA) {
    attn_chunks<1, true, false, false, true>(Q, reinterpret_cast<const __nv_bfloat16*>(KC), reinterpret_cast<const __nv_bfloat16*>(VC), POS0, PO, PM, PL,
                                             IDS, NKR, SPR, H, HK, G, CH, NCH, SCALE, IDW, QSA);
}

// fn_attn_fused over fp8 caches.
extern "C" __global__ void __launch_bounds__(128) fn_attn_fused_kv8(const __nv_bfloat16* __restrict__ Q, const unsigned char* __restrict__ KC,
                                                                    const unsigned char* __restrict__ VC, const int* __restrict__ POS0,
                                                                    float* __restrict__ OUT, const int* __restrict__ IDS, const int* __restrict__ NKR,
                                                                    const int* __restrict__ SPR, int H, int HK, int G, int CH,
                                                                    float SCALE, int IDW, int QSA) {
    attn_chunks<1, true, true, false, true>(Q, reinterpret_cast<const __nv_bfloat16*>(KC), reinterpret_cast<const __nv_bfloat16*>(VC), POS0, OUT, nullptr,
                                            nullptr, IDS, NKR, SPR, H, HK, G, CH, 1, SCALE, IDW, QSA);
}

// fn_attn_prep_kv8 and fn_attn_prep_media_kv8 through a stream's page table: the same rows at their pages' slots.
extern "C" __global__ void __launch_bounds__(256) fn_attn_prep_kv8_paged(const __nv_bfloat16* __restrict__ P, const int* __restrict__ POS0,
                                                                     const float* __restrict__ QW, const float* __restrict__ KW,
                                                                     const float* __restrict__ IW, const float* __restrict__ INV,
                                                                     __nv_bfloat16* __restrict__ Q, unsigned char* __restrict__ KC,
                                                                     unsigned char* __restrict__ VC, __nv_bfloat16* __restrict__ IQ,
                                                                     __nv_bfloat16* __restrict__ IKC, float eps, int PW, int NQ, int NKV,
                                                                     int NI, int IHD, int HALF, Pg pg) {
    fn_attn_prep_body<true, true>(P, POS0, QW, KW, IW, INV, Q, reinterpret_cast<__nv_bfloat16*>(KC), reinterpret_cast<__nv_bfloat16*>(VC), IQ, IKC, eps, PW, NQ, NKV, NI, IHD, HALF, nullptr, 0, 0, pg);
}

extern "C" __global__ void __launch_bounds__(256) fn_attn_prep_media_kv8_paged(const __nv_bfloat16* __restrict__ P, const int* __restrict__ POS0,
                                                                           const float* __restrict__ QW, const float* __restrict__ KW,
                                                                           const float* __restrict__ IW, const float* __restrict__ INV,
                                                                           __nv_bfloat16* __restrict__ Q, unsigned char* __restrict__ KC,
                                                                           unsigned char* __restrict__ VC, __nv_bfloat16* __restrict__ IQ,
                                                                           __nv_bfloat16* __restrict__ IKC, float eps, int PW, int NQ, int NKV,
                                                                           int NI, int IHD, int HALF, const int* rope3, int n, int delta, Pg pg) {
    fn_attn_prep_body<true, true>(P, POS0, QW, KW, IW, INV, Q, reinterpret_cast<__nv_bfloat16*>(KC), reinterpret_cast<__nv_bfloat16*>(VC), IQ, IKC, eps, PW, NQ, NKV, NI, IHD, HALF, rope3, n, delta, pg);
}

// fn_attn_chunks_kv8 and fn_attn_fused_kv8 through a stream's page table: KC and VC are page 0's key and value parts.
extern "C" __global__ void __launch_bounds__(128) fn_attn_chunks_kv8_paged(const __nv_bfloat16* __restrict__ Q, const unsigned char* __restrict__ KC,
                                                                           const unsigned char* __restrict__ VC, const int* __restrict__ POS0,
                                                                           float* __restrict__ PO, float* __restrict__ PM, float* __restrict__ PL,
                                                                           const int* __restrict__ IDS, const int* __restrict__ NKR,
                                                                           const int* __restrict__ SPR, int H, int HK, int G, int CH, int NCH,
                                                                           float SCALE, int IDW, int QSA, Pg pg) {
    attn_chunks<1, true, false, true, true>(Q, reinterpret_cast<const __nv_bfloat16*>(KC), reinterpret_cast<const __nv_bfloat16*>(VC), POS0, PO, PM, PL,
                                            IDS, NKR, SPR, H, HK, G, CH, NCH, SCALE, IDW, QSA, pg);
}

extern "C" __global__ void __launch_bounds__(128) fn_attn_fused_kv8_paged(const __nv_bfloat16* __restrict__ Q, const unsigned char* __restrict__ KC,
                                                                          const unsigned char* __restrict__ VC, const int* __restrict__ POS0,
                                                                          float* __restrict__ OUT, const int* __restrict__ IDS, const int* __restrict__ NKR,
                                                                          const int* __restrict__ SPR, int H, int HK, int G, int CH,
                                                                          float SCALE, int IDW, int QSA, Pg pg) {
    attn_chunks<1, true, true, true, true>(Q, reinterpret_cast<const __nv_bfloat16*>(KC), reinterpret_cast<const __nv_bfloat16*>(VC), POS0, OUT, nullptr,
                                           nullptr, IDS, NKR, SPR, H, HK, G, CH, 1, SCALE, IDW, QSA, pg);
}
}  // namespace fn_attn
