#include <cuda_runtime.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

#define H      255
#define GROUP  (2 * H + 1)
#define NINV   (H + 1)
#define BLOCK  128

typedef struct { uint32_t v[8]; } fe;

struct hit_t { uint32_t tid, group; int32_t j; uint32_t var; };

__constant__ fe       c_beta;
__constant__ fe       c_beta2;
__constant__ int      c_sfx_len;
__constant__ uint8_t  c_sfx[34];
__constant__ uint8_t  c_sfx_alt[34];
__constant__ int      c_rep;
__constant__ int      c_ndig;
__constant__ int      c_pfx_n;
__constant__ const uint32_t* c_pfx;

__device__ __constant__ uint32_t P[8] = {
    0xFFFFFC2F, 0xFFFFFFFE, 0xFFFFFFFF, 0xFFFFFFFF,
    0xFFFFFFFF, 0xFFFFFFFF, 0xFFFFFFFF, 0xFFFFFFFF};

__device__ __forceinline__ void reduce_once(uint32_t t[8]) {
    uint32_t u[8];
    uint64_t b = 0;
#pragma unroll
    for (int i = 0; i < 8; i++) {
        uint64_t d = (uint64_t)t[i] - P[i] - b;
        u[i] = (uint32_t)d;
        b = (d >> 63) & 1;
    }
    if (!b) {
#pragma unroll
        for (int i = 0; i < 8; i++) t[i] = u[i];
    }
}

__device__ __forceinline__ void add_pneg(uint32_t t[8], uint64_t mult) {
    uint64_t d = (uint64_t)t[0] + mult * 977;
    t[0] = (uint32_t)d; d >>= 32;
    d += (uint64_t)t[1] + mult;
    t[1] = (uint32_t)d; d >>= 32;
#pragma unroll
    for (int i = 2; i < 8; i++) { d += t[i]; t[i] = (uint32_t)d; d >>= 32; }
    if (d) {
        uint64_t e = (uint64_t)t[0] + 977;
        t[0] = (uint32_t)e; e >>= 32;
        e += (uint64_t)t[1] + 1;
        t[1] = (uint32_t)e; e >>= 32;
#pragma unroll
        for (int i = 2; i < 8; i++) { e += t[i]; t[i] = (uint32_t)e; e >>= 32; }
    }
}

__device__ __forceinline__ void fe_add(fe& r, const fe& a, const fe& b) {
    uint32_t t[8];
    uint64_t c = 0;
#pragma unroll
    for (int i = 0; i < 8; i++) { c += (uint64_t)a.v[i] + b.v[i]; t[i] = (uint32_t)c; c >>= 32; }
    if (c) add_pneg(t, 1); else reduce_once(t);
#pragma unroll
    for (int i = 0; i < 8; i++) r.v[i] = t[i];
}

__device__ __forceinline__ void fe_sub(fe& r, const fe& a, const fe& b) {
    uint32_t t[8];
    uint64_t br = 0;
#pragma unroll
    for (int i = 0; i < 8; i++) {
        uint64_t d = (uint64_t)a.v[i] - b.v[i] - br;
        t[i] = (uint32_t)d;
        br = (d >> 63) & 1;
    }
    if (br) {
        uint64_t c = 0;
#pragma unroll
        for (int i = 0; i < 8; i++) { c += (uint64_t)t[i] + P[i]; t[i] = (uint32_t)c; c >>= 32; }
    }
#pragma unroll
    for (int i = 0; i < 8; i++) r.v[i] = t[i];
}

__device__ __forceinline__ void fe_neg(fe& r, const fe& a) {
    fe z;
#pragma unroll
    for (int i = 0; i < 8; i++) z.v[i] = 0;
    fe_sub(r, z, a);
}

__device__ __forceinline__ void fe_mul(fe& r, const fe& a, const fe& b) {
    uint32_t t[16];
#pragma unroll
    for (int i = 0; i < 16; i++) t[i] = 0;
#pragma unroll
    for (int i = 0; i < 8; i++) {
        uint64_t c = 0;
#pragma unroll
        for (int j = 0; j < 8; j++) {
            c += (uint64_t)a.v[i] * b.v[j] + t[i + j];
            t[i + j] = (uint32_t)c;
            c >>= 32;
        }
        t[i + 8] = (uint32_t)c;
    }
    uint32_t s[8];
    uint64_t c = 0;
#pragma unroll
    for (int i = 0; i < 8; i++) {
        c += (uint64_t)t[i] + (uint64_t)t[8 + i] * 977;
        if (i > 0) c += t[7 + i];
        s[i] = (uint32_t)c;
        c >>= 32;
    }
    c += t[15];
    add_pneg(s, c);
    reduce_once(s);
#pragma unroll
    for (int i = 0; i < 8; i++) r.v[i] = s[i];
}

__device__ __forceinline__ void fe_sqr(fe& r, const fe& a) { fe_mul(r, a, a); }

__device__ __noinline__ void fe_sqr_n(fe& r, const fe& a, int n) {
    r = a;
    for (int i = 0; i < n; i++) fe_sqr(r, r);
}

__device__ __noinline__ void fe_inv(fe& r, const fe& a) {
    fe x2, x3, x6, x9, x11, x22, x44, x88, x176, x220, x223, t;
    fe_sqr(x2, a);          fe_mul(x2, x2, a);
    fe_sqr(x3, x2);         fe_mul(x3, x3, a);
    fe_sqr_n(x6, x3, 3);    fe_mul(x6, x6, x3);
    fe_sqr_n(x9, x6, 3);    fe_mul(x9, x9, x3);
    fe_sqr_n(x11, x9, 2);   fe_mul(x11, x11, x2);
    fe_sqr_n(x22, x11, 11); fe_mul(x22, x22, x11);
    fe_sqr_n(x44, x22, 22); fe_mul(x44, x44, x22);
    fe_sqr_n(x88, x44, 44); fe_mul(x88, x88, x44);
    fe_sqr_n(x176, x88, 88);fe_mul(x176, x176, x88);
    fe_sqr_n(x220, x176, 44);fe_mul(x220, x220, x44);
    fe_sqr_n(x223, x220, 3);fe_mul(x223, x223, x3);
    fe_sqr_n(t, x223, 23);  fe_mul(t, t, x22);
    fe_sqr_n(t, t, 5);      fe_mul(t, t, a);
    fe_sqr_n(t, t, 3);      fe_mul(t, t, x2);
    fe_sqr_n(t, t, 2);      fe_mul(r, t, a);
}

__device__ __constant__ uint64_t KRC[24] = {
    0x0000000000000001ULL, 0x0000000000008082ULL, 0x800000000000808aULL,
    0x8000000080008000ULL, 0x000000000000808bULL, 0x0000000080000001ULL,
    0x8000000080008081ULL, 0x8000000000008009ULL, 0x000000000000008aULL,
    0x0000000000000088ULL, 0x0000000080008009ULL, 0x000000008000000aULL,
    0x000000008000808bULL, 0x800000000000008bULL, 0x8000000000008089ULL,
    0x8000000000008003ULL, 0x8000000000008002ULL, 0x8000000000000080ULL,
    0x000000000000800aULL, 0x800000008000000aULL, 0x8000000080008081ULL,
    0x8000000000008080ULL, 0x0000000080000001ULL, 0x8000000080008008ULL};

#define ROTL64(x, n) (((x) << (n)) | ((x) >> (64 - (n))))

__device__ __forceinline__ void keccakf(uint64_t st[25]) {
    const int rotc[24] = {1, 3, 6, 10, 15, 21, 28, 36, 45, 55, 2, 14,
                          27, 41, 56, 8, 25, 43, 62, 18, 39, 61, 20, 44};
    const int piln[24] = {10, 7, 11, 17, 18, 3, 5, 16, 8, 21, 24, 4,
                          15, 23, 19, 13, 12, 2, 20, 14, 22, 9, 6, 1};
    uint64_t bc[5], t;
    for (int r = 0; r < 24; r++) {
#pragma unroll
        for (int i = 0; i < 5; i++)
            bc[i] = st[i] ^ st[i + 5] ^ st[i + 10] ^ st[i + 15] ^ st[i + 20];
#pragma unroll
        for (int i = 0; i < 5; i++) {
            t = bc[(i + 4) % 5] ^ ROTL64(bc[(i + 1) % 5], 1);
#pragma unroll
            for (int j = 0; j < 25; j += 5) st[j + i] ^= t;
        }
        t = st[1];
#pragma unroll
        for (int i = 0; i < 24; i++) {
            int j = piln[i];
            bc[0] = st[j];
            st[j] = ROTL64(t, rotc[i]);
            t = bc[0];
        }
#pragma unroll
        for (int j = 0; j < 25; j += 5) {
#pragma unroll
            for (int i = 0; i < 5; i++) bc[i] = st[j + i];
#pragma unroll
            for (int i = 0; i < 5; i++) st[j + i] ^= (~bc[(i + 1) % 5]) & bc[(i + 2) % 5];
        }
        st[0] ^= KRC[r];
    }
}

__device__ __constant__ uint32_t SK[64] = {
    0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5,
    0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174,
    0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da,
    0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967,
    0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85,
    0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070,
    0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
    0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2};

#define ROR32(x, n) __funnelshift_r((x), (x), (n))

__device__ __forceinline__ void sha256_block(uint32_t out[8], uint32_t w[16]) {
    uint32_t a = 0x6a09e667, b = 0xbb67ae85, c = 0x3c6ef372, d = 0xa54ff53a;
    uint32_t e = 0x510e527f, f = 0x9b05688c, g = 0x1f83d9ab, h = 0x5be0cd19;
#pragma unroll
    for (int i = 0; i < 64; i++) {
        uint32_t wi;
        if (i < 16) {
            wi = w[i];
        } else {
            uint32_t w15 = w[(i - 15) & 15], w2 = w[(i - 2) & 15];
            uint32_t s0 = ROR32(w15, 7) ^ ROR32(w15, 18) ^ (w15 >> 3);
            uint32_t s1 = ROR32(w2, 17) ^ ROR32(w2, 19) ^ (w2 >> 10);
            wi = w[i & 15] = w[i & 15] + s0 + w[(i - 7) & 15] + s1;
        }
        uint32_t S1 = ROR32(e, 6) ^ ROR32(e, 11) ^ ROR32(e, 25);
        uint32_t ch = (e & f) ^ (~e & g);
        uint32_t t1 = h + S1 + ch + SK[i] + wi;
        uint32_t S0 = ROR32(a, 2) ^ ROR32(a, 13) ^ ROR32(a, 22);
        uint32_t mj = (a & b) ^ (a & c) ^ (b & c);
        uint32_t t2 = S0 + mj;
        h = g; g = f; f = e; e = d + t1; d = c; c = b; b = a; a = t1 + t2;
    }
    out[0] = a + 0x6a09e667; out[1] = b + 0xbb67ae85; out[2] = c + 0x3c6ef372; out[3] = d + 0xa54ff53a;
    out[4] = e + 0x510e527f; out[5] = f + 0x9b05688c; out[6] = g + 0x1f83d9ab; out[7] = h + 0x5be0cd19;
}

__device__ __forceinline__ uint32_t bswap(uint32_t x) { return __byte_perm(x, 0, 0x0123); }

__device__ __forceinline__ bool le5(const uint32_t a[5], const uint32_t* b) {
#pragma unroll
    for (int i = 0; i < 5; i++) {
        uint32_t w = __ldg(b + i);
        if (a[i] != w) return a[i] < w;
    }
    return true;
}

__device__ __forceinline__ bool prefix_ok(const uint32_t a[5]) {
    const uint32_t* r = c_pfx;
    int n = c_pfx_n;
    if (!le5(a, r + 10 * (n - 1) + 5)) return false;
    int lo = 0, hi = n;
    while (hi - lo > 1) {
        int mid = (lo + hi) >> 1;
        uint32_t m[5];
#pragma unroll
        for (int i = 0; i < 5; i++) m[i] = __ldg(r + 10 * mid + i);
        bool a_lt_m = false;
#pragma unroll
        for (int i = 0; i < 5; i++) {
            if (a[i] != m[i]) { a_lt_m = a[i] < m[i]; break; }
        }
        if (a_lt_m) hi = mid; else lo = mid;
    }
    uint32_t m[5];
#pragma unroll
    for (int i = 0; i < 5; i++) m[i] = __ldg(r + 10 * lo + i);
#pragma unroll
    for (int i = 0; i < 5; i++) {
        if (a[i] != m[i]) { if (a[i] < m[i]) return false; break; }
    }
    return le5(a, r + 10 * lo + 5);
}

__device__ __noinline__ bool addr_matches(const fe& x, const fe& y) {
    uint64_t st[25];
#pragma unroll
    for (int j = 0; j < 4; j++) {
        st[j]     = ((uint64_t)bswap(x.v[6 - 2 * j]) << 32) | bswap(x.v[7 - 2 * j]);
        st[4 + j] = ((uint64_t)bswap(y.v[6 - 2 * j]) << 32) | bswap(y.v[7 - 2 * j]);
    }
    st[8] = 1;
#pragma unroll
    for (int j = 9; j < 25; j++) st[j] = 0;
    st[16] = 0x8000000000000000ULL;
    keccakf(st);

    uint32_t L5 = bswap((uint32_t)(st[1] >> 32));
    uint32_t L4 = bswap((uint32_t)st[2]);
    uint32_t L3 = bswap((uint32_t)(st[2] >> 32));
    uint32_t L2 = bswap((uint32_t)st[3]);
    uint32_t L1 = bswap((uint32_t)(st[3] >> 32));

    if (c_pfx_n) {
        uint32_t a[5] = {L5, L4, L3, L2, L1};
        if (!prefix_ok(a)) return false;
    }
    if (c_ndig == 0) return true;

    uint32_t w[16], h1[8], h2[8];
    w[0] = 0x41000000u | (L5 >> 8);
    w[1] = (L5 << 24) | (L4 >> 8);
    w[2] = (L4 << 24) | (L3 >> 8);
    w[3] = (L3 << 24) | (L2 >> 8);
    w[4] = (L2 << 24) | (L1 >> 8);
    w[5] = (L1 << 24) | 0x00800000u;
#pragma unroll
    for (int i = 6; i < 15; i++) w[i] = 0;
    w[15] = 21 * 8;
    sha256_block(h1, w);

#pragma unroll
    for (int i = 0; i < 8; i++) w[i] = h1[i];
    w[8] = 0x80000000u;
#pragma unroll
    for (int i = 9; i < 15; i++) w[i] = 0;
    w[15] = 32 * 8;
    sha256_block(h2, w);

    uint32_t n[7] = {0x41, L5, L4, L3, L2, L1, h2[0]};
    uint32_t first = 0;
    for (int k = 0; k < c_ndig; k++) {
        uint32_t rem = 0;
#pragma unroll
        for (int i = 0; i < 7; i++) {
            uint64_t cur = ((uint64_t)rem << 32) | n[i];
            uint32_t q = (uint32_t)(cur / 58);
            rem = (uint32_t)(cur - (uint64_t)q * 58);
            n[i] = q;
        }
        if (k < c_sfx_len && rem != c_sfx[k] && rem != c_sfx_alt[k]) return false;
        if (k < c_rep) {
            if (k == 0) { if (rem > 8) return false; first = rem; }
            else if (rem != first) return false;
        }
    }
    return true;
}

__device__ __forceinline__ void report(hit_t* hits, uint32_t* nhits, uint32_t maxhits,
                                       uint32_t tid, uint32_t g, int32_t j, uint32_t var) {
    uint32_t i = atomicAdd(nhits, 1);
    if (i < maxhits) { hit_t h = {tid, g, j, var}; hits[i] = h; }
}

__device__ __noinline__ void check6(const fe& x, const fe& y, hit_t* hits, uint32_t* nhits,
                                    uint32_t maxhits, uint32_t tid, uint32_t g, int32_t j) {
    fe ny, bx, b2x;
    fe_neg(ny, y);
    fe_mul(bx, x, c_beta);
    fe_mul(b2x, x, c_beta2);
    if (addr_matches(x, y))    report(hits, nhits, maxhits, tid, g, j, 0);
    if (addr_matches(x, ny))   report(hits, nhits, maxhits, tid, g, j, 1);
    if (addr_matches(bx, y))   report(hits, nhits, maxhits, tid, g, j, 2);
    if (addr_matches(bx, ny))  report(hits, nhits, maxhits, tid, g, j, 3);
    if (addr_matches(b2x, y))  report(hits, nhits, maxhits, tid, g, j, 4);
    if (addr_matches(b2x, ny)) report(hits, nhits, maxhits, tid, g, j, 5);
}

__global__ void __launch_bounds__(BLOCK)
k_search(fe* pts, const fe* __restrict__ tabx, const fe* __restrict__ taby, int groups,
         hit_t* hits, uint32_t* nhits, uint32_t maxhits, int nthreads) {
    uint32_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= (uint32_t)nthreads) return;

    fe cx = pts[2 * tid], cy = pts[2 * tid + 1];
    fe acc[NINV];

    for (int g = 0; g < groups; g++) {
        fe dx;
        fe_sub(acc[0], tabx[0], cx);
        for (int i = 1; i < NINV; i++) {
            fe_sub(dx, tabx[i], cx);
            fe_mul(acc[i], acc[i - 1], dx);
        }
        fe inv;
        fe_inv(inv, acc[NINV - 1]);

        check6(cx, cy, hits, nhits, maxhits, tid, g, 0);

        fe ncx, ncy;
        for (int i = NINV - 1; i >= 0; i--) {
            fe idx;
            if (i > 0) {
                fe_mul(idx, inv, acc[i - 1]);
                fe_sub(dx, tabx[i], cx);
                fe_mul(inv, inv, dx);
            } else {
                idx = inv;
            }
            fe qx = tabx[i], qy = taby[i];
            fe dy, lam, x3, y3, t;

            fe_sub(dy, qy, cy);
            fe_mul(lam, dy, idx);
            fe_sqr(x3, lam); fe_sub(x3, x3, cx); fe_sub(x3, x3, qx);
            fe_sub(t, cx, x3); fe_mul(y3, lam, t); fe_sub(y3, y3, cy);
            if (i == NINV - 1) { ncx = x3; ncy = y3; continue; }
            check6(x3, y3, hits, nhits, maxhits, tid, g, i + 1);

            fe_add(dy, qy, cy); fe_neg(dy, dy);
            fe_mul(lam, dy, idx);
            fe_sqr(x3, lam); fe_sub(x3, x3, cx); fe_sub(x3, x3, qx);
            fe_sub(t, cx, x3); fe_mul(y3, lam, t); fe_sub(y3, y3, cy);
            check6(x3, y3, hits, nhits, maxhits, tid, g, -(i + 1));
        }
        cx = ncx; cy = ncy;
    }
    pts[2 * tid] = cx;
    pts[2 * tid + 1] = cy;
}

static fe*       d_pts   = nullptr;
static fe*       d_tabx  = nullptr;
static fe*       d_taby  = nullptr;
static hit_t*    d_hits  = nullptr;
static uint32_t* d_nhits = nullptr;
static uint32_t* d_pfx   = nullptr;
static int       g_nthreads = 0;
static uint32_t  g_maxhits  = 0;
static char      g_err[256] = {0};

#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { \
    snprintf(g_err, sizeof g_err, "%s: %s", #x, cudaGetErrorString(e_)); return -1; } } while (0)

extern "C" {
const char* vg_last_error() { return g_err; }
int vg_group_size() { return GROUP; }
int vg_ninv() { return NINV; }

int vg_init(int device, int nthreads, uint32_t maxhits, const uint32_t* tab,
            const uint32_t* beta, const uint32_t* beta2, char* name, int name_len) {
    CK(cudaSetDevice(device));
    cudaDeviceProp prop;
    CK(cudaGetDeviceProperties(&prop, device));
    if (name && name_len > 0) {
        strncpy(name, prop.name, name_len - 1);
        name[name_len - 1] = 0;
    }
    g_nthreads = nthreads;
    g_maxhits = maxhits;
    CK(cudaMalloc(&d_pts, sizeof(fe) * 2 * (size_t)nthreads));
    CK(cudaMalloc(&d_tabx, sizeof(fe) * NINV));
    CK(cudaMalloc(&d_taby, sizeof(fe) * NINV));
    CK(cudaMalloc(&d_hits, sizeof(hit_t) * maxhits));
    CK(cudaMalloc(&d_nhits, sizeof(uint32_t)));
    CK(cudaMemcpy(d_tabx, tab, sizeof(fe) * NINV, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_taby, tab + 8 * NINV, sizeof(fe) * NINV, cudaMemcpyHostToDevice));
    CK(cudaMemcpyToSymbol(c_beta, beta, sizeof(fe)));
    CK(cudaMemcpyToSymbol(c_beta2, beta2, sizeof(fe)));
    return 0;
}

int vg_set_pattern(const uint8_t* sfx, const uint8_t* alt, int sfx_len, int rep) {
    if (sfx_len < 0 || sfx_len > 34 || rep < 0 || rep > 34) {
        snprintf(g_err, sizeof g_err, "pattern too long");
        return -1;
    }
    uint8_t buf[34] = {0}, abuf[34] = {0};
    if (sfx_len) { memcpy(buf, sfx, sfx_len); memcpy(abuf, alt, sfx_len); }
    CK(cudaMemcpyToSymbol(c_sfx_alt, abuf, sizeof abuf));
    int ndig = sfx_len > rep ? sfx_len : rep;
    CK(cudaMemcpyToSymbol(c_sfx, buf, sizeof buf));
    CK(cudaMemcpyToSymbol(c_sfx_len, &sfx_len, sizeof(int)));
    CK(cudaMemcpyToSymbol(c_rep, &rep, sizeof(int)));
    CK(cudaMemcpyToSymbol(c_ndig, &ndig, sizeof(int)));
    return 0;
}

int vg_set_prefix(const uint32_t* ranges, int n) {
    if (n < 0) { snprintf(g_err, sizeof g_err, "bad prefix range count"); return -1; }
    if (d_pfx) { CK(cudaFree(d_pfx)); d_pfx = nullptr; }
    if (n) {
        CK(cudaMalloc(&d_pfx, sizeof(uint32_t) * 10 * (size_t)n));
        CK(cudaMemcpy(d_pfx, ranges, sizeof(uint32_t) * 10 * (size_t)n, cudaMemcpyHostToDevice));
    }
    const uint32_t* p = d_pfx;
    CK(cudaMemcpyToSymbol(c_pfx, &p, sizeof p));
    CK(cudaMemcpyToSymbol(c_pfx_n, &n, sizeof(int)));
    return 0;
}

int vg_set_points(const uint32_t* pts, int first, int count) {
    CK(cudaMemcpy(d_pts + 2 * (size_t)first, pts, sizeof(fe) * 2 * (size_t)count,
                  cudaMemcpyHostToDevice));
    return 0;
}

int vg_run(int groups, uint32_t* hits_out, uint32_t* nhits_out) {
    CK(cudaMemset(d_nhits, 0, sizeof(uint32_t)));
    int blocks = (g_nthreads + BLOCK - 1) / BLOCK;
    k_search<<<blocks, BLOCK>>>(d_pts, d_tabx, d_taby, groups, d_hits, d_nhits, g_maxhits, g_nthreads);
    CK(cudaGetLastError());
    CK(cudaDeviceSynchronize());
    uint32_t n = 0;
    CK(cudaMemcpy(&n, d_nhits, sizeof n, cudaMemcpyDeviceToHost));
    *nhits_out = n;
    uint32_t m = n < g_maxhits ? n : g_maxhits;
    if (m) CK(cudaMemcpy(hits_out, d_hits, sizeof(hit_t) * m, cudaMemcpyDeviceToHost));
    return 0;
}

}
