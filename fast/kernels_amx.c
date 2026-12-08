/*
 * Intel AMX (Advanced Matrix Extensions) kernels -- Sapphire Rapids and later.
 *
 * AMX adds eight 1 KB "tile" registers and a matrix unit that computes
 *     C[16x16 fp32] += A[16x32 bf16] * B[32x16 bf16]
 * in a single instruction (TDPBF16PS): 16,384 FLOPs, versus 32 for an
 * AVX-512 FMA.
 *
 * Mixed precision: weights, biases, activations and accumulation stay fp32;
 * only the GEMM *inputs* are rounded to bfloat16 (8-bit mantissa) on the fly.
 * Results therefore differ from the fp32 backends by ~1e-3 relative, so this
 * backend is validated on training accuracy, not bit-closeness.
 *
 * Every product is expressed as C = A * B with
 *   A : M x K bf16, row-major (K padded to 32)
 *   B : K x N bf16, packed per 32x16 tile in "VNNI" order (pairs of K rows
 *       interleaved), which is what TDPBF16PS consumes,
 * and M, N padded to multiples of 32 so the 2x2 tile micro-kernel needs no
 * edge handling.  The packing routines and epilogues use AVX-512.
 */
#include <immintrin.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#include "nn.h"

#if defined(__linux__)
#include <sys/syscall.h>
#include <unistd.h>
#define ARCH_REQ_XCOMP_PERM 0x1023
#define XFEATURE_XTILEDATA 18
#endif

typedef uint16_t bf16;

#define RUP(x, m) (((x) + (m) - 1) / (m) * (m))

/* ------------------------------------------------------------ availability */

static int amx_available(void) {
	static int cached = -1;
	if (cached >= 0) return cached;
	cached = 0;
#if defined(__linux__) && defined(__GNUC__)
	__builtin_cpu_init();
	if (!__builtin_cpu_supports("amx-bf16") || !__builtin_cpu_supports("amx-tile") ||
		!__builtin_cpu_supports("avx512bf16") || !__builtin_cpu_supports("avx512bw"))
		return 0;
	/* Linux only grants the 8 KB of tile state to processes that ask for it */
	if (syscall(SYS_arch_prctl, ARCH_REQ_XCOMP_PERM, XFEATURE_XTILEDATA) != 0) return 0;
	cached = 1;
#endif
	return cached;
}

/* ------------------------------------------------------------- scratch */

static __thread struct {
	bf16* a;
	size_t a_cap;
	bf16* b;
	size_t b_cap;
	float* c;
	size_t c_cap;
} scr;

static void* grow(void** p, size_t* cap, size_t bytes) {
	if (bytes > *cap) {
		nn_free(*p);
		*cap = bytes * 2;
		*p = nn_alloc(*cap);
	}
	return *p;
}
#define SCRATCH(field, bytes) grow((void**)&scr.field, &scr.field##_cap, (bytes))

/* ------------------------------------------------------------ conversions */

/* 32 floats -> 32 bf16 (round to nearest even) */
static inline __m512i cvt32(const float* p) {
	return (__m512i)_mm512_cvtne2ps_pbh(_mm512_loadu_ps(p + 16), _mm512_loadu_ps(p));
}
static inline __m256i cvt16(const float* p) { return (__m256i)_mm512_cvtneps_pbh(_mm512_loadu_ps(p)); }

/* rows x cols fp32 (ld) -> rows_p x cols_p bf16 (zero padded), row-major */
static void to_bf16_rows(const float* src, int ld, int rows, int cols, bf16* dst, int rows_p, int cols_p) {
	for (int i = 0; i < rows_p; i++) {
		bf16* d = dst + (size_t)i * cols_p;
		if (i >= rows) {
			memset(d, 0, sizeof(bf16) * cols_p);
			continue;
		}
		const float* s = src + (size_t)i * ld;
		int c = 0;
		for (; c + 32 <= cols; c += 32) _mm512_storeu_si512(d + c, cvt32(s + c));
		for (; c < cols_p; c++) {
			float v = c < cols ? s[c] : 0.0f;
			__m128bh h = _mm_cvtneps_pbh(_mm_set1_ps(v));
			d[c] = (bf16)_mm_extract_epi16((__m128i)h, 0);
		}
	}
}

/*
 * Pack B (logical K x N, B[k][n] = src[k*ld + n], k < K, n < N, zero outside)
 * into VNNI tiles: tile (kb, nb) row r holds, for c = 0..15,
 * the pair (B[kb*32 + 2r][nb*16 + c], B[kb*32 + 2r + 1][nb*16 + c]).
 */
static void pack_b_rows(const float* src, int ld, int K, int N, bf16* dst, int Kp, int Np) {
	const int KB = Kp / 32, NB = Np / 16;
	for (int kb = 0; kb < KB; kb++)
		for (int r = 0; r < 16; r++) {
			const int k0 = kb * 32 + 2 * r, k1 = k0 + 1;
			for (int nb = 0; nb < NB; nb++) {
				bf16* d = dst + ((size_t)nb * KB + kb) * 512 + r * 32;
				const int n0 = nb * 16;
				if (n0 + 16 <= N && k1 < K) {
					__m512i lo = _mm512_cvtepu16_epi32(cvt16(src + (size_t)k0 * ld + n0));
					__m512i hi = _mm512_slli_epi32(_mm512_cvtepu16_epi32(cvt16(src + (size_t)k1 * ld + n0)), 16);
					_mm512_storeu_si512(d, _mm512_or_si512(lo, hi));
				}
				else {
					float t0[16], t1[16];
					for (int c = 0; c < 16; c++) {
						t0[c] = (k0 < K && n0 + c < N) ? src[(size_t)k0 * ld + n0 + c] : 0.0f;
						t1[c] = (k1 < K && n0 + c < N) ? src[(size_t)k1 * ld + n0 + c] : 0.0f;
					}
					__m512i lo = _mm512_cvtepu16_epi32(cvt16(t0));
					__m512i hi = _mm512_slli_epi32(_mm512_cvtepu16_epi32(cvt16(t1)), 16);
					_mm512_storeu_si512(d, _mm512_or_si512(lo, hi));
				}
			}
		}
}

/* 16x16 transpose of 32-bit elements held in r[0..15] */
static inline void transpose16(__m512i r[16]) {
	__m512i t[16];
	for (int i = 0; i < 16; i += 2) {
		t[i] = _mm512_unpacklo_epi32(r[i], r[i + 1]);
		t[i + 1] = _mm512_unpackhi_epi32(r[i], r[i + 1]);
	}
	for (int i = 0; i < 16; i += 4) {
		r[i] = _mm512_unpacklo_epi64(t[i], t[i + 2]);
		r[i + 1] = _mm512_unpackhi_epi64(t[i], t[i + 2]);
		r[i + 2] = _mm512_unpacklo_epi64(t[i + 1], t[i + 3]);
		r[i + 3] = _mm512_unpackhi_epi64(t[i + 1], t[i + 3]);
	}
	for (int i = 0; i < 4; i++) {
		t[i] = _mm512_shuffle_i32x4(r[i], r[i + 4], 0x88);
		t[i + 4] = _mm512_shuffle_i32x4(r[i], r[i + 4], 0xdd);
		t[i + 8] = _mm512_shuffle_i32x4(r[i + 8], r[i + 12], 0x88);
		t[i + 12] = _mm512_shuffle_i32x4(r[i + 8], r[i + 12], 0xdd);
	}
	for (int i = 0; i < 4; i++) {
		r[i] = _mm512_shuffle_i32x4(t[i], t[i + 8], 0x88);
		r[i + 8] = _mm512_shuffle_i32x4(t[i], t[i + 8], 0xdd);
		r[i + 4] = _mm512_shuffle_i32x4(t[i + 4], t[i + 12], 0x88);
		r[i + 12] = _mm512_shuffle_i32x4(t[i + 4], t[i + 12], 0xdd);
	}
}

/*
 * Pack B = W^T (logical K x N with B[k][n] = W[n*ld + k], n < N rows of W).
 * For a fixed n, the VNNI pair (k, k+1) is two adjacent bf16 in W's row,
 * i.e. one 32-bit element; a tile is therefore a 16x16 transpose of 32-bit
 * elements taken from 16 rows of the bf16-converted W.
 */
static void pack_b_transposed(const float* W, int ld, int K, int N, bf16* dst, int Kp, int Np) {
	const int KB = Kp / 32, NB = Np / 16;
	for (int nb = 0; nb < NB; nb++)
		for (int kb = 0; kb < KB; kb++) {
			__m512i r[16];
			for (int c = 0; c < 16; c++) {
				const int n = nb * 16 + c, k0 = kb * 32;
				if (n < N && k0 + 32 <= K) r[c] = cvt32(W + (size_t)n * ld + k0);
				else if (n < N) {
					float t[32];
					for (int k = 0; k < 32; k++) t[k] = k0 + k < K ? W[(size_t)n * ld + k0 + k] : 0.0f;
					r[c] = cvt32(t);
				}
				else r[c] = _mm512_setzero_si512();
			}
			/* r[c] = row n=c: 16 x (k pair) 32-bit elements; tile wants row = k pair */
			transpose16(r);
			bf16* d = dst + ((size_t)nb * KB + kb) * 512;
			for (int i = 0; i < 16; i++) _mm512_storeu_si512(d + i * 32, r[i]);
		}
}

/* ------------------------------------------------------------ AMX GEMM */

typedef struct {
	uint8_t palette_id;
	uint8_t start_row;
	uint8_t reserved[14];
	uint16_t colsb[16];
	uint8_t rows[16];
} __attribute__((packed, aligned(64))) tilecfg;

static void amx_config(void) {
	tilecfg cfg;
	memset(&cfg, 0, sizeof cfg);
	cfg.palette_id = 1;
	for (int t = 0; t < 8; t++) {
		cfg.rows[t] = 16;
		cfg.colsb[t] = 64;
	}
	_tile_loadconfig(&cfg);
}

/* C (Mp x Np, ldc) = A (Mp x Kp bf16 row-major) * Bpacked; Mp, Np multiples of 32 */
static void amx_gemm_block(int i0, int j0, int Kp, const bf16* A, const bf16* Bp, int NB, float* C, int ldc) {
	const int KB = Kp / 32;
	const int nb0 = j0 / 16;
	_tile_zero(0);
	_tile_zero(1);
	_tile_zero(2);
	_tile_zero(3);
	for (int kb = 0; kb < KB; kb++) {
		_tile_loadd(4, A + (size_t)i0 * Kp + kb * 32, Kp * 2);
		_tile_loadd(5, A + (size_t)(i0 + 16) * Kp + kb * 32, Kp * 2);
		_tile_loadd(6, Bp + ((size_t)nb0 * KB + kb) * 512, 64);
		_tile_loadd(7, Bp + ((size_t)(nb0 + 1) * KB + kb) * 512, 64);
		_tile_dpbf16ps(0, 4, 6);
		_tile_dpbf16ps(1, 4, 7);
		_tile_dpbf16ps(2, 5, 6);
		_tile_dpbf16ps(3, 5, 7);
	}
	_tile_stored(0, C + (size_t)i0 * ldc + j0, ldc * 4);
	_tile_stored(1, C + (size_t)i0 * ldc + j0 + 16, ldc * 4);
	_tile_stored(2, C + (size_t)(i0 + 16) * ldc + j0, ldc * 4);
	_tile_stored(3, C + (size_t)(i0 + 16) * ldc + j0 + 16, ldc * 4);
	(void)NB;
}

static void amx_gemm(int Mp, int Np, int Kp, const bf16* A, const bf16* Bp, float* C, int ldc) {
	const int MB = Mp / 32, NBB = Np / 32, NB = Np / 16;
	const long work = (long)Mp * Np * Kp;
	if (nn_threads > 1 && work >= 8000000L) {
#pragma omp parallel
		{
			amx_config();
#pragma omp for schedule(static)
			for (int t = 0; t < MB * NBB; t++)
				amx_gemm_block((t % MB) * 32, (t / MB) * 32, Kp, A, Bp, NB, C, ldc);
			_tile_release();
		}
	}
	else {
		amx_config();
		for (int t = 0; t < MB * NBB; t++) amx_gemm_block((t % MB) * 32, (t / MB) * 32, Kp, A, Bp, NB, C, ldc);
		_tile_release();
	}
}

/* ---------------------------------------------------------- epilogues */

static inline __m512 exp512(__m512 x) {
	x = _mm512_min_ps(_mm512_max_ps(x, _mm512_set1_ps(-87.3f)), _mm512_set1_ps(88.3f));
	__m512 fx = _mm512_roundscale_ps(_mm512_mul_ps(x, _mm512_set1_ps(1.44269504088896341f)),
		_MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
	x = _mm512_fnmadd_ps(fx, _mm512_set1_ps(0.693359375f), x);
	x = _mm512_fnmadd_ps(fx, _mm512_set1_ps(-2.12194440e-4f), x);
	__m512 p = _mm512_set1_ps(1.9875691500E-4f);
	p = _mm512_fmadd_ps(p, x, _mm512_set1_ps(1.3981999507E-3f));
	p = _mm512_fmadd_ps(p, x, _mm512_set1_ps(8.3334519073E-3f));
	p = _mm512_fmadd_ps(p, x, _mm512_set1_ps(4.1665795894E-2f));
	p = _mm512_fmadd_ps(p, x, _mm512_set1_ps(1.6666665459E-1f));
	p = _mm512_fmadd_ps(p, x, _mm512_set1_ps(5.0000001201E-1f));
	p = _mm512_fmadd_ps(p, _mm512_mul_ps(x, x), _mm512_add_ps(x, _mm512_set1_ps(1.0f)));
	return _mm512_scalef_ps(p, fx);
}

/* ------------------------------------------------------------- kernels */

static void amx_fwd(int B, int n, int kp, const float* A, int lda, const float* W, int ldw, const float* bias,
	float* Out, int ldo) {
	const int Mp = RUP(B, 32), Np = RUP(n, 32), Kp = RUP(kp, 32);
	bf16* a = SCRATCH(a, sizeof(bf16) * (size_t)Mp * Kp);
	bf16* b = SCRATCH(b, sizeof(bf16) * (size_t)Kp * Np);
	float* c = SCRATCH(c, sizeof(float) * (size_t)Mp * Np);
	to_bf16_rows(A, lda, B, kp, a, Mp, Kp);
	pack_b_transposed(W, ldw, kp, n, b, Kp, Np);
	amx_gemm(Mp, Np, Kp, a, b, c, Np);
	const __m512 one = _mm512_set1_ps(1.0f);
	for (int i = 0; i < B; i++) {
		float* o = Out + (size_t)i * ldo;
		const float* z = c + (size_t)i * Np;
		for (int j = 0; j < ldo; j += 16) {
			__m512 v = _mm512_add_ps(_mm512_loadu_ps(z + j), _mm512_loadu_ps(bias + j));
			v = _mm512_div_ps(one, _mm512_add_ps(one, exp512(_mm512_sub_ps(_mm512_setzero_ps(), v))));
			_mm512_storeu_ps(o + j, v);
		}
		for (int j = n; j < ldo; j++) o[j] = 0.0f;
	}
}

static void amx_bwd(int B, int n, int kp, const float* D, int ldd, const float* W, int ldw, const float* Ap, int ldap,
	float* Dp, int lddp) {
	const int Mp = RUP(B, 32), Np = RUP(kp, 32), Kp = RUP(n, 32);
	bf16* a = SCRATCH(a, sizeof(bf16) * (size_t)Mp * Kp);
	bf16* b = SCRATCH(b, sizeof(bf16) * (size_t)Kp * Np);
	float* c = SCRATCH(c, sizeof(float) * (size_t)Mp * Np);
	to_bf16_rows(D, ldd, B, n, a, Mp, Kp);
	pack_b_rows(W, ldw, n, kp, b, Kp, Np);
	amx_gemm(Mp, Np, Kp, a, b, c, Np);
	const __m512 one = _mm512_set1_ps(1.0f);
	for (int i = 0; i < B; i++)
		for (int j = 0; j < kp; j += 16) {
			__m512 av = _mm512_loadu_ps(Ap + (size_t)i * ldap + j);
			__m512 v = _mm512_mul_ps(_mm512_loadu_ps(c + (size_t)i * Np + j), _mm512_mul_ps(av, _mm512_sub_ps(one, av)));
			_mm512_storeu_ps(Dp + (size_t)i * lddp + j, v);
		}
}

static void amx_upd(int B, int n, int kp, const float* D, int ldd, const float* A, int lda, float* W, int ldw) {
	const int Mp = RUP(n, 32), Np = RUP(kp, 32), Kp = RUP(B, 32);
	bf16* a = SCRATCH(a, sizeof(bf16) * (size_t)Mp * Kp);
	bf16* b = SCRATCH(b, sizeof(bf16) * (size_t)Kp * Np);
	float* c = SCRATCH(c, sizeof(float) * (size_t)Mp * Np);
	/* A operand = D^T (n x B): small, transpose while converting */
	for (int j = 0; j < Mp; j++) {
		float row[Kp];
		for (int i = 0; i < Kp; i++) row[i] = (j < n && i < B) ? D[(size_t)i * ldd + j] : 0.0f;
		for (int i = 0; i < Kp; i += 32) _mm512_storeu_si512(a + (size_t)j * Kp + i, cvt32(row + i));
	}
	pack_b_rows(A, lda, B, kp, b, Kp, Np);
	amx_gemm(Mp, Np, Kp, a, b, c, Np);
	for (int j = 0; j < n; j++)
		for (int k = 0; k < kp; k += 16) {
			float* w = W + (size_t)j * ldw + k;
			_mm512_storeu_ps(w, _mm512_add_ps(_mm512_loadu_ps(w), _mm512_loadu_ps(c + (size_t)j * Np + k)));
		}
}

const nn_kernels nn_kernels_amx = {
	"amx", "Intel AMX bf16 tiles (mixed precision: bf16 GEMM inputs, fp32 accumulate/weights)",
	amx_available, amx_fwd, amx_bwd, amx_upd, NULL, 1e-2f,
};
