/* AVX-512F kernels: 32 zmm registers, 16 floats per vector. */
#include <immintrin.h>
#include "nn.h"

#define NN_KNAME avx512
#define NN_KDESC "AVX-512F intrinsics, register-blocked 4x6/4x4/6x4 GEMM tiles"

static int avx512_available(void) {
#if defined(__GNUC__)
	__builtin_cpu_init();
	return __builtin_cpu_supports("avx512f");
#else
	return 1;
#endif
}
#define NN_KAVAILABLE avx512_available

#define VEC __m512
#define VW 16
#define vzero() _mm512_setzero_ps()
#define vload(p) _mm512_loadu_ps(p)
#define vstore(p, v) _mm512_storeu_ps((p), (v))
#define vset1(x) _mm512_set1_ps(x)
#define vadd _mm512_add_ps
#define vsub _mm512_sub_ps
#define vmul _mm512_mul_ps
#define vdiv _mm512_div_ps
#define vfma(a, b, c) _mm512_fmadd_ps((a), (b), (c))
#define vreduce(v) _mm512_reduce_add_ps(v)

#define NN_HAVE_VREDUCE4
static inline void vreduce4(__m512 a, __m512 b, __m512 c, __m512 d, float* out) {
	__m512 x = _mm512_add_ps(_mm512_unpacklo_ps(a, b), _mm512_unpackhi_ps(a, b)); /* a b a b per lane */
	__m512 y = _mm512_add_ps(_mm512_unpacklo_ps(c, d), _mm512_unpackhi_ps(c, d)); /* c d c d */
	__m512 z = _mm512_add_ps(_mm512_shuffle_ps(x, y, 0x44), _mm512_shuffle_ps(x, y, 0xEE)); /* a b c d */
	__m256 h = _mm256_add_ps(_mm512_castps512_ps256(z), _mm256_castpd_ps(_mm512_extractf64x4_pd(_mm512_castps_pd(z), 1)));
	__m128 q = _mm_add_ps(_mm256_castps256_ps128(h), _mm256_extractf128_ps(h, 1));
	_mm_storeu_ps(out, q);
}

/* Cephes-style expf: range reduction + degree-5 polynomial, 2^n via scalef */
static inline __m512 vexp(__m512 x) {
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

#define NT_MR 4
#define NT_NR 6
#define NN_MR 4
#define NN_NC 4
#define TN_NR 6
#define TN_NC 4

#include "kernels_simd.inc"
