/* AVX2 + FMA kernels: 16 ymm registers, 8 floats per vector. */
#include <immintrin.h>
#include "nn.h"

#define NN_KNAME avx2
#define NN_KDESC "AVX2+FMA intrinsics, register-blocked 3x4/4x3/4x3 GEMM tiles"

static int avx2_available(void) {
#if defined(__GNUC__)
	__builtin_cpu_init();
	return __builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma");
#else
	return 1;
#endif
}
#define NN_KAVAILABLE avx2_available

#define VEC __m256
#define VW 8
#define vzero() _mm256_setzero_ps()
#define vload(p) _mm256_loadu_ps(p)
#define vstore(p, v) _mm256_storeu_ps((p), (v))
#define vset1(x) _mm256_set1_ps(x)
#define vadd _mm256_add_ps
#define vsub _mm256_sub_ps
#define vmul _mm256_mul_ps
#define vdiv _mm256_div_ps
#define vfma(a, b, c) _mm256_fmadd_ps((a), (b), (c))

static inline float vreduce(__m256 v) {
	__m128 s = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1));
	s = _mm_add_ps(s, _mm_movehl_ps(s, s));
	s = _mm_add_ss(s, _mm_movehdup_ps(s));
	return _mm_cvtss_f32(s);
}

#define NN_HAVE_VREDUCE4
static inline void vreduce4(__m256 a, __m256 b, __m256 c, __m256 d, float* out) {
	__m256 x = _mm256_add_ps(_mm256_unpacklo_ps(a, b), _mm256_unpackhi_ps(a, b));
	__m256 y = _mm256_add_ps(_mm256_unpacklo_ps(c, d), _mm256_unpackhi_ps(c, d));
	__m256 z = _mm256_add_ps(_mm256_shuffle_ps(x, y, 0x44), _mm256_shuffle_ps(x, y, 0xEE));
	_mm_storeu_ps(out, _mm_add_ps(_mm256_castps256_ps128(z), _mm256_extractf128_ps(z, 1)));
}

static inline __m256 vexp(__m256 x) {
	x = _mm256_min_ps(_mm256_max_ps(x, _mm256_set1_ps(-87.3f)), _mm256_set1_ps(88.3f));
	__m256 fx = _mm256_round_ps(_mm256_mul_ps(x, _mm256_set1_ps(1.44269504088896341f)),
		_MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
	x = _mm256_fnmadd_ps(fx, _mm256_set1_ps(0.693359375f), x);
	x = _mm256_fnmadd_ps(fx, _mm256_set1_ps(-2.12194440e-4f), x);
	__m256 p = _mm256_set1_ps(1.9875691500E-4f);
	p = _mm256_fmadd_ps(p, x, _mm256_set1_ps(1.3981999507E-3f));
	p = _mm256_fmadd_ps(p, x, _mm256_set1_ps(8.3334519073E-3f));
	p = _mm256_fmadd_ps(p, x, _mm256_set1_ps(4.1665795894E-2f));
	p = _mm256_fmadd_ps(p, x, _mm256_set1_ps(1.6666665459E-1f));
	p = _mm256_fmadd_ps(p, x, _mm256_set1_ps(5.0000001201E-1f));
	p = _mm256_fmadd_ps(p, _mm256_mul_ps(x, x), _mm256_add_ps(x, _mm256_set1_ps(1.0f)));
	__m256i e = _mm256_slli_epi32(_mm256_add_epi32(_mm256_cvtps_epi32(fx), _mm256_set1_epi32(127)), 23);
	return _mm256_mul_ps(p, _mm256_castsi256_ps(e));
}

#define NT_MR 3
#define NT_NR 4
#define NN_MR 4
#define NN_NC 3
#define TN_NR 4
#define TN_NC 3

#include "kernels_simd.inc"
