/*
 * Portable C kernels.
 *
 * This file is compiled twice:
 *   scalar  : -O3 with all compiler vectorisation disabled -> "just good C"
 *   autovec : -O3 -march=native with reassociation allowed so the compiler
 *             can vectorise the dot-product reductions on its own.
 *
 * The loops are written in the cache-friendly order (unit stride innermost)
 * and operate on contiguous padded rows, but contain no intrinsics.
 */
#include "nn.h"
#include <math.h>

#if defined(_MSC_VER)
#define restrict __restrict
#endif

#ifndef NN_KNAME
#define NN_KNAME scalar
#endif
#ifndef NN_KDESC
#define NN_KDESC "plain C, contiguous batched GEMMs, no SIMD"
#endif

#define CAT2(a, b) a##b
#define CAT(a, b) CAT2(a, b)
#define KN(x) CAT(CAT(NN_KNAME, _), x)
#define STR2(x) #x
#define STR(x) STR2(x)

static void KN(fwd)(int B, int n, int kp, const float* restrict A, int lda, const float* restrict W, int ldw,
	const float* restrict bias, float* restrict Out, int ldo) {
	for (int i = 0; i < B; i++) {
		const float* a = A + (size_t)i * lda;
		float* o = Out + (size_t)i * ldo;
		for (int j = 0; j < n; j++) {
			const float* w = W + (size_t)j * ldw;
			float s = 0.0f;
			for (int c = 0; c < kp; c++) s += a[c] * w[c];
			o[j] = 1.0f / (1.0f + expf(-(s + bias[j])));
		}
		for (int j = n; j < ldo; j++) o[j] = 0.0f;
	}
}

static void KN(bwd)(int B, int n, int kp, const float* restrict D, int ldd, const float* restrict W, int ldw,
	const float* restrict Ap, int ldap, float* restrict Dp, int lddp) {
	for (int i = 0; i < B; i++) {
		const float* d = D + (size_t)i * ldd;
		float* dp = Dp + (size_t)i * lddp;
		const float* ap = Ap + (size_t)i * ldap;
		for (int c = 0; c < kp; c++) dp[c] = 0.0f;
		for (int j = 0; j < n; j++) {
			const float dj = d[j];
			const float* w = W + (size_t)j * ldw;
			for (int c = 0; c < kp; c++) dp[c] += dj * w[c];
		}
		for (int c = 0; c < kp; c++) dp[c] *= ap[c] * (1.0f - ap[c]);
	}
}

static void KN(upd)(int B, int n, int kp, const float* restrict D, int ldd, const float* restrict A, int lda,
	float* restrict W, int ldw) {
	for (int j = 0; j < n; j++) {
		float* w = W + (size_t)j * ldw;
		for (int i = 0; i < B; i++) {
			const float dij = D[(size_t)i * ldd + j];
			const float* a = A + (size_t)i * lda;
			for (int c = 0; c < kp; c++) w[c] += dij * a[c];
		}
	}
}

const nn_kernels CAT(nn_kernels_, NN_KNAME) = {
	STR(NN_KNAME), NN_KDESC, NULL, KN(fwd), KN(bwd), KN(upd), NULL,
};
