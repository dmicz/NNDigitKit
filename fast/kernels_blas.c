/*
 * BLAS kernels: three sgemm calls per layer.
 *   Linux/Windows : OpenBLAS (or MKL / BLIS -- anything with a CBLAS interface)
 *   macOS         : Apple Accelerate, whose sgemm runs on the M-series AMX
 *                   matrix coprocessor.
 */
#include "nn.h"
#include <math.h>

#if defined(__APPLE__)
#define ACCELERATE_NEW_LAPACK
#include <Accelerate/Accelerate.h>
#define NN_BLAS_DESC "Apple Accelerate cblas_sgemm (AMX coprocessor on Apple Silicon)"
#else
#include <cblas.h>
#define NN_BLAS_DESC "CBLAS sgemm (OpenBLAS)"
#endif

#if defined(NN_OPENBLAS)
void openblas_set_num_threads(int);
#endif

static void blas_set_threads(int n) {
#if defined(NN_OPENBLAS)
	openblas_set_num_threads(n);
#else
	(void)n;
#endif
}

static void blas_fwd(int B, int n, int kp, const float* A, int lda, const float* W, int ldw,
	const float* bias, float* Out, int ldo) {
	cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans, B, n, kp, 1.0f, A, lda, W, ldw, 0.0f, Out, ldo);
	for (int i = 0; i < B; i++) {
		float* o = Out + (size_t)i * ldo;
		for (int j = 0; j < n; j++) o[j] = 1.0f / (1.0f + expf(-(o[j] + bias[j])));
		for (int j = n; j < ldo; j++) o[j] = 0.0f;
	}
}

static void blas_bwd(int B, int n, int kp, const float* D, int ldd, const float* W, int ldw,
	const float* Ap, int ldap, float* Dp, int lddp) {
	cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, B, kp, n, 1.0f, D, ldd, W, ldw, 0.0f, Dp, lddp);
	for (int i = 0; i < B; i++) {
		float* dp = Dp + (size_t)i * lddp;
		const float* ap = Ap + (size_t)i * ldap;
		for (int c = 0; c < kp; c++) dp[c] *= ap[c] * (1.0f - ap[c]);
	}
}

static void blas_upd(int B, int n, int kp, const float* D, int ldd, const float* A, int lda,
	float* W, int ldw) {
	cblas_sgemm(CblasRowMajor, CblasTrans, CblasNoTrans, n, kp, B, 1.0f, D, ldd, A, lda, 1.0f, W, ldw);
}

const nn_kernels nn_kernels_blas = {
	"blas", NN_BLAS_DESC, NULL, blas_fwd, blas_bwd, blas_upd, blas_set_threads,
};
