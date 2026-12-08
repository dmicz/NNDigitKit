/*
 * Register-blocked SIMD GEMM kernels, written once and instantiated per ISA.
 *
 * The including file must define:
 *   VEC, VW                              vector type and width in floats
 *   vzero() vload(p) vstore(p,v) vset1(x)
 *   vadd vsub vmul vdiv vfma(a,b,c)=a*b+c
 *   vreduce(v)  -> float horizontal sum
 *   vexp(v)
 *   NT_MR NT_NR   fwd  tile: rows of A x rows of W   (dot-product form)
 *   NN_MR NN_NC   bwd  tile: rows of D x vectors of columns
 *   TN_NR TN_NC   upd  tile: rows of W x vectors of columns
 *   NN_KNAME, NN_KDESC, NN_KAVAILABLE (function or NULL)
 *
 * All tile sizes must be <= 6.  Each tile function is force-inlined with
 * compile-time constant (mr, nr) so that the accumulator arrays are fully
 * promoted to registers; a switch dispatches edge tiles to specialised
 * copies.
 */
#include "nn.h"

#if defined(_MSC_VER)
#define FORCE_INLINE static __forceinline
#else
#define FORCE_INLINE static inline __attribute__((always_inline))
#endif

#define CAT2(a, b) a##b
#define CAT(a, b) CAT2(a, b)
#define KN(x) CAT(CAT(NN_KNAME, _), x)
#define STR2(x) #x
#define STR(x) STR2(x)

#define TMAX 6

/* Min work (MACs) before a kernel goes multi-threaded: ~8 us single-threaded.
 * Below this, team start-up, barriers and moving W/A between cores cost more
 * than the split saves (measured: 784-30-10 at batch 10 got 1.5x SLOWER). */
#ifndef NN_PAR_MIN_WORK
#define NN_PAR_MIN_WORK 1000000L
#endif

FORCE_INLINE VEC vsigmoid(VEC z) {
	const VEC one = vset1(1.0f);
	return vdiv(one, vadd(one, vexp(vsub(vzero(), z))));
}

/* ------------------------------------------------------------------ fwd
 * C[r][c] = dot(A[r, :kp], W[c, :kp])   (raw pre-activations)
 */
FORCE_INLINE void KN(nt_tile)(const int mr, const int nr, int kp, const float* A, int lda,
	const float* W, int ldw, float* C, int ldc) {
	VEC acc[TMAX][TMAX];
	for (int r = 0; r < mr; r++)
		for (int c = 0; c < nr; c++) acc[r][c] = vzero();
	for (int k = 0; k < kp; k += VW) {
		VEC a[TMAX];
		for (int r = 0; r < mr; r++) a[r] = vload(A + (size_t)r * lda + k);
		for (int c = 0; c < nr; c++) {
			VEC w = vload(W + (size_t)c * ldw + k);
			for (int r = 0; r < mr; r++) acc[r][c] = vfma(a[r], w, acc[r][c]);
		}
	}
	for (int r = 0; r < mr; r++) {
		int c = 0;
#ifdef NN_HAVE_VREDUCE4
		/* transpose-and-add: 4 horizontal sums for the price of ~1.5 */
		for (; c + 4 <= nr; c += 4)
			vreduce4(acc[r][c], acc[r][c + 1], acc[r][c + 2], acc[r][c + 3], C + (size_t)r * ldc + c);
#endif
		for (; c < nr; c++) C[(size_t)r * ldc + c] = vreduce(acc[r][c]);
	}
}

/* ------------------------------------------------------------------ bwd
 * Dp[r, cols] = (sum_j D[r][j] * W[j, cols]) * Ap (1 - Ap)
 */
FORCE_INLINE void KN(nn_tile)(const int mr, const int nc, int n, const float* D, int ldd,
	const float* W, int ldw, const float* Ap, int ldap, float* Dp, int lddp) {
	VEC acc[TMAX][TMAX];
	for (int r = 0; r < mr; r++)
		for (int v = 0; v < nc; v++) acc[r][v] = vzero();
	for (int j = 0; j < n; j++) {
		VEC w[TMAX];
		for (int v = 0; v < nc; v++) w[v] = vload(W + (size_t)j * ldw + v * VW);
		for (int r = 0; r < mr; r++) {
			VEC d = vset1(D[(size_t)r * ldd + j]);
			for (int v = 0; v < nc; v++) acc[r][v] = vfma(d, w[v], acc[r][v]);
		}
	}
	const VEC one = vset1(1.0f);
	for (int r = 0; r < mr; r++)
		for (int v = 0; v < nc; v++) {
			VEC a = vload(Ap + (size_t)r * ldap + v * VW);
			vstore(Dp + (size_t)r * lddp + v * VW, vmul(acc[r][v], vmul(a, vsub(one, a))));
		}
}

/* ------------------------------------------------------------------ upd
 * W[r, cols] += sum_i D[i][r] * A[i, cols]
 */
FORCE_INLINE void KN(tn_tile)(const int nr, const int nc, int B, const float* D, int ldd,
	const float* A, int lda, float* W, int ldw) {
	VEC acc[TMAX][TMAX];
	for (int r = 0; r < nr; r++)
		for (int v = 0; v < nc; v++) acc[r][v] = vload(W + (size_t)r * ldw + v * VW);
	for (int i = 0; i < B; i++) {
		VEC a[TMAX];
		for (int v = 0; v < nc; v++) a[v] = vload(A + (size_t)i * lda + v * VW);
		for (int r = 0; r < nr; r++) {
			VEC d = vset1(D[(size_t)i * ldd + r]);
			for (int v = 0; v < nc; v++) acc[r][v] = vfma(d, a[v], acc[r][v]);
		}
	}
	for (int r = 0; r < nr; r++)
		for (int v = 0; v < nc; v++) vstore(W + (size_t)r * ldw + v * VW, acc[r][v]);
}

/* -------------------------------------------------------------- dispatch */

#define NN_CASE(F, MX, NX, M, N, ...) \
	case (M) * 8 + (N): \
		if ((M) <= (MX) && (N) <= (NX)) F((M), (N), __VA_ARGS__); \
		break;
#define NN_ROW(F, MX, NX, M, ...) \
	NN_CASE(F, MX, NX, M, 1, __VA_ARGS__) NN_CASE(F, MX, NX, M, 2, __VA_ARGS__) \
	NN_CASE(F, MX, NX, M, 3, __VA_ARGS__) NN_CASE(F, MX, NX, M, 4, __VA_ARGS__) \
	NN_CASE(F, MX, NX, M, 5, __VA_ARGS__) NN_CASE(F, MX, NX, M, 6, __VA_ARGS__)
#define NN_SWITCH(F, MX, NX, m, n, ...) \
	switch ((m) * 8 + (n)) { \
		NN_ROW(F, MX, NX, 1, __VA_ARGS__) NN_ROW(F, MX, NX, 2, __VA_ARGS__) \
		NN_ROW(F, MX, NX, 3, __VA_ARGS__) NN_ROW(F, MX, NX, 4, __VA_ARGS__) \
		NN_ROW(F, MX, NX, 5, __VA_ARGS__) NN_ROW(F, MX, NX, 6, __VA_ARGS__) \
	}

static void KN(nt_block)(int mr, int nr, int kp, const float* A, int lda, const float* W, int ldw,
	float* C, int ldc) {
	NN_SWITCH(KN(nt_tile), NT_MR, NT_NR, mr, nr, kp, A, lda, W, ldw, C, ldc)
}

static void KN(nn_block)(int mr, int nc, int n, const float* D, int ldd, const float* W, int ldw,
	const float* Ap, int ldap, float* Dp, int lddp) {
	NN_SWITCH(KN(nn_tile), NN_MR, NN_NC, mr, nc, n, D, ldd, W, ldw, Ap, ldap, Dp, lddp)
}

static void KN(tn_block)(int nr, int nc, int B, const float* D, int ldd, const float* A, int lda,
	float* W, int ldw) {
	NN_SWITCH(KN(tn_tile), TN_NR, TN_NC, nr, nc, B, D, ldd, A, lda, W, ldw)
}

#define MIN(a, b) ((a) < (b) ? (a) : (b))
#define CEIL_DIV(a, b) (((a) + (b) - 1) / (b))

static void KN(fwd_rows)(int i_begin, int i_end, int n, const float* bias, float* Out, int ldo) {
	/* bias + sigmoid, vectorised over the padded row, then re-zero the pad */
	for (int i = i_begin; i < i_end; i++) {
		float* o = Out + (size_t)i * ldo;
		for (int c = 0; c < ldo; c += VW) vstore(o + c, vsigmoid(vadd(vload(o + c), vload(bias + c))));
		for (int c = n; c < ldo; c++) o[c] = 0.0f;
	}
}

static void KN(fwd)(int B, int n, int kp, const float* A, int lda, const float* W, int ldw,
	const float* bias, float* Out, int ldo) {
	const int nbi = CEIL_DIV(B, NT_MR), nbj = CEIL_DIV(n, NT_NR);
	/* Walk W in panels of jp tiles (~256 KB) so a panel stays in L2 while
	 * every row-tile of A streams past it. */
	int jp = (int)((256 * 1024) / ((long)NT_NR * kp * sizeof(float)));
	jp = jp < 1 ? 1 : jp > nbj ? nbj : jp;
	const int ntiles = CEIL_DIV(nbj, jp) * nbi * jp;
#define FWD_TILE(t) \
	do { \
		const int p_ = (t) / (nbi * jp), r_ = (t) % (nbi * jp); \
		const int bj_ = p_ * jp + r_ % jp; \
		if (bj_ < nbj) { \
			const int i0 = (r_ / jp) * NT_MR, j0 = bj_ * NT_NR; \
			KN(nt_block)(MIN(NT_MR, B - i0), MIN(NT_NR, n - j0), kp, A + (size_t)i0 * lda, lda, \
				W + (size_t)j0 * ldw, ldw, Out + (size_t)i0 * ldo + j0, ldo); \
		} \
	} while (0)
	if (nn_threads > 1 && (long)B * n * kp >= NN_PAR_MIN_WORK) {
		/* Threads split W by row-tiles (bj) and keep the same split in upd(), so
		 * each thread's slice of W stays in its own L2 between the forward pass
		 * and the update instead of migrating between cores every batch. */
#pragma omp parallel
		{
#pragma omp for schedule(static)
			for (int bj = 0; bj < nbj; bj++)
				for (int bi = 0; bi < nbi; bi++) {
					const int i0 = bi * NT_MR, j0 = bj * NT_NR;
					KN(nt_block)(MIN(NT_MR, B - i0), MIN(NT_NR, n - j0), kp, A + (size_t)i0 * lda, lda,
						W + (size_t)j0 * ldw, ldw, Out + (size_t)i0 * ldo + j0, ldo);
				}
#pragma omp for schedule(static)
			for (int i = 0; i < B; i++) KN(fwd_rows)(i, i + 1, n, bias, Out, ldo);
		}
	}
	else {
		/* no OpenMP runtime call at all on the single-threaded path */
		for (int t = 0; t < ntiles; t++) FWD_TILE(t);
		KN(fwd_rows)(0, B, n, bias, Out, ldo);
	}
#undef FWD_TILE
}

static void KN(bwd)(int B, int n, int kp, const float* D, int ldd, const float* W, int ldw,
	const float* Ap, int ldap, float* Dp, int lddp) {
	const int nvec = kp / VW;
	const int nbi = CEIL_DIV(B, NN_MR), nbc = CEIL_DIV(nvec, NN_NC);
#define BWD_TILE(t) \
	do { \
		const int i0 = ((t) % nbi) * NN_MR, v0 = ((t) / nbi) * NN_NC; \
		const int c0 = v0 * VW; \
		KN(nn_block)(MIN(NN_MR, B - i0), MIN(NN_NC, nvec - v0), n, D + (size_t)i0 * ldd, ldd, W + c0, ldw, \
			Ap + (size_t)i0 * ldap + c0, ldap, Dp + (size_t)i0 * lddp + c0, lddp); \
	} while (0)
	if (nn_threads > 1 && (long)B * n * kp >= NN_PAR_MIN_WORK) {
#pragma omp parallel for schedule(static)
		for (int t = 0; t < nbi * nbc; t++) BWD_TILE(t);
	}
	else {
		for (int t = 0; t < nbi * nbc; t++) BWD_TILE(t);
	}
#undef BWD_TILE
}

static void KN(upd)(int B, int n, int kp, const float* D, int ldd, const float* A, int lda,
	float* W, int ldw) {
	const int nvec = kp / VW;
	const int nbj = CEIL_DIV(n, TN_NR), nbc = CEIL_DIV(nvec, TN_NC);
#define UPD_TILE(t) \
	do { \
		const int j0 = ((t) / nbc) * TN_NR, v0 = ((t) % nbc) * TN_NC; \
		const int c0 = v0 * VW; \
		KN(tn_block)(MIN(TN_NR, n - j0), MIN(TN_NC, nvec - v0), B, D + j0, ldd, A + c0, lda, \
			W + (size_t)j0 * ldw + c0, ldw); \
	} while (0)
	if (nn_threads > 1 && (long)B * n * kp >= NN_PAR_MIN_WORK) {
#if NT_NR == TN_NR
		/* same row-tile ownership as fwd() */
#pragma omp parallel for schedule(static)
		for (int bj = 0; bj < nbj; bj++)
			for (int bc = 0; bc < nbc; bc++) UPD_TILE(bj * nbc + bc);
#else
#pragma omp parallel for schedule(static)
		for (int t = 0; t < nbj * nbc; t++) UPD_TILE(t);
#endif
	}
	else {
		for (int t = 0; t < nbj * nbc; t++) UPD_TILE(t);
	}
#undef UPD_TILE
}

const nn_kernels CAT(nn_kernels_, NN_KNAME) = {
	STR(NN_KNAME), NN_KDESC, NN_KAVAILABLE, KN(fwd), KN(bwd), KN(upd), NULL,
};
