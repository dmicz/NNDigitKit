/*
 * NNDigitKit "fast" engine.
 *
 * A from-scratch, allocation-free re-implementation of the original
 * multilayer_perceptron.c training loop.  The math is *identical* to the
 * original (sigmoid activations, quadratic cost, plain mini-batch SGD,
 * Irwin-Hall initialisation, rand()-driven Fisher-Yates shuffle) so that,
 * given the same seed, every backend trains the same network the original
 * code does -- just much faster.
 *
 * What changed versus the original:
 *   - All matrices are single contiguous, 64-byte aligned, row-major blocks
 *     (no float** row arrays, no per-sample malloc/free, no transposes).
 *   - A mini-batch is processed as a batch of matrix-matrix products
 *     (GEMMs) instead of B separate matrix-vector products + outer products.
 *   - Gradients are never materialised: the weight update W -= lr/B * D^T A
 *     is applied directly by the GEMM kernel.
 *   - Rows are padded to a multiple of 16 floats with zeros so every SIMD
 *     kernel can run without tail handling.
 *
 * The heavy lifting is done by a pluggable "kernel set" (see nn_kernels):
 * plain C, auto-vectorised C, AVX2, AVX-512, ARM NEON, BLAS (OpenBLAS /
 * Apple Accelerate), each optionally multi-threaded with OpenMP.  A CUDA
 * backend implements the whole training step on the GPU.
 */
#ifndef NN_FAST_H
#define NN_FAST_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define NN_MAX_LAYERS 8
#define NN_ALIGN 64           /* bytes */
#define NN_PAD 16             /* floats: every leading dimension is a multiple of this */

static inline int nn_pad(int n) { return (n + NN_PAD - 1) / NN_PAD * NN_PAD; }

/* ------------------------------------------------------------------ data */

typedef struct {
	float* images;   /* count x ld, pixel / 256 like the original, pad = 0 */
	uint8_t* labels; /* count */
	int count;
	int pixels;      /* 784 */
	int ld;          /* nn_pad(pixels) */
} nn_dataset;

int  nn_dataset_load(nn_dataset* d, const char* image_file, const char* label_file);
void nn_dataset_free(nn_dataset* d);

/* ----------------------------------------------------------------- model */

typedef struct {
	int layer_count;              /* including input and output layers */
	int sizes[NN_MAX_LAYERS];     /* neurons per layer */
	int ld[NN_MAX_LAYERS];        /* padded sizes */
	float* W[NN_MAX_LAYERS - 1];  /* sizes[l+1] x ld[l], pad columns are zero */
	float* b[NN_MAX_LAYERS - 1];  /* ld[l+1], pad entries are zero */
} nn_model;

int  nn_model_create(nn_model* m, int layer_count, const int* sizes);
void nn_model_free(nn_model* m);
/* Same random stream / order / distribution as the original main.c */
void nn_model_init_like_original(nn_model* m);
/* Same on-disk format as util/file.c save_multilayerperceptron() */
int  nn_model_save(const nn_model* m, const char* path);
int  nn_model_load(nn_model* m, const char* path);
int  nn_model_copy(nn_model* dst, const nn_model* src);

/* ---------------------------------------------------- CPU kernel interface
 *
 * All pointers are row-major with the given leading dimension (in floats).
 * kp is a multiple of NN_PAD; padded columns of inputs are zero.
 *
 *   fwd : Out[B x n]  = sigmoid(A[B x kp] * W[n x kp]^T + bias)   (pad cols of Out -> 0)
 *   bwd : Dp[B x kp]  = (D[B x n] * W[n x kp]) .* Ap .* (1 - Ap)
 *   upd : W[n x kp]  += D[B x n]^T * A[B x kp]
 */
typedef struct {
	const char* name;
	const char* description;
	int (*available)(void);
	void (*fwd)(int B, int n, int kp, const float* A, int lda, const float* W, int ldw,
		const float* bias, float* Out, int ldo);
	void (*bwd)(int B, int n, int kp, const float* D, int ldd, const float* W, int ldw,
		const float* Ap, int ldap, float* Dp, int lddp);
	void (*upd)(int B, int n, int kp, const float* D, int ldd, const float* A, int lda,
		float* W, int ldw);
	void (*set_threads)(int n); /* optional */
	/* 0 for fp32 backends; otherwise the relative error to expect (e.g. bf16
	 * inputs), used by the tests */
	float reduced_precision;
	/* optional: forget any data cached about weight matrices (called whenever
	 * weights may have been changed by something other than upd) */
	void (*invalidate)(void);
} nn_kernels;

/* Number of threads kernels may use (1 = single threaded). */
extern int nn_threads;

/* Registry of CPU kernel sets compiled into this binary. */
const nn_kernels* nn_find_kernels(const char* name);
const nn_kernels* const* nn_all_kernels(int* count);

/* ------------------------------------------------------------- trainer
 *
 * A trainer owns the per-batch scratch buffers for one backend.
 */
typedef struct nn_trainer nn_trainer;

typedef struct {
	const char* backend;   /* kernel set name or "cuda" */
	int threads;
	int minibatch;
	int epochs;
	float learning_rate;
	int verbose;
} nn_train_config;

typedef struct {
	int correct;
	double cost;           /* mean quadratic cost, same definition as original */
} nn_eval_result;

nn_trainer* nn_trainer_create(nn_model* m, const nn_dataset* train, const nn_dataset* test,
	const nn_train_config* cfg);
void nn_trainer_free(nn_trainer* t);
/* One epoch: shuffle (original algorithm, persistent permutation), then SGD. */
void nn_trainer_epoch(nn_trainer* t);
nn_eval_result nn_trainer_evaluate(nn_trainer* t);
/* Single minibatch step on explicit sample indices (used by tests). */
void nn_trainer_step(nn_trainer* t, const int* indices, int B);
/* Make sure m (host) holds the current weights (no-op for CPU backends). */
void nn_trainer_sync(nn_trainer* t);

/* ------------------------------------------------------------- helpers */

/* Run-time CPU feature check ("avx2", "fma", "avx512f"); checks both the CPU
 * and that the OS saves the wider registers.  0 on non-x86. */
int nn_cpu_supports(const char* feature);
/* Number of logical processors. */
int nn_cpu_count(void);
void* nn_alloc(size_t bytes);    /* aligned, zeroed */
void  nn_free(void* p);
double nn_now(void);             /* seconds, monotonic */

/* Scalar reference forward pass for one sample (for verification). */
int nn_predict(const nn_model* m, const float* x, float* out_scores);

#ifdef __cplusplus
}
#endif

#endif
