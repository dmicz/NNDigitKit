/*
 * CUDA backend: the entire training step runs on the GPU.
 *
 *  - Training/test sets, weights, biases, activations and errors live in
 *    device memory for the whole run; nothing crosses PCIe per batch except
 *    the shuffled permutation, once per epoch (shuffled on the host with the
 *    original rand()-based algorithm so the sample order is identical).
 *  - One templated, shared-memory tiled SGEMM (64x64 block tile, 4x4 register
 *    tile per thread) implements all three products with fused epilogues:
 *        fwd : act = sigmoid(A W^T + b)       (TB, bias+sigmoid epilogue)
 *        bwd : Dp  = (D W) .* a(1-a)          (sigmoid' epilogue)
 *        upd : W  += D^T A                     (TA, accumulate epilogue)
 *  - A whole SGD step (gather, L fwd GEMMs, output error, L bias updates,
 *    L-1 bwd GEMMs, L upd GEMMs, step counter) is captured once into a CUDA
 *    graph; the batch index is a device-side counter, so an epoch is just
 *    `batches` graph launches with no host work in between.  With the
 *    original tiny batches (10) this matters more than GEMM efficiency.
 */
#ifdef NN_CUDA_EMULATE
#include "../tests/cuda_emu.h" /* run the real kernels on the CPU (tests only) */
#else
#include <cuda_runtime.h>
#define NN_LAUNCH(kernel, grid, block, stream, ...) kernel<<<(grid), (block), 0, (stream)>>>(__VA_ARGS__)
#endif
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "nn.h"

#define CK(x) \
	do { \
		cudaError_t e_ = (x); \
		if (e_ != cudaSuccess) { \
			fprintf(stderr, "CUDA error %s at %s:%d: %s\n", cudaGetErrorName(e_), __FILE__, __LINE__, \
				cudaGetErrorString(e_)); \
			exit(1); \
		} \
	} while (0)

#define EVAL_ROWS 1000

/* ---------------------------------------------------------------- GEMM */

enum { EPI_FWD = 0, EPI_BWD = 1, EPI_UPD = 2 };

#define BM 64
#define BN 64
#define BK 16

/*
 * C[M x N] (op) = op(A)[M x K] * op(B)[K x N]
 *   op(A)[m][k] = TA ? A[k*lda + m] : A[m*lda + k]
 *   op(B)[k][n] = TB ? B[n*ldb + k] : B[k*ldb + n]
 * Columns n >= nload of op(B) are treated as zero (used for padded outputs).
 */
template <bool TA, bool TB, int EPI>
__global__ void __launch_bounds__(256) gemm_kernel(int M, int N, int K, const float* __restrict__ A, int lda,
	const float* __restrict__ B, int ldb, float* __restrict__ C, int ldc, const float* __restrict__ aux,
	int ldaux, int nload) {
	__shared__ float As[BK][BM + 4];
	__shared__ float Bs[BK][BN + 4];

	const int tid = threadIdx.x;
	const int tx = tid & 15, ty = tid >> 4;
	const int m0 = blockIdx.y * BM, n0 = blockIdx.x * BN;

	float acc[4][4];
#pragma unroll
	for (int i = 0; i < 4; i++)
#pragma unroll
		for (int j = 0; j < 4; j++) acc[i][j] = 0.0f;

	for (int k0 = 0; k0 < K; k0 += BK) {
		/* each tile is 1024 elements -> 4 per thread, laid out so that
		 * consecutive threads read consecutive addresses (coalesced) */
#pragma unroll
		for (int e = 0; e < 4; e++) {
			const int lin = tid + e * 256;
			int m, k;
			if (TA) { m = lin % BM; k = lin / BM; }
			else    { k = lin % BK; m = lin / BK; }
			const int gm = m0 + m, gk = k0 + k;
			float v = 0.0f;
			if (gm < M && gk < K) v = TA ? A[(size_t)gk * lda + gm] : A[(size_t)gm * lda + gk];
			As[k][m] = v;
		}
#pragma unroll
		for (int e = 0; e < 4; e++) {
			const int lin = tid + e * 256;
			int n, k;
			if (TB) { k = lin % BK; n = lin / BK; }
			else    { n = lin % BN; k = lin / BN; }
			const int gn = n0 + n, gk = k0 + k;
			float v = 0.0f;
			if (gn < nload && gk < K) v = TB ? B[(size_t)gn * ldb + gk] : B[(size_t)gk * ldb + gn];
			Bs[k][n] = v;
		}
		__syncthreads();
#pragma unroll
		for (int kk = 0; kk < BK; kk++) {
			float a[4], b[4];
#pragma unroll
			for (int i = 0; i < 4; i++) a[i] = As[kk][ty + 16 * i];
#pragma unroll
			for (int j = 0; j < 4; j++) b[j] = Bs[kk][tx + 16 * j];
#pragma unroll
			for (int i = 0; i < 4; i++)
#pragma unroll
				for (int j = 0; j < 4; j++) acc[i][j] = fmaf(a[i], b[j], acc[i][j]);
		}
		__syncthreads();
	}

#pragma unroll
	for (int i = 0; i < 4; i++) {
		const int m = m0 + ty + 16 * i;
		if (m >= M) continue;
#pragma unroll
		for (int j = 0; j < 4; j++) {
			const int n = n0 + tx + 16 * j;
			if (n >= N) continue;
			float* c = C + (size_t)m * ldc + n;
			if (EPI == EPI_FWD) {
				/* aux = bias; padded columns become exactly 0 */
				*c = n < nload ? 1.0f / (1.0f + __expf(-(acc[i][j] + aux[n]))) : 0.0f;
			}
			else if (EPI == EPI_BWD) {
				const float a = aux[(size_t)m * ldaux + n];
				*c = acc[i][j] * a * (1.0f - a);
			}
			else {
				*c += acc[i][j];
			}
		}
	}
}

#define GEMM_FWD gemm_kernel<false, true, EPI_FWD>
#define GEMM_BWD gemm_kernel<false, false, EPI_BWD>
#define GEMM_UPD gemm_kernel<true, false, EPI_UPD>

static inline dim3 grid_for(int M, int N) { return dim3((N + BN - 1) / BN, (M + BM - 1) / BM); }

/* ------------------------------------------------------- small kernels */

__global__ void gather_kernel(const float* __restrict__ X, int ldx, const int* __restrict__ perm,
	const int* __restrict__ step, int B, float* __restrict__ out) {
	const int i = blockIdx.x;
	const int row = perm[(size_t)(*step) * B + i];
	const float4* src = (const float4*)(X + (size_t)row * ldx);
	float4* dst = (float4*)(out + (size_t)i * ldx);
	for (int c = threadIdx.x; c < ldx / 4; c += blockDim.x) dst[c] = src[c];
}

__global__ void output_error_kernel(const float* __restrict__ act, int ld, int n, int B,
	const uint8_t* __restrict__ labels, const int* __restrict__ perm, const int* __restrict__ step,
	float* __restrict__ D) {
	const int t = blockIdx.x * blockDim.x + threadIdx.x;
	if (t >= B * n) return;
	const int i = t / n, j = t % n;
	const int y = labels[perm[(size_t)(*step) * B + i]];
	const float a = act[(size_t)i * ld + j];
	D[(size_t)i * ld + j] = (a - (j == y ? 1.0f : 0.0f)) * a * (1.0f - a);
}

/* bias[j] += scale * sum_i D[i][j];  D[:, j] *= scale  (so upd is a plain +=) */
__global__ void bias_scale_kernel(float* __restrict__ D, int ldd, int n, int B, float* __restrict__ bias,
	float scale) {
	const int j = blockIdx.x * blockDim.x + threadIdx.x;
	if (j >= n) return;
	float s = 0.0f;
	for (int i = 0; i < B; i++) {
		float* d = D + (size_t)i * ldd + j;
		s += *d;
		*d *= scale;
	}
	bias[j] += scale * s;
}

__global__ void step_kernel(int* step) { *step += 1; }

__global__ void eval_kernel(const float* __restrict__ act, int ld, int n, int rows, const uint8_t* __restrict__ labels,
	int* __restrict__ correct, double* __restrict__ cost) {
	const int i = blockIdx.x * blockDim.x + threadIdx.x;
	if (i >= rows) return;
	const float* a = act + (size_t)i * ld;
	const int y = labels[i];
	int best = 0;
	double c = 0.0;
	for (int j = 0; j < n; j++) {
		if (a[j] > a[best]) best = j;
		const double e = a[j] - (j == y ? 1.0 : 0.0);
		c += e * e;
	}
	if (best == y) atomicAdd(correct, 1);
	atomicAdd(cost, c);
}

/* -------------------------------------------------------------- context */

struct cuda_ctx {
	int L; /* weight layers */
	int sizes[NN_MAX_LAYERS], ld[NN_MAX_LAYERS];
	float *W[NN_MAX_LAYERS], *b[NN_MAX_LAYERS];
	float *act[NN_MAX_LAYERS], *delta[NN_MAX_LAYERS];
	float* train_x;
	uint8_t* train_y;
	int train_n, train_ld;
	float* test_x;
	uint8_t* test_y;
	int test_n;
	int* perm;
	int* step;
	int* correct;
	double* cost;
	cudaStream_t stream;
	cudaGraphExec_t graph;
	int graph_B;
	float graph_lr;
};

static void forward(cuda_ctx* c, const float* x0, int B) {
	for (int l = 0; l < c->L; l++) {
		const float* A = l == 0 ? x0 : c->act[l];
		NN_LAUNCH(GEMM_FWD, grid_for(B, c->ld[l + 1]), 256, c->stream, B, c->ld[l + 1],
			c->ld[l], A, c->ld[l], c->W[l], c->ld[l], c->act[l + 1], c->ld[l + 1], c->b[l], 0, c->sizes[l + 1]);
	}
}

/* Enqueue one SGD step; the batch is perm[*step * B .. +B). */
static void enqueue_step(cuda_ctx* c, int B, float lr) {
	const float scale = -lr / (float)B;
	NN_LAUNCH(gather_kernel, B, 128, c->stream, c->train_x, c->train_ld, c->perm, c->step, B, c->act[0]);
	forward(c, c->act[0], B);
	const int L = c->L, nout = c->sizes[L];
	NN_LAUNCH(output_error_kernel, (B * nout + 255) / 256, 256, c->stream, c->act[L], c->ld[L], nout, B, c->train_y,
		c->perm, c->step, c->delta[L]);
	for (int l = L - 1; l >= 0; l--) {
		const int n = c->sizes[l + 1];
		float* D = c->delta[l + 1];
		if (l > 0)
			NN_LAUNCH(GEMM_BWD, grid_for(B, c->ld[l]), 256, c->stream, B, c->ld[l], n, D,
				c->ld[l + 1], c->W[l], c->ld[l], c->delta[l], c->ld[l], c->act[l], c->ld[l], c->ld[l]);
		NN_LAUNCH(bias_scale_kernel, (n + 127) / 128, 128, c->stream, D, c->ld[l + 1], n, B, c->b[l], scale);
		NN_LAUNCH(GEMM_UPD, grid_for(n, c->ld[l]), 256, c->stream, n, c->ld[l], B, D,
			c->ld[l + 1], c->act[l], c->ld[l], c->W[l], c->ld[l], NULL, 0, c->ld[l]);
	}
	NN_LAUNCH(step_kernel, 1, 1, c->stream, c->step);
}

extern "C" void* nn_cuda_create(nn_model* m, const nn_dataset* train, const nn_dataset* test, int max_batch) {
	int dev_count = 0;
	if (cudaGetDeviceCount(&dev_count) != cudaSuccess || dev_count == 0) {
		fprintf(stderr, "no CUDA device available\n");
		return NULL;
	}
	cudaDeviceProp prop;
	CK(cudaGetDeviceProperties(&prop, 0));
	fprintf(stderr, "CUDA device: %s (sm_%d%d, %d SMs)\n", prop.name, prop.major, prop.minor, prop.multiProcessorCount);

	cuda_ctx* c = (cuda_ctx*)calloc(1, sizeof(cuda_ctx));
	c->L = m->layer_count - 1;
	memcpy(c->sizes, m->sizes, sizeof(c->sizes));
	memcpy(c->ld, m->ld, sizeof(c->ld));
	CK(cudaStreamCreateWithFlags(&c->stream, cudaStreamNonBlocking));
	const int rows = max_batch > EVAL_ROWS ? max_batch : EVAL_ROWS;
	for (int l = 0; l < c->L; l++) {
		const size_t wbytes = sizeof(float) * (size_t)m->sizes[l + 1] * m->ld[l];
		CK(cudaMalloc(&c->W[l], wbytes));
		CK(cudaMalloc(&c->b[l], sizeof(float) * m->ld[l + 1]));
		CK(cudaMemcpy(c->W[l], m->W[l], wbytes, cudaMemcpyHostToDevice));
		CK(cudaMemcpy(c->b[l], m->b[l], sizeof(float) * m->ld[l + 1], cudaMemcpyHostToDevice));
	}
	for (int l = 0; l <= c->L; l++) {
		CK(cudaMalloc(&c->act[l], sizeof(float) * (size_t)rows * m->ld[l]));
		CK(cudaMalloc(&c->delta[l], sizeof(float) * (size_t)rows * m->ld[l]));
		CK(cudaMemset(c->act[l], 0, sizeof(float) * (size_t)rows * m->ld[l]));
		CK(cudaMemset(c->delta[l], 0, sizeof(float) * (size_t)rows * m->ld[l]));
	}
	if (train) {
		c->train_n = train->count;
		c->train_ld = train->ld;
		CK(cudaMalloc(&c->train_x, sizeof(float) * (size_t)train->count * train->ld));
		CK(cudaMalloc(&c->train_y, train->count));
		CK(cudaMemcpy(c->train_x, train->images, sizeof(float) * (size_t)train->count * train->ld,
			cudaMemcpyHostToDevice));
		CK(cudaMemcpy(c->train_y, train->labels, train->count, cudaMemcpyHostToDevice));
		CK(cudaMalloc(&c->perm, sizeof(int) * (size_t)train->count));
	}
	if (test) {
		c->test_n = test->count;
		CK(cudaMalloc(&c->test_x, sizeof(float) * (size_t)test->count * test->ld));
		CK(cudaMalloc(&c->test_y, test->count));
		CK(cudaMemcpy(c->test_x, test->images, sizeof(float) * (size_t)test->count * test->ld,
			cudaMemcpyHostToDevice));
		CK(cudaMemcpy(c->test_y, test->labels, test->count, cudaMemcpyHostToDevice));
	}
	CK(cudaMalloc(&c->step, sizeof(int)));
	CK(cudaMalloc(&c->correct, sizeof(int)));
	CK(cudaMalloc(&c->cost, sizeof(double)));
	return c;
}

extern "C" void nn_cuda_free(void* ctx) {
	cuda_ctx* c = (cuda_ctx*)ctx;
	if (c->graph) cudaGraphExecDestroy(c->graph);
	for (int l = 0; l < c->L; l++) {
		cudaFree(c->W[l]);
		cudaFree(c->b[l]);
	}
	for (int l = 0; l <= c->L; l++) {
		cudaFree(c->act[l]);
		cudaFree(c->delta[l]);
	}
	cudaFree(c->train_x);
	cudaFree(c->train_y);
	cudaFree(c->test_x);
	cudaFree(c->test_y);
	cudaFree(c->perm);
	cudaFree(c->step);
	cudaFree(c->correct);
	cudaFree(c->cost);
	cudaStreamDestroy(c->stream);
	free(c);
}

extern "C" void nn_cuda_epoch(void* ctx, const int* perm, int batches, int B, float lr) {
	cuda_ctx* c = (cuda_ctx*)ctx;
	CK(cudaMemcpyAsync(c->perm, perm, sizeof(int) * (size_t)c->train_n, cudaMemcpyHostToDevice, c->stream));
	CK(cudaMemsetAsync(c->step, 0, sizeof(int), c->stream));
	if (!c->graph || c->graph_B != B || c->graph_lr != lr) {
		if (c->graph) CK(cudaGraphExecDestroy(c->graph));
		cudaGraph_t g;
		CK(cudaStreamBeginCapture(c->stream, cudaStreamCaptureModeThreadLocal));
		enqueue_step(c, B, lr);
		CK(cudaStreamEndCapture(c->stream, &g));
		CK(cudaGraphInstantiate(&c->graph, g, NULL, NULL, 0));
		CK(cudaGraphDestroy(g));
		c->graph_B = B;
		c->graph_lr = lr;
	}
	for (int i = 0; i < batches; i++) CK(cudaGraphLaunch(c->graph, c->stream));
	CK(cudaGetLastError());
}

extern "C" void nn_cuda_step(void* ctx, const int* indices, int B, float lr) {
	cuda_ctx* c = (cuda_ctx*)ctx;
	CK(cudaMemcpyAsync(c->perm, indices, sizeof(int) * B, cudaMemcpyHostToDevice, c->stream));
	CK(cudaMemsetAsync(c->step, 0, sizeof(int), c->stream));
	enqueue_step(c, B, lr);
	CK(cudaGetLastError());
}

extern "C" int nn_cuda_evaluate(void* ctx, double* cost) {
	cuda_ctx* c = (cuda_ctx*)ctx;
	CK(cudaMemsetAsync(c->correct, 0, sizeof(int), c->stream));
	CK(cudaMemsetAsync(c->cost, 0, sizeof(double), c->stream));
	const int L = c->L;
	for (int start = 0; start < c->test_n; start += EVAL_ROWS) {
		const int rows = c->test_n - start < EVAL_ROWS ? c->test_n - start : EVAL_ROWS;
		forward(c, c->test_x + (size_t)start * c->ld[0], rows);
		NN_LAUNCH(eval_kernel, (rows + 255) / 256, 256, c->stream, c->act[L], c->ld[L], c->sizes[L], rows,
			c->test_y + start, c->correct, c->cost);
	}
	int correct = 0;
	double total = 0.0;
	CK(cudaMemcpyAsync(&correct, c->correct, sizeof(int), cudaMemcpyDeviceToHost, c->stream));
	CK(cudaMemcpyAsync(&total, c->cost, sizeof(double), cudaMemcpyDeviceToHost, c->stream));
	CK(cudaStreamSynchronize(c->stream));
	*cost = total / c->test_n;
	return correct;
}

extern "C" void nn_cuda_sync(void* ctx, nn_model* m) {
	cuda_ctx* c = (cuda_ctx*)ctx;
	for (int l = 0; l < c->L; l++) {
		CK(cudaMemcpyAsync(m->W[l], c->W[l], sizeof(float) * (size_t)m->sizes[l + 1] * m->ld[l],
			cudaMemcpyDeviceToHost, c->stream));
		CK(cudaMemcpyAsync(m->b[l], c->b[l], sizeof(float) * m->ld[l + 1], cudaMemcpyDeviceToHost, c->stream));
	}
	CK(cudaStreamSynchronize(c->stream));
}
