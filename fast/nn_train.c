#include "nn.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#ifdef _OPENMP
#include <omp.h>
#endif

/* ------------------------------------------------------ kernel registry */

extern const nn_kernels nn_kernels_scalar;
extern const nn_kernels nn_kernels_autovec;
#ifdef NN_HAVE_X86
extern const nn_kernels nn_kernels_avx2;
extern const nn_kernels nn_kernels_avx512;
#endif
#ifdef NN_HAVE_NEON
extern const nn_kernels nn_kernels_neon;
#endif
#ifdef NN_HAVE_BLAS
extern const nn_kernels nn_kernels_blas;
#endif
#ifdef NN_HAVE_AMX
extern const nn_kernels nn_kernels_amx;
#endif

static const nn_kernels* const registry[] = {
	&nn_kernels_scalar,
	&nn_kernels_autovec,
#ifdef NN_HAVE_X86
	&nn_kernels_avx2,
	&nn_kernels_avx512,
#endif
#ifdef NN_HAVE_AMX
	&nn_kernels_amx,
#endif
#ifdef NN_HAVE_NEON
	&nn_kernels_neon,
#endif
#ifdef NN_HAVE_BLAS
	&nn_kernels_blas,
#endif
};

const nn_kernels* const* nn_all_kernels(int* count) {
	*count = (int)(sizeof(registry) / sizeof(registry[0]));
	return registry;
}

const nn_kernels* nn_find_kernels(const char* name) {
	int n;
	const nn_kernels* const* all = nn_all_kernels(&n);
	for (int i = 0; i < n; i++)
		if (strcmp(all[i]->name, name) == 0) return all[i];
	return NULL;
}

/* ------------------------------------------------------- CUDA hooks */
#ifdef NN_HAVE_CUDA
void* nn_cuda_create(nn_model* m, const nn_dataset* train, const nn_dataset* test, int max_batch);
void nn_cuda_free(void* ctx);
void nn_cuda_epoch(void* ctx, const int* perm, int batches, int B, float lr);
void nn_cuda_step(void* ctx, const int* indices, int B, float lr);
int nn_cuda_evaluate(void* ctx, double* cost);
void nn_cuda_sync(void* ctx, nn_model* m);
#endif

/* --------------------------------------------------------------- trainer */

#if defined(__GNUC__) || defined(__clang__)
#define NN_PREFETCH(p) __builtin_prefetch((p), 0, 1)
#elif defined(_MSC_VER) && (defined(_M_X64) || defined(_M_IX86))
#include <xmmintrin.h>
#define NN_PREFETCH(p) _mm_prefetch((const char*)(p), _MM_HINT_T1)
#else
#define NN_PREFETCH(p) ((void)(p))
#endif

#define EVAL_CHUNK 500

struct nn_trainer {
	nn_model* m;
	const nn_dataset* train;
	const nn_dataset* test;
	nn_train_config cfg;
	const nn_kernels* k;
	int* perm;
	int rows; /* rows allocated in act/delta */
	float* act[NN_MAX_LAYERS];
	float* delta[NN_MAX_LAYERS];
	void* cuda;
};

nn_trainer* nn_trainer_create(nn_model* m, const nn_dataset* train, const nn_dataset* test,
	const nn_train_config* cfg) {
	nn_trainer* t = calloc(1, sizeof(*t));
	t->m = m;
	t->train = train;
	t->test = test;
	t->cfg = *cfg;
	if (train && train->pixels != m->sizes[0]) {
		fprintf(stderr, "input layer (%d) does not match data (%d pixels)\n", m->sizes[0], train->pixels);
		free(t);
		return NULL;
	}

	if (strcmp(cfg->backend, "cuda") == 0) {
#ifdef NN_HAVE_CUDA
		t->cuda = nn_cuda_create(m, train, test, cfg->minibatch);
		if (!t->cuda) {
			free(t);
			return NULL;
		}
#else
		fprintf(stderr, "this binary was built without CUDA support (make CUDA=1)\n");
		free(t);
		return NULL;
#endif
	}
	else {
		t->k = nn_find_kernels(cfg->backend);
		if (!t->k) {
			fprintf(stderr, "unknown backend '%s'\n", cfg->backend);
			free(t);
			return NULL;
		}
		if (t->k->available && !t->k->available()) {
			fprintf(stderr, "backend '%s' is not supported on this CPU\n", cfg->backend);
			free(t);
			return NULL;
		}
		nn_threads = cfg->threads > 0 ? cfg->threads : 1;
#ifdef _OPENMP
		omp_set_num_threads(nn_threads);
#endif
		if (t->k->set_threads) t->k->set_threads(nn_threads);
		t->rows = cfg->minibatch > EVAL_CHUNK ? cfg->minibatch : EVAL_CHUNK;
		for (int l = 0; l < m->layer_count; l++) {
			t->act[l] = nn_alloc((size_t)t->rows * m->ld[l] * sizeof(float));
			t->delta[l] = nn_alloc((size_t)t->rows * m->ld[l] * sizeof(float));
		}
	}

	if (train) {
		t->perm = malloc(sizeof(int) * train->count);
		for (int i = 0; i < train->count; i++) t->perm[i] = i;
	}
	return t;
}

void nn_trainer_free(nn_trainer* t) {
	if (!t) return;
#ifdef NN_HAVE_CUDA
	if (t->cuda) nn_cuda_free(t->cuda);
#endif
	for (int l = 0; l < NN_MAX_LAYERS; l++) {
		nn_free(t->act[l]);
		nn_free(t->delta[l]);
	}
	free(t->perm);
	free(t);
}

static void forward(nn_trainer* t, int B) {
	const nn_model* m = t->m;
	for (int l = 0; l < m->layer_count - 1; l++)
		t->k->fwd(B, m->sizes[l + 1], m->ld[l], t->act[l], m->ld[l], m->W[l], m->ld[l], m->b[l],
			t->act[l + 1], m->ld[l + 1]);
}

static void cpu_step(nn_trainer* t, const int* idx, int B) {
	nn_model* m = t->m;
	const nn_dataset* d = t->train;
	const int L = m->layer_count - 1;
	const float scale = -t->cfg.learning_rate / (float)B;

	/* gather the mini-batch */
	for (int i = 0; i < B; i++)
		memcpy(t->act[0] + (size_t)i * m->ld[0], d->images + (size_t)idx[i] * d->ld, sizeof(float) * m->ld[0]);

	forward(t, B);

	/* output error: (a - y) * sigmoid'(z), sigmoid'(z) = a (1 - a) */
	{
		const int n = m->sizes[L], ld = m->ld[L];
		for (int i = 0; i < B; i++) {
			const float* a = t->act[L] + (size_t)i * ld;
			float* dl = t->delta[L] + (size_t)i * ld;
			const int y = d->labels[idx[i]];
			for (int j = 0; j < n; j++) dl[j] = (a[j] - (j == y ? 1.0f : 0.0f)) * a[j] * (1.0f - a[j]);
		}
	}

	for (int l = L - 1; l >= 0; l--) {
		float* D = t->delta[l + 1];
		const int n = m->sizes[l + 1], ldd = m->ld[l + 1];
		/* propagate the error using the weights *before* this layer's update */
		if (l > 0)
			t->k->bwd(B, n, m->ld[l], D, ldd, m->W[l], m->ld[l], t->act[l], m->ld[l], t->delta[l], m->ld[l]);
		/* bias update, then pre-scale D so the GEMM applies W += D^T A directly */
		float* bias = m->b[l];
		for (int i = 0; i < B; i++) {
			float* row = D + (size_t)i * ldd;
			for (int j = 0; j < n; j++) {
				bias[j] += scale * row[j];
				row[j] *= scale;
			}
		}
		t->k->upd(B, n, m->ld[l], D, ldd, t->act[l], m->ld[l], m->W[l], m->ld[l]);
	}
}

static void invalidate(nn_trainer* t) {
	if (t->k && t->k->invalidate) t->k->invalidate();
}

void nn_trainer_step(nn_trainer* t, const int* indices, int B) {
	invalidate(t);
#ifdef NN_HAVE_CUDA
	if (t->cuda) {
		nn_cuda_step(t->cuda, indices, B, t->cfg.learning_rate);
		return;
	}
#endif
	cpu_step(t, indices, B);
}

void nn_trainer_epoch(nn_trainer* t) {
	invalidate(t);
	const int n = t->train->count, B = t->cfg.minibatch;
	int* perm = t->perm;
	/* identical to the original shuffle (multilayer_perceptron.c) */
	for (int i = 0; i < n - 1; i++) {
		int j = i + rand() / (RAND_MAX / (n - i) + 1);
		int tmp = perm[j];
		perm[j] = perm[i];
		perm[i] = tmp;
	}
	const int batches = n / B;
#ifdef NN_HAVE_CUDA
	if (t->cuda) {
		nn_cuda_epoch(t->cuda, perm, batches, B, t->cfg.learning_rate);
		return;
	}
#endif
	for (int i = 0; i < batches; i++) {
		/* Samples are scattered over a 188 MB array: pull the next batch's rows
		 * towards the cache while this batch computes. */
		if (i + 1 < batches) {
			const int* next = perm + (size_t)(i + 1) * B;
			for (int s = 0; s < B; s++) {
				const char* row = (const char*)(t->train->images + (size_t)next[s] * t->train->ld);
				for (int off = 0; off < t->train->ld * (int)sizeof(float); off += 64) NN_PREFETCH(row + off);
			}
		}
		cpu_step(t, perm + (size_t)i * B, B);
	}
}

nn_eval_result nn_trainer_evaluate(nn_trainer* t) {
	nn_eval_result r = { 0, 0.0 };
	invalidate(t);
#ifdef NN_HAVE_CUDA
	if (t->cuda) {
		r.correct = nn_cuda_evaluate(t->cuda, &r.cost);
		return r;
	}
#endif
	const nn_model* m = t->m;
	const nn_dataset* d = t->test;
	const int L = m->layer_count - 1, n = m->sizes[L], ld = m->ld[L];
	for (int start = 0; start < d->count; start += EVAL_CHUNK) {
		int B = d->count - start < EVAL_CHUNK ? d->count - start : EVAL_CHUNK;
		memcpy(t->act[0], d->images + (size_t)start * d->ld, sizeof(float) * (size_t)B * d->ld);
		forward(t, B);
		for (int i = 0; i < B; i++) {
			const float* a = t->act[L] + (size_t)i * ld;
			const int y = d->labels[start + i];
			int best = 0;
			for (int j = 0; j < n; j++) {
				if (a[j] > a[best]) best = j;
				double e = a[j] - (j == y ? 1.0 : 0.0);
				r.cost += e * e;
			}
			r.correct += best == y;
		}
	}
	r.cost /= d->count;
	return r;
}

void nn_trainer_sync(nn_trainer* t) {
#ifdef NN_HAVE_CUDA
	if (t->cuda) nn_cuda_sync(t->cuda, t->m);
#else
	(void)t;
#endif
}
