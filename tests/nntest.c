/*
 * nntest -- correctness tests for the fast engine.
 *
 *  1. Every compiled kernel set (single- and multi-threaded) is checked
 *     against a double-precision reference for fwd / bwd / upd on a range of
 *     awkward shapes (edge tiles, tiny and odd sizes, the real MNIST sizes).
 *  2. Initialisation is checked bit-for-bit against the original code.
 *  3. (x86) Two epochs of training on an MNIST subset with the ORIGINAL
 *     sgd() and with every backend of the new engine, from the same seed,
 *     must produce the same weights (up to float rounding).
 */
#include "nn.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#ifdef NN_TEST_ORIGINAL
#include "../multilayer_perceptron.h"
#include "../linalg/matrix.h"
#include "../linalg/vector.h"
#include "../util/file.h"
#endif

static int failures = 0;

static float frand(float lo, float hi) { return lo + (hi - lo) * (float)rand() / (float)RAND_MAX; }

static float* make(int rows, int ld, int cols, float lo, float hi) {
	float* p = nn_alloc(sizeof(float) * (size_t)rows * ld);
	for (int i = 0; i < rows; i++)
		for (int c = 0; c < cols; c++) p[(size_t)i * ld + c] = frand(lo, hi);
	return p;
}

static double sigm(double z) { return 1.0 / (1.0 + exp(-z)); }

static void check(const char* what, const char* kname, int threads, int B, int n, int k, double err) {
	if (err > 1.0) {
		printf("  FAIL %-8s %-6s t=%d B=%d n=%d k=%d  scaled error %.3g\n", kname, what, threads, B, n, k, err);
		failures++;
	}
}

/* returns max over elements of |got - ref| / (tol) */
static void test_kernels(const nn_kernels* K, int threads) {
	static const int Bs[] = { 1, 2, 3, 5, 7, 10, 17, 64, 100 };
	static const int ns[] = { 1, 2, 5, 6, 7, 10, 13, 30, 37 };
	static const int ks[] = { 1, 3, 10, 16, 30, 33, 100, 784 };
	nn_threads = threads;
	if (K->set_threads) K->set_threads(threads);
	/* fp32 kernels must agree to ~float rounding; bf16 kernels to bf16 rounding */
	const double rel = K->reduced_precision > 0 ? K->reduced_precision : 2e-6;
	int cases = 0;
	for (size_t bi = 0; bi < sizeof Bs / sizeof *Bs; bi++)
		for (size_t ni = 0; ni < sizeof ns / sizeof *ns; ni++)
			for (size_t ki = 0; ki < sizeof ks / sizeof *ks; ki++) {
				const int B = Bs[bi], n = ns[ni], k = ks[ki];
				const int kp = nn_pad(k), np = nn_pad(n);
				float* A = make(B, kp, k, 0.0f, 1.0f);       /* activations of the layer below */
				float* W = make(n, kp, k, -1.0f, 1.0f);
				float* bias = make(1, np, n, -1.0f, 1.0f);
				float* Out = make(B, np, np, 5.0f, 6.0f);    /* garbage, incl. padding */
				float* D = make(B, np, n, -0.1f, 0.1f);
				float* Dp = make(B, kp, kp, 5.0f, 6.0f);
				float* W2 = nn_alloc(sizeof(float) * (size_t)n * kp);
				if (K->invalidate) K->invalidate(); /* fresh buffers may reuse old addresses */
				memcpy(W2, W, sizeof(float) * (size_t)n * kp);

				/* fwd */
				K->fwd(B, n, kp, A, kp, W, kp, bias, Out, np);
				double err = 0;
				for (int i = 0; i < B; i++) {
					for (int j = 0; j < n; j++) {
						double z = bias[j], mag = fabs(bias[j]);
						for (int c = 0; c < k; c++) {
							z += (double)A[i * kp + c] * W[j * kp + c];
							mag += fabs((double)A[i * kp + c] * W[j * kp + c]);
						}
						double e = fabs(Out[i * np + j] - sigm(z)) / (1e-6 + rel * mag);
						if (e > err) err = e;
					}
					for (int j = n; j < np; j++)
						if (Out[i * np + j] != 0.0f) err = 1e9;
				}
				check("fwd", K->name, threads, B, n, k, err);

				/* bwd: Ap = A (values in [0,1]) */
				K->bwd(B, n, kp, D, np, W, kp, A, kp, Dp, kp);
				err = 0;
				for (int i = 0; i < B; i++)
					for (int c = 0; c < kp; c++) {
						double s = 0, mag = 0;
						for (int j = 0; j < n; j++) {
							s += (double)D[i * np + j] * W[j * kp + c];
							mag += fabs((double)D[i * np + j] * W[j * kp + c]);
						}
						double a = A[i * kp + c];
						double ref = s * a * (1 - a);
						double e = fabs(Dp[i * kp + c] - ref) / (1e-7 + rel * mag);
						if (c >= k && Dp[i * kp + c] != 0.0f) e = 1e9;
						if (e > err) err = e;
					}
				check("bwd", K->name, threads, B, n, k, err);

				/* upd */
				K->upd(B, n, kp, D, np, A, kp, W2, kp);
				err = 0;
				for (int j = 0; j < n; j++)
					for (int c = 0; c < kp; c++) {
						double s = W[j * kp + c], mag = fabs(W[j * kp + c]);
						for (int i = 0; i < B; i++) {
							s += (double)D[i * np + j] * A[i * kp + c];
							mag += fabs((double)D[i * np + j] * A[i * kp + c]);
						}
						double e = fabs(W2[j * kp + c] - s) / (1e-7 + rel * mag);
						if (c >= k && W2[j * kp + c] != 0.0f) e = 1e9;
						if (e > err) err = e;
					}
				check("upd", K->name, threads, B, n, k, err);

				/* fwd + bwd again with the *updated* weights: backends that cache
				 * derived copies of W (amx) must serve the new values */
				K->fwd(B, n, kp, A, kp, W2, kp, bias, Out, np);
				K->bwd(B, n, kp, D, np, W2, kp, A, kp, Dp, kp);
				err = 0;
				for (int i = 0; i < B; i++) {
					for (int j = 0; j < n; j++) {
						double z = bias[j], mag = fabs(bias[j]);
						for (int c = 0; c < k; c++) {
							z += (double)A[i * kp + c] * W2[j * kp + c];
							mag += fabs((double)A[i * kp + c] * W2[j * kp + c]);
						}
						double e = fabs(Out[i * np + j] - sigm(z)) / (1e-6 + rel * mag);
						if (e > err) err = e;
					}
					for (int c = 0; c < k; c++) {
						double s2 = 0, mag = 0;
						for (int j = 0; j < n; j++) {
							s2 += (double)D[i * np + j] * W2[j * kp + c];
							mag += fabs((double)D[i * np + j] * W2[j * kp + c]);
						}
						double a = A[i * kp + c];
						double e = fabs(Dp[i * kp + c] - s2 * a * (1 - a)) / (1e-7 + rel * mag);
						if (e > err) err = e;
					}
				}
				check("fwd/bwd after upd", K->name, threads, B, n, k, err);

				nn_free(A); nn_free(W); nn_free(bias); nn_free(Out); nn_free(D); nn_free(Dp); nn_free(W2);
				cases++;
			}
	printf("  %-8s threads=%d  %d shapes x {fwd,bwd,upd} checked\n", K->name, threads, cases);
}

#ifdef NN_TEST_ORIGINAL
static const char* data_dir = "mnist";

static double model_diff(const nn_model* m, const struct MultilayerPerceptron* o, double* maxw) {
	double maxd = 0, mw = 0;
	for (int l = 0; l < m->layer_count - 1; l++) {
		for (int j = 0; j < m->sizes[l + 1]; j++) {
			for (int c = 0; c < m->sizes[l]; c++) {
				double d = fabs(m->W[l][j * m->ld[l] + c] - o->weights[l].elements[j][c]);
				if (d > maxd) maxd = d;
				if (fabs(o->weights[l].elements[j][c]) > mw) mw = fabs(o->weights[l].elements[j][c]);
			}
			double d = fabs(m->b[l][j] - o->biases[l].elements[j]);
			if (d > maxd) maxd = d;
		}
	}
	if (maxw) *maxw = mw;
	return maxd;
}

static void test_against_original(const char* const* backends, int nb) {
	const int sizes[] = { 784, 30, 20, 10 };
	const int L = 4, B = 10, EPOCHS = 2, NTRAIN = 2000, NTEST = 100;
	const unsigned seed = 1698931523u, seed2 = 12345u;
	const float lr = 3.0f;
	char ti[256], tl[256], vi[256], vl[256];
	snprintf(ti, sizeof ti, "%s/train-images.idx3-ubyte", data_dir);
	snprintf(tl, sizeof tl, "%s/train-labels.idx1-ubyte", data_dir);
	snprintf(vi, sizeof vi, "%s/t10k-images.idx3-ubyte", data_dir);
	snprintf(vl, sizeof vl, "%s/t10k-labels.idx1-ubyte", data_dir);

	/* original */
	struct MultilayerPerceptron orig = multilayerperceptron_create(L, (int*)sizes);
	srand(seed);
	for (int i = 0; i < L - 1; i++) {
		vector_apply_unary_operation(orig.biases[i], &func_std_norm_dist);
		matrix_random_init(&orig.weights[i]);
	}
	nn_model init;
	nn_model_create(&init, L, sizes);
	srand(seed);
	nn_model_init_like_original(&init);
	double d0 = model_diff(&init, &orig, NULL);
	printf("  initialisation vs original: max |diff| = %g %s\n", d0, d0 == 0 ? "(bit-identical)" : "");
	if (d0 != 0) failures++;

	struct LabeledData otrain = read_labeled_image_files(ti, tl);
	struct LabeledData otest = read_labeled_image_files(vi, vl);
	int full_train = otrain.size, full_test = otest.size;
	otrain.size = NTRAIN;
	otest.size = NTEST;
	srand(seed2);
	sgd(orig, otrain, otest, B, EPOCHS, lr);
	otrain.size = full_train;
	otest.size = full_test;

	nn_dataset train, test;
	nn_dataset_load(&train, ti, tl);
	nn_dataset_load(&test, vi, vl);
	train.count = NTRAIN;

	for (int bi = 0; bi < nb; bi++) {
		const nn_kernels* K = nn_find_kernels(backends[bi]);
		if (K && K->available && !K->available()) continue;
		nn_model m;
		nn_model_copy(&m, &init);
		nn_train_config cfg = { backends[bi], 1, B, EPOCHS, lr, 0 };
		nn_trainer* t = nn_trainer_create(&m, &train, &test, &cfg);
		if (!t) continue;
		srand(seed2);
		for (int e = 0; e < EPOCHS; e++) nn_trainer_epoch(t);
		nn_trainer_sync(t);
		double mw;
		double d = model_diff(&m, &orig, &mw);
		if (K && K->reduced_precision > 0) {
			/* bf16 inputs: the trajectory legitimately diverges, so compare what
			 * matters -- test accuracy of the trained networks */
			nn_model om;
			nn_model_create(&om, L, sizes);
			for (int l = 0; l < L - 1; l++) {
				for (int j = 0; j < sizes[l + 1]; j++) {
					memcpy(om.W[l] + (size_t)j * om.ld[l], orig.weights[l].elements[j], sizeof(float) * sizes[l]);
					om.b[l][j] = orig.biases[l].elements[j];
				}
			}
			int ca = 0, cb = 0;
			const int NEVAL = 2000;
			for (int i = 0; i < NEVAL; i++) {
				ca += nn_predict(&om, test.images + (size_t)i * test.ld, NULL) == test.labels[i];
				cb += nn_predict(&m, test.images + (size_t)i * test.ld, NULL) == test.labels[i];
			}
			int ok = abs(ca - cb) <= NEVAL * 3 / 100;
			printf("  %-8s vs original after %d epochs on %d samples: max |dW| = %.2e (reduced precision); "
				"test accuracy %.2f%% vs original %.2f%% %s\n",
				backends[bi], EPOCHS, NTRAIN, d, 100.0 * cb / NEVAL, 100.0 * ca / NEVAL, ok ? "ok" : "FAIL");
			if (!ok) failures++;
			nn_model_free(&om);
			nn_trainer_free(t);
			nn_model_free(&m);
			continue;
		}
		/* the original takes sigmoid'(z) via exp(z) again in double; we use a(1-a)
		 * in float, and sum in a different order -> expect ~1e-4 drift after
		 * 400 SGD steps, not more. */
		int ok = d < 2e-3;
		printf("  %-8s vs original after %d epochs on %d samples: max |dW| = %.2e (max |W| = %.2f) %s\n",
			backends[bi], EPOCHS, NTRAIN, d, mw, ok ? "ok" : "FAIL");
		if (!ok) failures++;
		nn_trainer_free(t);
		nn_model_free(&m);
	}
	train.count = 60000;
	nn_dataset_free(&train);
	nn_dataset_free(&test);
	nn_model_free(&init);
	multilayerperceptron_free(&orig);
	free_labeled_data(otrain);
	free_labeled_data(otest);
}
#endif

int main(int argc, char** argv) {
	srand(1);
	int n;
	const nn_kernels* const* all = nn_all_kernels(&n);
	printf("[kernels vs double-precision reference]\n");
	/* NNTEST_ONLY=name restricts the run to one backend */
	const char* only = getenv("NNTEST_ONLY");
	for (int i = 0; i < n; i++) {
		if (only && strcmp(only, all[i]->name) != 0) continue;
		if (all[i]->available && !all[i]->available()) {
			printf("  %-8s skipped (not supported on this CPU)\n", all[i]->name);
			continue;
		}
		test_kernels(all[i], 1);
		test_kernels(all[i], 4);
	}
	nn_threads = 1;
#ifdef NN_TEST_ORIGINAL
	if (argc > 1) data_dir = argv[1];
	printf("[fast engine vs original multilayer_perceptron.c]\n");
	const char* names[16];
	int nb = 0;
	for (int i = 0; i < n && nb < 15; i++)
		if (!only || strcmp(only, all[i]->name) == 0) names[nb++] = all[i]->name;
#ifdef NN_HAVE_CUDA
	if (!only || strcmp(only, "cuda") == 0) names[nb++] = "cuda";
#endif
	test_against_original(names, nb);
#else
	(void)argc;
	(void)argv;
#endif
	printf(failures ? "\n%d FAILURE(S)\n" : "\nall tests passed\n", failures);
	return failures != 0;
}
