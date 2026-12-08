/*
 * Headless driver for the ORIGINAL NNDigitKit training code.
 *
 * It does exactly what main.c does after the "Start SGD" button is pressed,
 * calling the original, unmodified multilayer_perceptron.c / linalg / util
 * code.  The original sources are compiled with -Dprintf=baseline_printf so
 * the per-epoch "Correct: ..." line can be timestamped without editing them.
 */
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

/* same include order as the original multilayer_perceptron.c (the headers are cyclic) */
#include "../multilayer_perceptron.h"
#include "../util/math_utils.h"
#include "../util/file.h"
#include "../linalg/vector.h"
#include "../linalg/matrix.h"

static double now(void) {
	struct timespec ts;
	clock_gettime(CLOCK_MONOTONIC, &ts);
	return ts.tv_sec + ts.tv_nsec * 1e-9;
}

static double last_mark;
static double epoch_times[1000];
static int epoch_count;
static int quiet;

int baseline_printf(const char* fmt, ...) {
	double t = now();
	if (strncmp(fmt, "Correct", 7) == 0 && epoch_count < 1000) {
		epoch_times[epoch_count++] = t - last_mark;
		last_mark = t;
	}
	if (quiet) return 0;
	va_list ap;
	va_start(ap, fmt);
	int r = vprintf(fmt, ap);
	va_end(ap);
	fflush(stdout);
	return r;
}

int main(int argc, char** argv) {
	int layer_sizes[8] = { 784, 30, 10 }, layer_count = 3;
	int minibatch_size = 10, epochs = 30;
	float learning_rate = 3.0f;
	unsigned seed = 1698931523u;
	const char* data = "mnist";
	for (int i = 1; i < argc; i++) {
		if (!strcmp(argv[i], "--quiet")) { quiet = 1; continue; }
		if (i + 1 >= argc) break;
		if (!strcmp(argv[i], "--layers")) {
			layer_count = 0;
			for (char* s = argv[++i]; *s && layer_count < 8;) {
				layer_sizes[layer_count++] = atoi(s);
				while (*s && *s != ',') s++;
				if (*s) s++;
			}
		}
		else if (!strcmp(argv[i], "--batch")) minibatch_size = atoi(argv[++i]);
		else if (!strcmp(argv[i], "--epochs")) epochs = atoi(argv[++i]);
		else if (!strcmp(argv[i], "--lr")) learning_rate = (float)atof(argv[++i]);
		else if (!strcmp(argv[i], "--seed")) seed = (unsigned)strtoul(argv[++i], NULL, 10);
		else if (!strcmp(argv[i], "--data")) data = argv[++i];
	}
	char ti[512], tl[512], vi[512], vl[512];
	snprintf(ti, sizeof ti, "%s/train-images.idx3-ubyte", data);
	snprintf(tl, sizeof tl, "%s/train-labels.idx1-ubyte", data);
	snprintf(vi, sizeof vi, "%s/t10k-images.idx3-ubyte", data);
	snprintf(vl, sizeof vl, "%s/t10k-labels.idx1-ubyte", data);

	/* --- identical to main.c after the GUI loop --- */
	struct MultilayerPerceptron neural_network = multilayerperceptron_create(layer_count, layer_sizes);
	srand(seed);
	struct LabeledData training_data = read_labeled_image_files(ti, tl);
	struct LabeledData testing_data = read_labeled_image_files(vi, vl);
	for (int i = 0; i < layer_count - 1; i++) {
		vector_apply_unary_operation(neural_network.biases[i], &func_std_norm_dist);
		matrix_random_init(&neural_network.weights[i]);
	}

	last_mark = now();
	double t0 = last_mark;
	sgd(neural_network, training_data, testing_data, minibatch_size, epochs, learning_rate);
	double total = now() - t0;

	/* time the original evaluation loop on its own so it can be separated out */
	double e0 = now();
	int correct = 0;
	for (int test = 0; test < testing_data.size; test++) {
		struct Vector out = feed_forward(neural_network.layer_count, neural_network.weights,
			neural_network.biases, &testing_data.images[test]);
		int ans = 0;
		for (int j = 0; j < out.length; j++)
			if (out.elements[j] > out.elements[ans]) ans = j;
		correct += ans == testing_data.labels[test];
		vector_free(out);
	}
	double eval = now() - e0;

	double best = 1e30;
	for (int e = 0; e < epoch_count; e++)
		if (epoch_times[e] - eval < best) best = epoch_times[e] - eval;

	fprintf(stdout, "RESULT backend=original threads=1 layers=");
	for (int l = 0; l < layer_count; l++) fprintf(stdout, l ? ",%d" : "%d", layer_sizes[l]);
	fprintf(stdout, " batch=%d epochs=%d train_s_per_epoch=%.4f best_epoch_s=%.4f eval_s=%.4f accuracy=%.4f\n",
		minibatch_size, epochs, epochs ? (total - eval * epochs) / epochs : 0.0, best, eval,
		(double)correct / testing_data.size);

	multilayerperceptron_free(&neural_network);
	free_labeled_data(training_data);
	free_labeled_data(testing_data);
	return 0;
}
