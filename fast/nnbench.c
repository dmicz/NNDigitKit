/*
 * nnbench -- headless trainer / benchmark for the fast engine.
 *
 *   nnbench --backend avx512 --threads 4 --layers 784,30,10 --batch 10 --epochs 30 --lr 3
 *   nnbench --list
 */
#include "nn.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static void usage(void) {
	printf(
		"usage: nnbench [options]\n"
		"  --backend NAME   kernel set (see --list) or 'cuda'        [avx512 if supported]\n"
		"  --threads N      CPU threads for the kernels               [1]\n"
		"  --layers A,B,..  layer sizes incl. input and output        [784,30,10]\n"
		"  --batch N        mini-batch size                            [10]\n"
		"  --epochs N       epochs                                     [30]\n"
		"  --lr X           learning rate                              [3.0]\n"
		"  --seed N         srand() seed                               [1698931523]\n"
		"  --data DIR       directory holding the MNIST idx files      [mnist]\n"
		"  --load FILE      start from a saved model (original .bin format)\n"
		"  --save FILE      save the trained model (original .bin format)\n"
		"  --no-eval        skip per-epoch evaluation (only evaluate at the end)\n"
		"  --quiet          only print the final RESULT line\n"
		"  --list           list the backends compiled into this binary\n");
}

static int parse_layers(const char* s, int* sizes) {
	int n = 0;
	while (*s && n < NN_MAX_LAYERS) {
		sizes[n++] = atoi(s);
		while (*s && *s != ',') s++;
		if (*s == ',') s++;
	}
	return n;
}

int main(int argc, char** argv) {
	nn_train_config cfg = { 0 };
	cfg.backend = NULL;
	cfg.threads = 1;
	cfg.minibatch = 10;
	cfg.epochs = 30;
	cfg.learning_rate = 3.0f;
	unsigned seed = 1698931523u;
	int sizes[NN_MAX_LAYERS] = { 784, 30, 10 }, layer_count = 3;
	const char* data_dir = "mnist";
	const char *load = NULL, *save = NULL;
	int quiet = 0, eval_each = 1;

	for (int i = 1; i < argc; i++) {
		const char* a = argv[i];
		const char* v = i + 1 < argc ? argv[i + 1] : NULL;
#define OPT(name) (strcmp(a, name) == 0 && v && ++i)
		if (strcmp(a, "--list") == 0) {
			int n;
			const nn_kernels* const* all = nn_all_kernels(&n);
			for (int k = 0; k < n; k++)
				printf("%-8s %-3s %s\n", all[k]->name, (!all[k]->available || all[k]->available()) ? "yes" : "no",
					all[k]->description);
#ifdef NN_HAVE_CUDA
			printf("%-8s %-3s %s\n", "cuda", "?", "CUDA: whole training step on the GPU, CUDA-graph launched");
#endif
			return 0;
		}
		else if (strcmp(a, "--help") == 0 || strcmp(a, "-h") == 0) {
			usage();
			return 0;
		}
		else if (strcmp(a, "--quiet") == 0) quiet = 1;
		else if (strcmp(a, "--no-eval") == 0) eval_each = 0;
		else if (OPT("--backend")) cfg.backend = v;
		else if (OPT("--threads")) cfg.threads = atoi(v);
		else if (OPT("--layers")) layer_count = parse_layers(v, sizes);
		else if (OPT("--batch")) cfg.minibatch = atoi(v);
		else if (OPT("--epochs")) cfg.epochs = atoi(v);
		else if (OPT("--lr")) cfg.learning_rate = (float)atof(v);
		else if (OPT("--seed")) seed = (unsigned)strtoul(v, NULL, 10);
		else if (OPT("--data")) data_dir = v;
		else if (OPT("--load")) load = v;
		else if (OPT("--save")) save = v;
		else {
			fprintf(stderr, "unknown or incomplete option '%s'\n", a);
			usage();
			return 1;
		}
#undef OPT
	}
	if (!cfg.backend) {
		const nn_kernels* k = nn_find_kernels("avx512");
		cfg.backend = (k && k->available()) ? "avx512" : nn_find_kernels("neon") ? "neon" : "scalar";
	}
	if (cfg.minibatch < 1 || cfg.epochs < 0 || cfg.threads < 1) {
		fprintf(stderr, "invalid batch/epochs/threads\n");
		return 1;
	}

	char ti[512], tl[512], vi[512], vl[512];
	snprintf(ti, sizeof ti, "%s/train-images.idx3-ubyte", data_dir);
	snprintf(tl, sizeof tl, "%s/train-labels.idx1-ubyte", data_dir);
	snprintf(vi, sizeof vi, "%s/t10k-images.idx3-ubyte", data_dir);
	snprintf(vl, sizeof vl, "%s/t10k-labels.idx1-ubyte", data_dir);

	nn_model model;
	if (load) {
		if (!nn_model_load(&model, load)) {
			fprintf(stderr, "could not load model %s\n", load);
			return 1;
		}
		srand(seed);
	}
	else {
		if (!nn_model_create(&model, layer_count, sizes)) {
			fprintf(stderr, "invalid layer configuration\n");
			return 1;
		}
		srand(seed); /* same order as the original main.c */
		nn_model_init_like_original(&model);
	}

	nn_dataset train, test;
	if (!nn_dataset_load(&train, ti, tl) || !nn_dataset_load(&test, vi, vl)) return 1;

	nn_trainer* t = nn_trainer_create(&model, &train, &test, &cfg);
	if (!t) return 1;

	char layers_str[128] = "";
	for (int l = 0; l < model.layer_count; l++) {
		char tmp[16];
		snprintf(tmp, sizeof tmp, l ? ",%d" : "%d", model.sizes[l]);
		strcat(layers_str, tmp);
	}
	if (!quiet)
		printf("backend=%s threads=%d layers=%s batch=%d epochs=%d lr=%g seed=%u\n", cfg.backend, cfg.threads,
			layers_str, cfg.minibatch, cfg.epochs, cfg.learning_rate, seed);

	double train_time = 0.0, eval_time = 0.0, best_epoch = 1e30;
	int evals = 0;
	nn_eval_result r = { 0, 0 };
	for (int e = 0; e < cfg.epochs; e++) {
		double t0 = nn_now();
		nn_trainer_epoch(t);
		nn_trainer_sync(t); /* includes GPU completion in the timing */
		double t1 = nn_now();
		train_time += t1 - t0;
		if (t1 - t0 < best_epoch) best_epoch = t1 - t0;
		if (eval_each || e == cfg.epochs - 1) {
			r = nn_trainer_evaluate(t);
			double t2 = nn_now();
			eval_time += t2 - t1;
			evals++;
			if (!quiet)
				printf("Correct: %d/%d\tAccuracy: %f\tCost: %f\tEpoch: %d/%d\ttrain %.3fs\teval %.3fs\n", r.correct,
					test.count, (float)r.correct / test.count, r.cost, e + 1, cfg.epochs, t1 - t0, t2 - t1);
		}
	}
	if (cfg.epochs == 0) r = nn_trainer_evaluate(t);
	nn_trainer_sync(t);

	if (save && !nn_model_save(&model, save)) fprintf(stderr, "could not save %s\n", save);

	printf("RESULT backend=%s threads=%d layers=%s batch=%d epochs=%d train_s_per_epoch=%.4f best_epoch_s=%.4f "
		"eval_s=%.4f accuracy=%.4f\n",
		cfg.backend, cfg.threads, layers_str, cfg.minibatch, cfg.epochs,
		cfg.epochs ? train_time / cfg.epochs : 0.0, cfg.epochs ? best_epoch : 0.0, evals ? eval_time / evals : 0.0,
		(double)r.correct / test.count);

	nn_trainer_free(t);
	nn_dataset_free(&train);
	nn_dataset_free(&test);
	nn_model_free(&model);
	return 0;
}
