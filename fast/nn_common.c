#include "nn.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#if defined(_WIN32)
#include <malloc.h>
#include <windows.h>
#else
#include <time.h>
#include <unistd.h>
#endif

int nn_threads = 1;

/* ----------------------------------------------------------- CPU features */

#if defined(_MSC_VER) && (defined(_M_X64) || defined(_M_IX86))
#include <intrin.h>
static void cpuid(int leaf, int sub, unsigned r[4]) {
	int t[4];
	__cpuidex(t, leaf, sub);
	for (int i = 0; i < 4; i++) r[i] = (unsigned)t[i];
}
static unsigned long long xgetbv0(void) { return _xgetbv(0); }
#define NN_X86_CPUID 1
#elif (defined(__GNUC__) || defined(__clang__)) && (defined(__x86_64__) || defined(__i386__))
#include <cpuid.h>
static void cpuid(int leaf, int sub, unsigned r[4]) { __cpuid_count(leaf, sub, r[0], r[1], r[2], r[3]); }
static unsigned long long xgetbv0(void) {
	unsigned lo, hi;
	__asm__ volatile("xgetbv" : "=a"(lo), "=d"(hi) : "c"(0));
	return ((unsigned long long)hi << 32) | lo;
}
#define NN_X86_CPUID 1
#endif

int nn_cpu_supports(const char* f) {
#ifdef NN_X86_CPUID
	unsigned r1[4], r7[4] = { 0, 0, 0, 0 }, r0[4];
	cpuid(0, 0, r0);
	cpuid(1, 0, r1);
	if (r0[0] >= 7) cpuid(7, 0, r7);
	const int osxsave = (r1[2] >> 27) & 1;
	const unsigned long long xcr0 = osxsave ? xgetbv0() : 0;
	const int os_avx = (xcr0 & 0x6) == 0x6;          /* XMM + YMM state */
	const int os_avx512 = (xcr0 & 0xe6) == 0xe6;     /* + opmask, ZMM_Hi256, Hi16_ZMM */
	if (!strcmp(f, "fma")) return os_avx && ((r1[2] >> 12) & 1);
	if (!strcmp(f, "avx2")) return os_avx && ((r7[1] >> 5) & 1);
	if (!strcmp(f, "avx512f")) return os_avx512 && ((r7[1] >> 16) & 1);
	return 0;
#else
	(void)f;
	return 0;
#endif
}

int nn_cpu_count(void) {
#if defined(_WIN32)
	SYSTEM_INFO si;
	GetSystemInfo(&si);
	return (int)si.dwNumberOfProcessors;
#else
	long n = sysconf(_SC_NPROCESSORS_ONLN);
	return n > 0 ? (int)n : 1;
#endif
}

/* --------------------------------------------------------------- memory */

void* nn_alloc(size_t bytes) {
	if (bytes == 0) bytes = NN_ALIGN;
	bytes = (bytes + NN_ALIGN - 1) / NN_ALIGN * NN_ALIGN;
#if defined(_WIN32)
	void* p = _aligned_malloc(bytes, NN_ALIGN);
#else
	void* p = NULL;
	if (posix_memalign(&p, NN_ALIGN, bytes) != 0) p = NULL;
#endif
	if (!p) {
		fprintf(stderr, "nn_alloc: out of memory (%zu bytes)\n", bytes);
		exit(1);
	}
	memset(p, 0, bytes);
	return p;
}

void nn_free(void* p) {
#if defined(_WIN32)
	_aligned_free(p);
#else
	free(p);
#endif
}

double nn_now(void) {
#if defined(_WIN32)
	LARGE_INTEGER f, c;
	QueryPerformanceFrequency(&f);
	QueryPerformanceCounter(&c);
	return (double)c.QuadPart / (double)f.QuadPart;
#else
	struct timespec ts;
	clock_gettime(CLOCK_MONOTONIC, &ts);
	return ts.tv_sec + ts.tv_nsec * 1e-9;
#endif
}

/* -------------------------------------------------------------- dataset */

static int read_be32(FILE* f, int* out) {
	unsigned char b[4];
	if (fread(b, 1, 4, f) != 4) return 0;
	*out = (b[0] << 24) | (b[1] << 16) | (b[2] << 8) | b[3];
	return 1;
}

int nn_dataset_load(nn_dataset* d, const char* image_file, const char* label_file) {
	memset(d, 0, sizeof(*d));
	FILE* fi = fopen(image_file, "rb");
	FILE* fl = fopen(label_file, "rb");
	if (!fi || !fl) {
		fprintf(stderr, "could not open %s / %s\n", image_file, label_file);
		if (fi) fclose(fi);
		if (fl) fclose(fl);
		return 0;
	}
	int magic, count, rows, cols, lmagic, lcount;
	if (!read_be32(fi, &magic) || !read_be32(fi, &count) || !read_be32(fi, &rows) ||
		!read_be32(fi, &cols) || !read_be32(fl, &lmagic) || !read_be32(fl, &lcount) ||
		magic != 0x803 || lmagic != 0x801 || count != lcount) {
		fprintf(stderr, "bad MNIST header in %s / %s\n", image_file, label_file);
		fclose(fi);
		fclose(fl);
		return 0;
	}
	d->count = count;
	d->pixels = rows * cols;
	d->ld = nn_pad(d->pixels);
	d->images = nn_alloc((size_t)count * d->ld * sizeof(float));
	d->labels = nn_alloc((size_t)count);

	size_t total = (size_t)count * d->pixels;
	unsigned char* raw = malloc(total);
	int ok = raw && fread(raw, 1, total, fi) == total && fread(d->labels, 1, count, fl) == (size_t)count;
	if (ok) {
		for (int i = 0; i < count; i++)
			for (int j = 0; j < d->pixels; j++)
				d->images[(size_t)i * d->ld + j] = (float)raw[(size_t)i * d->pixels + j] / 256.0f;
	}
	free(raw);
	fclose(fi);
	fclose(fl);
	if (!ok) {
		fprintf(stderr, "short read in %s / %s\n", image_file, label_file);
		nn_dataset_free(d);
	}
	return ok;
}

void nn_dataset_free(nn_dataset* d) {
	nn_free(d->images);
	nn_free(d->labels);
	memset(d, 0, sizeof(*d));
}

/* ---------------------------------------------------------------- model */

int nn_model_create(nn_model* m, int layer_count, const int* sizes) {
	memset(m, 0, sizeof(*m));
	if (layer_count < 2 || layer_count > NN_MAX_LAYERS) return 0;
	m->layer_count = layer_count;
	for (int l = 0; l < layer_count; l++) {
		if (sizes[l] < 1) return 0;
		m->sizes[l] = sizes[l];
		m->ld[l] = nn_pad(sizes[l]);
	}
	for (int l = 0; l < layer_count - 1; l++) {
		m->W[l] = nn_alloc((size_t)m->sizes[l + 1] * m->ld[l] * sizeof(float));
		m->b[l] = nn_alloc((size_t)m->ld[l + 1] * sizeof(float));
	}
	return 1;
}

void nn_model_free(nn_model* m) {
	for (int l = 0; l < m->layer_count - 1; l++) {
		nn_free(m->W[l]);
		nn_free(m->b[l]);
	}
	memset(m, 0, sizeof(*m));
}

int nn_model_copy(nn_model* dst, const nn_model* src) {
	if (!nn_model_create(dst, src->layer_count, src->sizes)) return 0;
	for (int l = 0; l < src->layer_count - 1; l++) {
		memcpy(dst->W[l], src->W[l], (size_t)src->sizes[l + 1] * src->ld[l] * sizeof(float));
		memcpy(dst->b[l], src->b[l], (size_t)src->ld[l + 1] * sizeof(float));
	}
	return 1;
}

/* Bit-for-bit the same as util/math_utils.c generate_std_norm_dist(). */
static float original_std_norm(void) {
	float irwin_hall_var = 0.0f;
	for (int i = 0; i < 12; i++) irwin_hall_var += (float)rand() / (float)RAND_MAX;
	double v = irwin_hall_var - 6.;
	if (v < -1.) v = -1.;
	if (v > 1.) v = 1.;
	return (float)v;
}

void nn_model_init_like_original(nn_model* m) {
	/* main.c: for each layer, biases first, then weights row by row */
	for (int l = 0; l < m->layer_count - 1; l++) {
		for (int j = 0; j < m->sizes[l + 1]; j++) m->b[l][j] = original_std_norm();
		for (int j = 0; j < m->sizes[l + 1]; j++)
			for (int k = 0; k < m->sizes[l]; k++) m->W[l][(size_t)j * m->ld[l] + k] = original_std_norm();
	}
}

int nn_model_save(const nn_model* m, const char* path) {
	FILE* f = fopen(path, "wb");
	if (!f) return 0;
	fwrite(&m->layer_count, sizeof(int), 1, f);
	fwrite(m->sizes, sizeof(int), m->layer_count, f);
	for (int l = 0; l < m->layer_count - 1; l++) {
		for (int j = 0; j < m->sizes[l + 1]; j++)
			fwrite(m->W[l] + (size_t)j * m->ld[l], sizeof(float), m->sizes[l], f);
		fwrite(m->b[l], sizeof(float), m->sizes[l + 1], f);
	}
	fclose(f);
	return 1;
}

int nn_model_load(nn_model* m, const char* path) {
	FILE* f = fopen(path, "rb");
	if (!f) return 0;
	int layer_count, sizes[NN_MAX_LAYERS];
	int ok = fread(&layer_count, sizeof(int), 1, f) == 1 && layer_count >= 2 && layer_count <= NN_MAX_LAYERS &&
		fread(sizes, sizeof(int), layer_count, f) == (size_t)layer_count &&
		nn_model_create(m, layer_count, sizes);
	for (int l = 0; ok && l < layer_count - 1; l++) {
		for (int j = 0; ok && j < sizes[l + 1]; j++)
			ok = fread(m->W[l] + (size_t)j * m->ld[l], sizeof(float), sizes[l], f) == (size_t)sizes[l];
		ok = ok && fread(m->b[l], sizeof(float), sizes[l + 1], f) == (size_t)sizes[l + 1];
	}
	fclose(f);
	if (!ok && m->layer_count) nn_model_free(m);
	return ok;
}

/* Straightforward scalar forward pass in double precision. */
int nn_predict(const nn_model* m, const float* x, float* out_scores) {
	int maxn = 0;
	for (int l = 0; l < m->layer_count; l++) maxn = m->sizes[l] > maxn ? m->sizes[l] : maxn;
	double* buf[2] = { malloc(sizeof(double) * maxn), malloc(sizeof(double) * maxn) };
	int cur = 0;
	for (int k = 0; k < m->sizes[0]; k++) buf[0][k] = x[k];
	for (int l = 0; l < m->layer_count - 1; l++) {
		for (int j = 0; j < m->sizes[l + 1]; j++) {
			double z = m->b[l][j];
			const float* w = m->W[l] + (size_t)j * m->ld[l];
			for (int k = 0; k < m->sizes[l]; k++) z += w[k] * buf[cur][k];
			buf[cur ^ 1][j] = 1.0 / (1.0 + exp(-z));
		}
		cur ^= 1;
	}
	int n = m->sizes[m->layer_count - 1], best = 0;
	for (int j = 0; j < n; j++) {
		if (out_scores) out_scores[j] = (float)buf[cur][j];
		if (buf[cur][j] > buf[cur][best]) best = j;
	}
	free(buf[0]);
	free(buf[1]);
	return best;
}
