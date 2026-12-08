/*
 * Minimal CUDA emulator for testing fast/cuda_backend.cu on machines without
 * a GPU.  Compile the backend with a C++ compiler and -DNN_CUDA_EMULATE.
 *
 *  - Every CUDA thread of a block is a ucontext coroutine on one OS thread;
 *    __syncthreads() yields to a round-robin scheduler, which gives exact
 *    barrier semantics (all threads reach the barrier before any passes it).
 *  - Blocks run one after another; __shared__ arrays are function statics,
 *    which is correct because only one block is alive at a time.
 *  - Device memory is host memory; streams are synchronous; stream capture
 *    records the launches and cudaGraphLaunch replays them.
 *
 * Only the subset of the runtime API that cuda_backend.cu uses is provided.
 * This checks the kernels' indexing, tiling, barriers, epilogues and the
 * host orchestration (including graph replay) -- not GPU performance.
 */
#ifndef NN_CUDA_EMU_H
#define NN_CUDA_EMU_H

#include <ucontext.h>

#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <mutex>
#include <vector>

/* ------------------------------------------------------------ language */
#define __global__
#define __device__
#define __host__
#define __shared__ static
#define __launch_bounds__(...)
#define __expf expf

struct dim3 {
	unsigned x, y, z;
	dim3(unsigned x_ = 1, unsigned y_ = 1, unsigned z_ = 1) : x(x_), y(y_), z(z_) {}
};
struct float4 {
	float x, y, z, w;
};

static dim3 threadIdx, blockIdx, blockDim, gridDim;

/* ------------------------------------------------------------ scheduler */
namespace nn_emu {
static ucontext_t main_ctx;
static std::vector<ucontext_t> ctx;
static std::vector<char> done;
static std::vector<std::vector<char>> stacks;
static const std::function<void()>* body;
static int current;
static const size_t STACK = 64 * 1024;

static void trampoline(int i) {
	(*body)();
	done[i] = 1;
	swapcontext(&ctx[i], &main_ctx);
}

static void set_thread(int t) {
	threadIdx = dim3(t % blockDim.x, (t / blockDim.x) % blockDim.y, t / (blockDim.x * blockDim.y));
}

static void run_block(const std::function<void()>& fn) {
	const int n = (int)(blockDim.x * blockDim.y * blockDim.z);
	if ((int)stacks.size() < n) {
		stacks.resize(n);
		ctx.resize(n);
		done.resize(n);
	}
	body = &fn;
	for (int i = 0; i < n; i++) {
		if (stacks[i].empty()) stacks[i].resize(STACK);
		getcontext(&ctx[i]);
		ctx[i].uc_stack.ss_sp = stacks[i].data();
		ctx[i].uc_stack.ss_size = STACK;
		ctx[i].uc_link = &main_ctx;
		makecontext(&ctx[i], (void (*)())trampoline, 1, i);
		done[i] = 0;
	}
	for (int remaining = n; remaining > 0;) {
		remaining = 0;
		for (int i = 0; i < n; i++) {
			if (done[i]) continue;
			current = i;
			set_thread(i);
			swapcontext(&main_ctx, &ctx[i]);
			if (!done[i]) remaining++;
		}
	}
}

static void launch_now(dim3 grid, dim3 block, const std::function<void()>& fn) {
	gridDim = grid;
	blockDim = block;
	for (unsigned z = 0; z < grid.z; z++)
		for (unsigned y = 0; y < grid.y; y++)
			for (unsigned x = 0; x < grid.x; x++) {
				blockIdx = dim3(x, y, z);
				run_block(fn);
			}
}

struct Graph {
	std::vector<std::function<void()>> ops;
};
static bool capturing = false;
static Graph* capture_graph = nullptr;
static std::mutex atomic_mutex;
} // namespace nn_emu

static inline void __syncthreads() {
	const int i = nn_emu::current;
	swapcontext(&nn_emu::ctx[i], &nn_emu::main_ctx);
	nn_emu::current = i;
	nn_emu::set_thread(i);
}

static inline void nn_emu_launch(dim3 grid, dim3 block, std::function<void()> fn) {
	if (nn_emu::capturing) {
		nn_emu::capture_graph->ops.push_back([=] { nn_emu::launch_now(grid, block, fn); });
		return;
	}
	nn_emu::launch_now(grid, block, fn);
}

#define NN_LAUNCH(kernel, grid, block, stream, ...) \
	nn_emu_launch(dim3(grid), dim3(block), [=]() { kernel(__VA_ARGS__); })

template <typename T>
static inline T atomicAdd(T* p, T v) {
	std::lock_guard<std::mutex> g(nn_emu::atomic_mutex);
	T old = *p;
	*p = old + v;
	return old;
}

/* ------------------------------------------------------------- runtime */
typedef int cudaError_t;
enum { cudaSuccess = 0 };
enum cudaMemcpyKind { cudaMemcpyHostToDevice, cudaMemcpyDeviceToHost, cudaMemcpyDeviceToDevice };
enum { cudaStreamNonBlocking = 1 };
enum { cudaStreamCaptureModeThreadLocal = 1 };
typedef void* cudaStream_t;
typedef nn_emu::Graph* cudaGraph_t;
typedef nn_emu::Graph* cudaGraphExec_t;
struct cudaDeviceProp {
	char name[256];
	int major, minor, multiProcessorCount;
};

static inline const char* cudaGetErrorName(cudaError_t) { return "cudaEmuError"; }
static inline const char* cudaGetErrorString(cudaError_t) { return "emulated CUDA error"; }
static inline cudaError_t cudaGetLastError() { return cudaSuccess; }
static inline cudaError_t cudaGetDeviceCount(int* n) { *n = 1; return cudaSuccess; }
static inline cudaError_t cudaGetDeviceProperties(cudaDeviceProp* p, int) {
	strcpy(p->name, "CPU emulator (tests/cuda_emu.h)");
	p->major = 0;
	p->minor = 0;
	p->multiProcessorCount = 1;
	return cudaSuccess;
}
static inline cudaError_t cudaStreamCreateWithFlags(cudaStream_t* s, int) { *s = nullptr; return cudaSuccess; }
static inline cudaError_t cudaStreamDestroy(cudaStream_t) { return cudaSuccess; }
static inline cudaError_t cudaStreamSynchronize(cudaStream_t) { return cudaSuccess; }
template <typename T>
static inline cudaError_t cudaMalloc(T** p, size_t bytes) {
	*p = (T*)aligned_alloc(256, (bytes + 255) / 256 * 256);
	return *p ? cudaSuccess : 2;
}
static inline cudaError_t cudaFree(void* p) { free(p); return cudaSuccess; }
static inline cudaError_t cudaMemcpy(void* d, const void* s, size_t n, cudaMemcpyKind) { memcpy(d, s, n); return cudaSuccess; }
static inline cudaError_t cudaMemcpyAsync(void* d, const void* s, size_t n, cudaMemcpyKind k, cudaStream_t) {
	return cudaMemcpy(d, s, n, k);
}
static inline cudaError_t cudaMemset(void* d, int v, size_t n) { memset(d, v, n); return cudaSuccess; }
static inline cudaError_t cudaMemsetAsync(void* d, int v, size_t n, cudaStream_t) { return cudaMemset(d, v, n); }
static inline cudaError_t cudaStreamBeginCapture(cudaStream_t, int) {
	nn_emu::capturing = true;
	nn_emu::capture_graph = new nn_emu::Graph();
	return cudaSuccess;
}
static inline cudaError_t cudaStreamEndCapture(cudaStream_t, cudaGraph_t* g) {
	nn_emu::capturing = false;
	*g = nn_emu::capture_graph;
	nn_emu::capture_graph = nullptr;
	return cudaSuccess;
}
static inline cudaError_t cudaGraphInstantiate(cudaGraphExec_t* e, cudaGraph_t g, void*, void*, int) {
	*e = new nn_emu::Graph(*g);
	return cudaSuccess;
}
static inline cudaError_t cudaGraphDestroy(cudaGraph_t g) { delete g; return cudaSuccess; }
static inline cudaError_t cudaGraphExecDestroy(cudaGraphExec_t e) { delete e; return cudaSuccess; }
static inline cudaError_t cudaGraphLaunch(cudaGraphExec_t e, cudaStream_t) {
	for (auto& op : e->ops) op();
	return cudaSuccess;
}

#endif
