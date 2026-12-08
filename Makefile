# NNDigitKit headless build (Linux / macOS).  The GUI app is still built with
# the Visual Studio project; this Makefile builds the benchmark tools:
#
#   build/nnbench        fast engine, every CPU backend for this machine
#   build/baseline       the ORIGINAL training code, unmodified, headless
#   build/nntest         correctness tests (kernels vs reference, engine vs original)
#
#   make                 build everything for the host
#   make CUDA=1          also build the CUDA backend (needs nvcc)
#   make BLAS=0          build without the BLAS backend
#   make OMP=0           build without OpenMP threading
#   make CROSS=aarch64   cross-compile for 64-bit ARM Linux (test NEON under qemu)
#   make CUDA_EMU=1      build the CUDA backend against tests/cuda_emu.h, a CPU
#                        emulator, so its kernels can be tested without a GPU
#
# On macOS (Apple Silicon) the NEON and Accelerate backends are selected
# automatically; install libomp from Homebrew for multi-threading.

BUILD   ?= build
CUDA    ?= 0
BLAS    ?= 1
OMP     ?= 1
NVCC    ?= nvcc
CUDA_ARCH ?= -gencode arch=compute_70,code=sm_70 -gencode arch=compute_80,code=sm_80 \
             -gencode arch=compute_86,code=sm_86 -gencode arch=compute_89,code=sm_89 \
             -gencode arch=compute_90,code=[sm_90,compute_90]

UNAME_S := $(shell uname -s)
ifeq ($(CROSS),aarch64)
  CC      := aarch64-linux-gnu-gcc
  ARCH    := aarch64
  BUILD   := build-aarch64
  BLAS    := 0
  LDFLAGS += -static
else
  ARCH    := $(shell uname -m)
endif

IS_CLANG := $(shell $(CC) --version 2>/dev/null | grep -c clang)

CFLAGS  ?= -O3
CFLAGS  += -std=gnu11 -Wall -Wno-unknown-pragmas -Ifast
LDLIBS  += -lm

ifeq ($(IS_CLANG),0)
  NOVEC := -fno-tree-vectorize -fno-tree-slp-vectorize
else
  NOVEC := -fno-vectorize -fno-slp-vectorize
endif
AUTOVEC := -fno-math-errno -fassociative-math -fno-signed-zeros -fno-trapping-math

# --------------------------------------------------------------- OpenMP
ifeq ($(OMP),1)
  ifeq ($(UNAME_S),Darwin)
    LIBOMP := $(shell brew --prefix libomp 2>/dev/null)
    ifneq ($(LIBOMP),)
      CFLAGS  += -Xpreprocessor -fopenmp -I$(LIBOMP)/include
      LDLIBS  += -L$(LIBOMP)/lib -lomp
    endif
  else
    CFLAGS  += -fopenmp
    LDFLAGS += -fopenmp
  endif
endif

# --------------------------------------------------------------- objects
ENGINE := nn_common nn_train kernels_scalar kernels_autovec

ifneq ($(filter x86_64 amd64 i686,$(ARCH)),)
  ENGINE  += kernels_avx2 kernels_avx512
  CFLAGS  += -DNN_HAVE_X86
  NATIVE  := -march=native
  # Intel AMX needs GCC >= 11 / Clang >= 12; checked at runtime too
  AMX_FLAGS := -mamx-tile -mamx-bf16 -mavx512f -mavx512bf16 -mavx512bw -mavx512vl
  HAVE_AMX_CC := $(shell echo 'int main(void){return 0;}' | $(CC) $(AMX_FLAGS) -x c - -o /dev/null 2>/dev/null && echo 1)
  ifeq ($(UNAME_S)$(HAVE_AMX_CC),Linux1)
    ENGINE  += kernels_amx
    CFLAGS  += -DNN_HAVE_AMX
  endif
endif
ifneq ($(filter aarch64 arm64,$(ARCH)),)
  ENGINE  += kernels_neon
  CFLAGS  += -DNN_HAVE_NEON
  ifeq ($(UNAME_S),Darwin)
    NATIVE := -mcpu=apple-m1
  else
    NATIVE := -march=armv8-a
  endif
endif

ifeq ($(BLAS),1)
  ifeq ($(UNAME_S),Darwin)
    ENGINE  += kernels_blas
    CFLAGS  += -DNN_HAVE_BLAS
    LDLIBS  += -framework Accelerate
  else
    HAVE_OPENBLAS := $(shell echo 'int main(void){return 0;}' | \
                       $(CC) -x c -include cblas.h - -o /dev/null -lopenblas 2>/dev/null && echo 1)
    ifeq ($(HAVE_OPENBLAS),1)
      ENGINE  += kernels_blas
      CFLAGS  += -DNN_HAVE_BLAS -DNN_OPENBLAS
      LDLIBS  += -lopenblas
    endif
  endif
endif

CUDA_EMU ?= 0
ifeq ($(CUDA_EMU),1)
  BUILD   := build-cudaemu
  CFLAGS  += -DNN_HAVE_CUDA
  CUDA_OBJ := $(BUILD)/cuda_backend.o
  LDLIBS  += -lstdc++
endif

ifeq ($(CUDA),1)
  CFLAGS  += -DNN_HAVE_CUDA
  CUDA_OBJ := $(BUILD)/cuda_backend.o
  CUDA_LIB_DIR ?= $(dir $(shell which $(NVCC)))../lib64
  LDLIBS  += -L$(CUDA_LIB_DIR) -lcudart -lstdc++
endif

ENGINE_OBJ := $(ENGINE:%=$(BUILD)/%.o) $(CUDA_OBJ)

ORIG_SRC := multilayer_perceptron.c linalg/matrix.c linalg/vector.c util/file.c util/math_utils.c
ORIG_OBJ := $(ORIG_SRC:%.c=$(BUILD)/orig/%.o)
# The original code is compiled the way the Release MSVC build compiles it
# (full optimisation, AVX2 available for its matrix_vector_multiply intrinsics).
ORIG_CFLAGS := -O2 -std=gnu11 -w -include bench/baseline_compat.h -Dprintf=baseline_printf -U_FORTIFY_SOURCE
ifneq ($(filter x86_64 amd64,$(ARCH)),)
  ORIG_CFLAGS += -mavx2 -mfma
endif

# ------------------------------------------------------------------ GUI
# The ImGui front end (main.c) on Linux/macOS with the system GLFW
# (apt install libglfw3-dev / brew install glfw).  `make gui` -> build/nndigitkit
IMGUI_SRC := include/cimgui/cimgui.cpp $(addprefix include/cimgui/imgui/,imgui.cpp imgui_draw.cpp \
             imgui_tables.cpp imgui_widgets.cpp imgui_demo.cpp imgui_impl_glfw.cpp imgui_impl_opengl3.cpp)
IMGUI_OBJ := $(IMGUI_SRC:%.cpp=$(BUILD)/gui/%.o)
GUI_C_OBJ := $(addprefix $(BUILD)/gui/,main.o gl.o $(ORIG_SRC:.c=.o))
ifeq ($(UNAME_S),Darwin)
  GUI_LIBS := $(shell pkg-config --libs glfw3 2>/dev/null || echo -lglfw) -framework OpenGL
else
  GUI_LIBS := $(shell pkg-config --libs glfw3 2>/dev/null || echo -lglfw) -lGL -ldl
endif

$(BUILD)/gui/%.o: %.cpp
	@mkdir -p $(dir $@)
	$(CXX) -O2 -Iinclude -Iinclude/cimgui -Iinclude/cimgui/imgui -DIMGUI_IMPL_API='extern "C"' -w -c $< -o $@

$(BUILD)/gui/%.o: %.c
	@mkdir -p $(dir $@)
	$(CC) -O2 -std=gnu11 -Iinclude -Ifast $(filter -DNN_%,$(CFLAGS)) -include bench/baseline_compat.h \
		$(if $(filter x86_64 amd64,$(ARCH)),-mavx2 -mfma) -w -c $< -o $@

$(BUILD)/nndigitkit: $(GUI_C_OBJ) $(IMGUI_OBJ) $(ENGINE_OBJ)
	$(CXX) $(LDFLAGS) $^ -o $@ $(LDLIBS) $(GUI_LIBS)

gui: $(BUILD)/nndigitkit

.PHONY: all clean test gui
all: $(BUILD)/nnbench $(BUILD)/nntest $(if $(filter x86_64 amd64,$(ARCH)),$(BUILD)/baseline)

$(BUILD)/%.o: fast/%.c fast/nn.h
	@mkdir -p $(dir $@)
	$(CC) $(CFLAGS) -c $< -o $@

$(BUILD)/kernels_scalar.o: fast/kernels_scalar.c fast/nn.h
	@mkdir -p $(dir $@)
	$(CC) $(CFLAGS) $(NOVEC) -c $< -o $@

$(BUILD)/kernels_autovec.o: fast/kernels_autovec.c fast/kernels_scalar.c fast/nn.h
	@mkdir -p $(dir $@)
	$(CC) $(CFLAGS) $(NATIVE) $(AUTOVEC) -c $< -o $@

$(BUILD)/kernels_avx2.o: fast/kernels_avx2.c fast/kernels_simd.inc fast/nn.h
	@mkdir -p $(dir $@)
	$(CC) $(CFLAGS) -mavx2 -mfma -c $< -o $@

$(BUILD)/kernels_avx512.o: fast/kernels_avx512.c fast/kernels_simd.inc fast/nn.h
	@mkdir -p $(dir $@)
	$(CC) $(CFLAGS) -mavx512f -mfma -c $< -o $@

$(BUILD)/kernels_amx.o: fast/kernels_amx.c fast/nn.h
	@mkdir -p $(dir $@)
	$(CC) $(CFLAGS) $(AMX_FLAGS) -c $< -o $@

$(BUILD)/kernels_neon.o: fast/kernels_neon.c fast/kernels_simd.inc fast/nn.h
	@mkdir -p $(dir $@)
	$(CC) $(CFLAGS) $(NATIVE) -c $< -o $@

ifeq ($(CUDA_EMU),1)
$(BUILD)/cuda_backend.o: fast/cuda_backend.cu fast/nn.h tests/cuda_emu.h
	@mkdir -p $(dir $@)
	$(CXX) -O2 -std=c++17 -x c++ -Ifast -DNN_HAVE_CUDA -DNN_CUDA_EMULATE -c $< -o $@
else
$(BUILD)/cuda_backend.o: fast/cuda_backend.cu fast/nn.h
	@mkdir -p $(dir $@)
	$(NVCC) -O3 -std=c++14 $(CUDA_ARCH) -Ifast -DNN_HAVE_CUDA -c $< -o $@
endif

$(BUILD)/orig/%.o: %.c
	@mkdir -p $(dir $@)
	$(CC) $(ORIG_CFLAGS) -c $< -o $@

$(BUILD)/nnbench: $(BUILD)/nnbench.o $(ENGINE_OBJ)
	$(CC) $(LDFLAGS) $^ -o $@ $(LDLIBS)

$(BUILD)/baseline: bench/baseline_main.c $(ORIG_OBJ)
	$(CC) -O2 -std=gnu11 -w -include bench/baseline_compat.h $^ -o $@ -lm

$(BUILD)/nntest.o: tests/nntest.c fast/nn.h
	@mkdir -p $(dir $@)
	$(CC) $(CFLAGS) $(if $(filter x86_64 amd64,$(ARCH)),-DNN_TEST_ORIGINAL) -c $< -o $@

NNTEST_ORIG := $(if $(filter x86_64 amd64,$(ARCH)),$(ORIG_OBJ) $(BUILD)/orig_printf.o)
$(BUILD)/orig_printf.o: tests/orig_printf.c
	@mkdir -p $(dir $@)
	$(CC) -O2 -c $< -o $@

$(BUILD)/nntest: $(BUILD)/nntest.o $(ENGINE_OBJ) $(NNTEST_ORIG)
	$(CC) $(LDFLAGS) $^ -o $@ $(LDLIBS)

test: $(BUILD)/nntest
	./$(BUILD)/nntest

clean:
	rm -rf build build-aarch64
