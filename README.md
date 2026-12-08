# NNDigitKit
![GitHub License](https://img.shields.io/github/license/dmicz/NNDigitKit)

NNDigitKit is a digit recognition system designed to analyze 28x28 monochrome images using a multilayer perceptron trained on the popular MNIST dataset.

## Table of Contents

- [Project Status](#project-status)
- [Overview](#overview)
- [Building](#building)
- [Usage](#usage)
- [Fast engine & benchmarks](#fast-engine--benchmarks)
- [Challenge: Fashion-MNIST speedrun](CHALLENGE.md)
- [Contributing](#contributing)
- [License](#license)

## Project Status

⚠️ Early Development: NNDigitKit is currently in its initial phases and may undergo significant changes. Please note that functionalities and features might be under active development or subject to refinement. Contributions, feedback, and suggestions are highly appreciated as we work towards improving and stabilizing the project.

## Overview

![image](https://github.com/dmicz/NNDigitKit/assets/107702866/eab3ae8d-20cb-4b29-a4c9-a25aadf8afed)

NNDigitKit makes training neural networks on the MNIST database simple, featuring a simple GUI to configure various parameters of the neural network, allowing quicker configuration and iterative improvement on neural network hyperparameters.

## Building

The repository includes comprehensive build settings for MSVC located in the `.vcxproj` file.

To get started, follow these steps:

- Clone the repository:
  ```
  git clone https://github.com/dmicz/NNDigitKit.git
  ```
- Open the `.vcxproj` file in Microsoft Visual Studio.
- Build the project using either debug configuration for debugging or release for an optimized executable.

## Usage

The default multilayer perceptron model is configurable through the GUI, which currently has options for layer count and size, training batch sizes, number of epochs, and learning rate.

The GUI allows fine-tuning of critical parameters. Parameters and their functions are listed below:
**Random seeding**
- **Seed**: Integer passed to `srand()` to initialize parameters of neural network, click `Use time()` to replace the seed with the current Unix timestamp.

**Layer settings**
- **Layer count**: Number of total layers (hidden + 1 input + 1 output) of the network. Currently limited from 2 (no hidden layers) to 6.
- **Layer x**: Number of neurons in each hidden layer. Neurons in input/output layers currently cannot be edited (784 input for each pixel in 28x28 image, 10 output for each decimal digit). Currently limited from 1 neuron to 1000 neurons.

**Other hyperparameters**
- **Mini-batch size**: Size of mini-batch used in stochastic gradient descent, limited from 1 to 60000 (size of training data). If training set size isn't divisible my mini-batch size, the remaining examples are ignored (all training data is shuffled every epoch).
- **Epochs**: Number of iterations of SGD before terminating the training.
- **Learning rate**: Float value multiplied by SGD deltas to speed/slow learning. Must be at least 0, is scaled automatically by mini-batch size.

The model is saved in `multilayer-perceptron.bin` according to the `save_multilayerperceptron` in [`file.c`](util/file.c). Use the `load_multilayerperceptron` in the `main` function to load a model from file and continue training.

## Fast engine & benchmarks

`fast/` contains a from-scratch, allocation-free rewrite of the training loop
with interchangeable compute backends, from plain C up to AVX-512, ARM NEON
(Apple Silicon), BLAS (OpenBLAS / Apple Accelerate) and CUDA. It trains **the
same network as the original code**: with the same seed the initial weights
are bit-identical and the shuffling is identical, and `nntest` checks that
every backend's weights match the original `sgd()` after training (max
difference ~1e-5). See [BENCHMARKS.md](BENCHMARKS.md) for results.

| backend   | what it is |
|-----------|------------|
| `scalar`  | plain C: contiguous memory, mini-batch as GEMMs, no per-sample malloc, vectorisation disabled |
| `autovec` | the same C, auto-vectorised by the compiler for the host CPU |
| `avx2`    | hand-written AVX2+FMA register-blocked GEMM tiles, vectorised sigmoid |
| `avx512`  | the same template instantiated for AVX-512 (32 zmm registers, bigger tiles) |
| `neon`    | the same template for AArch64 NEON: Apple M1-M4, Graviton, Raspberry Pi |
| `blas`    | three `sgemm` calls per layer; OpenBLAS on Linux, Accelerate (AMX unit) on macOS |
| `cuda`    | the whole SGD step on the GPU, captured once as a CUDA graph and replayed per batch |

`--threads N` splits the SIMD/BLAS kernels across cores (OpenMP); it only kicks
in when a kernel call is big enough to benefit.

### In the GUI

The config window now has a **Compute backend** section. Pick `original` to run
the original `sgd()`, or any fast-engine backend your CPU supports (detected at
run time, defaulting to the fastest), plus a thread count. The output and the
saved `multilayer-perceptron.bin` are the same either way. With the default
settings, 30 epochs take about 3 s instead of about 85 s.

![backend selection](docs/gui-backends.png)

The Visual Studio project builds the new sources (AVX2/AVX-512 files get their
own `/arch` flags, and OpenMP is enabled). On Linux/macOS, `make gui` builds the
same GUI against the system GLFW (`apt install libglfw3-dev` / `brew install glfw`).

### Building (Linux / macOS)

```
make                      # build/nnbench, build/baseline (original code), build/nntest
make test                 # correctness tests
make CUDA=1 BUILD=build-cuda      # + CUDA backend (needs nvcc)
make CUDA_EMU=1           # CUDA backend on a CPU emulator, for testing without a GPU
make CROSS=aarch64        # ARM64 Linux cross build (run under qemu-aarch64)
make gui                  # the ImGui app -> build/nndigitkit
```

On a Mac with Apple Silicon `make` picks the `neon` and Accelerate-backed `blas`
backends automatically (`brew install libomp` for `--threads`).

### Running

```
./build/nnbench --list
./build/nnbench --backend avx512 --layers 784,30,10 --batch 10 --epochs 30 --lr 3
./build/nnbench --backend cuda --layers 784,256,128,10 --batch 32 --lr 0.5 --save model.bin
./build/baseline --layers 784,30,10 --batch 10 --epochs 2      # the original code, headless
bench/run_benchmarks.sh [--with-original]                      # full benchmark table
```

Models are saved and loaded in the same `.bin` format as the GUI build.

### Challenge: the Fashion-MNIST speedrun

Bored of digits? [CHALLENGE.md](CHALLENGE.md) swaps MNIST for Fashion-MNIST
(clothes instead of digits, same file format) and asks: how fast can you get
the original network to 85% / 87% / 88% test accuracy? The original code needs
about 52 s for bronze, and the par times here are 0.65 s, 3.7 s and 17.5 s.
89% is unsolved.

```
datasets/get_fashion_mnist.sh
challenge/speedrun.sh bronze --layers 784,30,10 --batch 20 --lr 2
build/nnbench --data datasets/fashion --layers 784,100,10 --lr 1 --target 0.85 --show 8 --confusion
```

## Contributing

Contributions to enhance and extend NNDigitKit are welcome! Feel free to submit issues, feature requests, or pull requests.

## License

This project is licensed under the [MIT license](https://opensource.org/license/mit/).

## Acknowledgments

### Libraries Used
- [GLFW](https://github.com/glfw/glfw) is used for window and context management.
- [Glad](https://github.com/Dav1dde/glad) is used for OpenGL loading.
- [cimgui](https://github.com/cimgui/cimgui) is used for integrating Dear ImGui with C.
- [Dear ImGui](https://github.com/ocornut/imgui) is used to create the GUI.
