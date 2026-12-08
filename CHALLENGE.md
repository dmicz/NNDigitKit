# 👕👟 The Fashion-MNIST Speedrun

Digits are too easy: the GUI's default network gets 94% on MNIST in a couple of
epochs. **Fashion-MNIST** is the same 28×28 grayscale, 10-class, 60k/10k format,
but the images are clothes: T-shirts, trousers, pullovers, dresses, coats,
sandals, shirts, sneakers, bags and ankle boots. Telling a *shirt* from a
*T-shirt* from a *pullover* in 784 pixels is hard.

**The challenge: reach a target test accuracy in as few wall-clock seconds as
possible**, using NNDigitKit's network exactly as the original code defines it.

```
datasets/get_fashion_mnist.sh            # one-time download (≈30 MB, checksummed)
make
challenge/speedrun.sh bronze --layers 784,30,10 --batch 20 --lr 2
```

## Tiers

| tier | target test accuracy | par time (this repo's best) |
|---|---:|---:|
| 🥉 bronze   | 85% | 0.65 s |
| 🥈 silver   | 87% | 3.7 s |
| 🥇 gold     | 88% | 17.5 s |
| 💎 platinum | 89% | **unsolved**. Nothing found gets past 88.0%. Possibly impossible |

For scale, **the original NNDigitKit code with the GUI defaults needs 18
epochs and about 52 s to reach bronze.**

## Rules

Fixed (enforced by `challenge/speedrun.sh`):

* The model: a fully connected sigmoid network trained with plain mini-batch
  SGD on the quadratic cost, the original initialisation, and the original
  shuffling, i.e. the `fast/` engine as it is.
* The seed (`1698931523`, the GUI default), so you can't fish for a lucky
  initialisation.
* The data: the official 60k training / 10k test split, no augmentation.
* At most 200 epochs.

Yours to choose:

* `--layers`: 2 to 6 layers, hidden layers 1 to 1000 neurons (the GUI's limits).
* `--batch`, `--lr`.
* `--backend` and `--threads`: any backend in `build/nnbench --list`, or `cuda`.

**Score:** wall-clock time from the start of training until the end of the
first epoch whose test-set evaluation reaches the target. Evaluation time
counts, since you have to evaluate to know you've arrived. The script prints a
leaderboard row; add it below with your CPU/GPU, because times only compare
fairly on the same hardware.

## Leaderboard

| tier | time | epoch | layers | batch | lr | backend | hardware | who |
|---|---:|---:|---|---:|---:|---|---|---|
| bronze | 0.649 s | 8 | 784,30,10 | 20 | 2 | avx512 x1 | Xeon (Sapphire Rapids) 2.3 GHz, 4 vCPU | par |
| silver | 3.669 s | 19 | 784,80,10 | 10 | 1 | avx512 x1 | Xeon (Sapphire Rapids) 2.3 GHz, 4 vCPU | par |
| gold | 17.505 s | 61 | 784,100,50,10 | 5 | 0.5 | avx512 x1 | Xeon (Sapphire Rapids) 2.3 GHz, 4 vCPU | par |
| bronze | 52 s | 18 | 784,30,10 | 10 | 3 | original code | Xeon (Sapphire Rapids) 2.3 GHz, 4 vCPU | the original |

## Things worth knowing (mild spoilers)

* **Wider is not always better.** The original init draws every weight from
  [-1, 1] regardless of fan-in, so the inputs to a wide sigmoid layer are huge
  and its neurons saturate. Under the fixed seed a single 150-neuron hidden
  layer *never learns at all* (10%), and 200 neurons gets stuck near 80%.
  Finding sizes that train is part of the puzzle.
* Accuracy is noisy epoch to epoch (±1%), so a run can cross the line early on
  a lucky epoch. That's allowed; it's a speedrun.
* Small batches mean more updates per epoch but less work per update. On a CPU
  batches of 5–20 win; bigger batches and AMX/CUDA only pay off for big layers.
* Look at what the network gets wrong:

```
build/nnbench --data datasets/fashion --layers 784,100,10 --lr 1 --target 0.85 --show 8 --confusion
```

`--show` draws test images as ASCII art with the network's guess, and
`--confusion` prints the confusion matrix. Expect T-shirts mistaken for shirts,
and coats for pullovers.
