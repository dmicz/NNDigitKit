#!/usr/bin/env bash
# Fashion-MNIST speedrun.  See CHALLENGE.md.
#
#   challenge/speedrun.sh bronze --layers 784,30,10 --batch 20 --lr 2
#   challenge/speedrun.sh silver --backend avx512 --layers 784,80,10 --lr 1
#
# Everything after the tier is passed to nnbench, except the options the rules
# fix (data set, seed, target, epoch limit).
set -euo pipefail
cd "$(dirname "$0")/.."

tier=${1:-}
shift || true
case "$tier" in
	bronze) target=0.85 ;;
	silver) target=0.87 ;;
	gold) target=0.88 ;;
	platinum) target=0.89 ;;
	*) echo "usage: $0 bronze|silver|gold|platinum [nnbench options]" >&2; exit 1 ;;
esac
for a in "$@"; do
	case "$a" in
		--seed|--data|--target|--epochs|--load|--no-eval)
			echo "$a is fixed by the rules" >&2; exit 1 ;;
	esac
done
[[ -f datasets/fashion/train-images.idx3-ubyte ]] || datasets/get_fashion_mnist.sh
[[ -x build/nnbench ]] || make -s build/nnbench

out=$(build/nnbench --data datasets/fashion --target "$target" --epochs 200 "$@")
echo "$out" | grep -E '^(backend|Correct|TARGET)'
res=$(echo "$out" | grep '^RESULT')
line=$(echo "$out" | grep '^TARGET')
if [[ $line == *NOT* ]]; then echo "no medal this time"; exit 2; fi

get() { echo "$res" | tr ' ' '\n' | grep "^$1=" | cut -d= -f2; }
secs=$(echo "$line" | awk '{for (i = 1; i <= NF; i++) if ($i == "after") print $(i + 1)}')
epoch=$(echo "$line" | awk '{for (i = 1; i <= NF; i++) if ($i == "epoch") print $(i + 1)}')
cpu=$(grep -m1 'model name' /proc/cpuinfo 2>/dev/null | cut -d: -f2 | sed 's/^ *//' || sysctl -n machdep.cpu.brand_string 2>/dev/null || uname -m)
echo
echo "leaderboard row:"
echo "| $tier | $secs s | $epoch | $(get layers) | $(get batch) | $(lr=$(echo "$@" | grep -o -- '--lr [^ ]*' | cut -d' ' -f2); echo "${lr:-3}") | $(get backend) x$(get threads) | $cpu | your name |"
