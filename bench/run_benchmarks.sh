#!/usr/bin/env bash
# Benchmark every backend against the original code.
#
#   bench/run_benchmarks.sh                 # fast engine only
#   bench/run_benchmarks.sh --with-original # also time the original code (slow!)
#
# Writes raw RESULT lines to bench/results/raw-<host>.txt and a markdown table
# to bench/results/<host>.md.  Run `make` (and optionally `make CUDA=1
# BUILD=build-cuda`) first.
set -euo pipefail
cd "$(dirname "$0")/.."

WITH_ORIGINAL=0
[[ "${1:-}" == "--with-original" ]] && WITH_ORIGINAL=1

HOST=$(hostname -s 2>/dev/null || echo host)
OUT=bench/results
mkdir -p "$OUT"
RAW="$OUT/raw-$HOST.txt"
: > "$RAW"

# name | layers | batch | lr | epochs for the fast engine | epochs for the original
CONFIGS=(
	"A|784,30,10|10|3|5|2"
	"B|784,100,10|10|3|3|1"
	"C|784,256,128,10|32|0.5|2|1"
	"D|784,1000,1000,10|100|1|1|1"
)

BENCH=build/nnbench
BACKENDS=$($BENCH --list | awk '$2 == "yes" { print $1 }')
NPROC=$(getconf _NPROCESSORS_ONLN 2>/dev/null || sysctl -n hw.ncpu)

run() { echo "+ $*" >&2; "$@" --quiet | grep '^RESULT' | sed "s/^RESULT/RESULT config=$CFG/" | tee -a "$RAW"; }

for cfg in "${CONFIGS[@]}"; do
	IFS='|' read -r CFG LAYERS BATCH LR EPOCHS ORIG_EPOCHS <<< "$cfg"
	if [[ $WITH_ORIGINAL == 1 && -x build/baseline ]]; then
		run build/baseline --layers "$LAYERS" --batch "$BATCH" --lr "$LR" --epochs "$ORIG_EPOCHS"
	fi
	for b in $BACKENDS; do
		run $BENCH --backend "$b" --threads 1 --layers "$LAYERS" --batch "$BATCH" --lr "$LR" --epochs "$EPOCHS"
		if [[ $b != scalar && $b != autovec && $NPROC -gt 1 ]]; then
			run $BENCH --backend "$b" --threads "$NPROC" --layers "$LAYERS" --batch "$BATCH" --lr "$LR" --epochs "$EPOCHS"
		fi
	done
	if [[ -x build-cuda/nnbench ]] && build-cuda/nnbench --backend cuda --epochs 0 --quiet > /dev/null 2>&1; then
		BENCH=build-cuda/nnbench run build-cuda/nnbench --backend cuda --layers "$LAYERS" --batch "$BATCH" --lr "$LR" --epochs "$EPOCHS"
	fi
done

python3 bench/make_table.py "$RAW" > "$OUT/$HOST.md"
echo "wrote $OUT/$HOST.md"
