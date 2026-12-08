#!/usr/bin/env sh
# Download Fashion-MNIST (Zalando Research, MIT licence) into datasets/fashion/
# in the same file layout as mnist/, so every tool takes it via --data:
#
#   datasets/get_fashion_mnist.sh
#   build/nnbench --data datasets/fashion --layers 784,100,10 --lr 1 --target 0.85
set -eu
cd "$(dirname "$0")/fashion"
BASE=https://raw.githubusercontent.com/zalandoresearch/fashion-mnist/master/data/fashion

fetch() { # remote name, local name, sha256 of the .gz
	if [ -f "$2" ]; then echo "have $2"; return; fi
	curl -fsSL -o "$1.gz" "$BASE/$1.gz"
	if command -v sha256sum >/dev/null 2>&1; then sum=$(sha256sum "$1.gz" | cut -d' ' -f1)
	else sum=$(shasum -a 256 "$1.gz" | cut -d' ' -f1); fi
	if [ "$sum" != "$3" ]; then echo "checksum mismatch for $1.gz" >&2; rm -f "$1.gz"; exit 1; fi
	gunzip -c "$1.gz" > "$2"
	rm -f "$1.gz"
	echo "got  $2"
}

fetch train-images-idx3-ubyte train-images.idx3-ubyte 3aede38d61863908ad78613f6a32ed271626dd12800ba2636569512369268a84
fetch train-labels-idx1-ubyte train-labels.idx1-ubyte a04f17134ac03560a47e3764e11b92fc97de4d1bfaf8ba1a3aa29af54cc90845
fetch t10k-images-idx3-ubyte  t10k-images.idx3-ubyte  346e55b948d973a97e58d2351dde16a484bd415d4595297633bb08f03db6a073
fetch t10k-labels-idx1-ubyte  t10k-labels.idx1-ubyte  67da17c76eaffca5446c3361aaab5c3cd6d1c2608764d35dfb1850b086bf8dd5
