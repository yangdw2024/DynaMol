#!/bin/sh
# Build an isolated comparison executable from the unmodified release archive.
set -eu
root=$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)
case "$root" in /mnt/[de]/*) ;; *) echo "Expected an isolated D:/E: workspace" >&2; exit 2;; esac
archive=${1:?pass the local gromacs-2026.3.tar.gz path}
jobs=${2:-6}
base="$root/.cache/gromacs-2026.3-double"
export TMPDIR="$root/.cache/tmp" CUDA_CACHE_PATH="$root/.cache/nv_compute"
export CARGO_TARGET_DIR="$root/.cache/cargo_target" TMP="$TMPDIR" TEMP="$TMPDIR"
export CCACHE_DISABLE=1
mkdir -p "$base" "$TMPDIR"
echo "7987af0c6ab939ab6e639f32d0dd260f  $archive" | md5sum -c -
if [ ! -d "$base/source" ]; then
    stage=$(mktemp -d "$base/extract-XXXXXX")
    tar -xzf "$archive" --no-same-owner -C "$stage"
    mv "$stage/gromacs-2026.3" "$base/source"
    rmdir "$stage"
fi
cmake -S "$base/source" -B "$base/build" -DCMAKE_BUILD_TYPE=Release \
    -DGMX_DOUBLE=ON -DGMX_GPU=OFF -DGMX_SIMD=AVX2_256 \
    -DGMX_FFT_LIBRARY=fftpack -DGMXAPI=OFF -DGMX_BUILD_OWN_FFTW=OFF \
    -DREGRESSIONTEST_DOWNLOAD=OFF -DGMX_BUILD_UNITTESTS=OFF -DBUILD_TESTING=OFF \
    -DGMX_USE_PLUMED=OFF -DGMX_HWLOC=OFF -DGMX_USE_COLVARS=NONE \
    -DCMAKE_INSTALL_PREFIX="$base/install"
cmake --build "$base/build" --target gmx --parallel "$jobs"
"$base/build/bin/gmx_d" --version
