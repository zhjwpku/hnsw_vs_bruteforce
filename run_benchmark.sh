#!/bin/bash
# Run the full benchmark and generate plots
set -e

# Check for BLAS (required by FAISS)
if ! ldconfig -p 2>/dev/null | grep -q openblas && ! ldconfig -p 2>/dev/null | grep -q blas; then
    echo "Warning: BLAS may not be installed. Install with: yum install openblas-devel lapack-devel"
fi

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

# Build
mkdir -p build
cd build
cmake ..
make -j$(nproc)

# Run benchmark
./hnsw_benchmark results

# Generate plots
cd ..
pip install -q matplotlib numpy
python scripts/plot_results.py --input build/results/benchmark_results.csv --output-dir build/results

echo ""
echo "Done! Plots saved to build/results/"
