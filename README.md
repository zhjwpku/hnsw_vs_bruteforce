# HNSW vs Brute Force Benchmark

A C++ benchmark project comparing **HNSW** (Hierarchical Navigable Small World) index with **brute force** search using [FAISS](https://github.com/facebookresearch/faiss) for different scales of vector data.

## Test Configuration

| Parameter | Values |
|-----------|--------|
| Vector counts | 1k, 10k, 50k |
| Dimensions | 128, 256, 512, 1024 |
| Queries | 1,000 per benchmark |
| K (nearest neighbors) | 10 |

## Prerequisites

FAISS is fetched and built automatically via CMake FetchContent. You need:

- **CMake** 3.24+
- **C++17** compiler with OpenMP support
- **BLAS/LAPACK** (required by FAISS):
  - Ubuntu/Debian: `apt install libopenblas-dev liblapack-dev`
  - RHEL/CentOS/AlmaLinux: `yum install openblas-devel lapack-devel`
  - Or Intel MKL if available

## Build

```bash
mkdir build && cd build
cmake ..
make
```

FAISS is downloaded and built automatically on first configure.

## Run Benchmark

From the build directory:
```bash
cd build
./hnsw_benchmark [output_dir]
```

Default output directory is `results/` (relative to current directory). Results are written to:
- `results/benchmark_results.csv`
- `results/benchmark_results.json`

## Generate Plots

From the project root:
```bash
pip install -r requirements.txt
python scripts/plot_results.py --input build/results/benchmark_results.csv --output-dir build/results
```

Or if you ran the benchmark from the project root with `./build/hnsw_benchmark results`:
```bash
python scripts/plot_results.py --input results/benchmark_results.csv --output-dir results
```

Plots generated:
- `search_time_by_scale.png` - Search time vs vector count per dimension
- `search_per_query_us.png` - Search time per query (μs) vs vector count
- `add_time_by_scale.png` - Index build time vs vector count
- `speedup.png` - HNSW speedup over brute force
- `heatmap_search_time.png` - Heatmaps of search time

## Benchmark Results

### Search Time by Scale
![Search time vs vector count](results/search_time_by_scale.png)

### Search Time per Query (μs)
![Search time per query](results/search_per_query_us.png)

### Index Build Time
![Index build time](results/add_time_by_scale.png)

### HNSW Speedup
![HNSW speedup over brute force](results/speedup.png)

### Search Time Heatmaps
![Search time heatmaps](results/heatmap_search_time.png)

## Project Structure

```
hnsw_vs_bruteforce/
├── CMakeLists.txt
├── README.md
├── requirements.txt
├── src/
│   └── benchmark.cpp
└── scripts/
    └── plot_results.py
```

## Index Types

- **Brute Force** (`IndexFlatL2`): Exact k-NN search, O(n·d) per query
- **HNSW** (`IndexHNSWFlat`): Approximate k-NN with graph-based index, typically O(log n) per query
