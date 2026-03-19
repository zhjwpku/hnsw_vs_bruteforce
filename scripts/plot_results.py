#!/usr/bin/env python3
"""
Plot benchmark results: HNSW vs Brute Force search performance.
Reads from results/benchmark_results.csv
"""

import argparse
import csv
import os
from pathlib import Path
from typing import List, Dict, Any

import matplotlib.pyplot as plt
import numpy as np


def load_results(csv_path: str) -> List[Dict[str, Any]]:
    """Load benchmark results from CSV."""
    results = []
    with open(csv_path, newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            results.append(
                {
                    "n_vectors": int(row["n_vectors"]),
                    "dimension": int(row["dimension"]),
                    "index_type": row["index_type"],
                    "add_time_ms": float(row["add_time_ms"]),
                    "search_time_ms": float(row["search_time_ms"]),
                    "search_per_query_us": float(row["search_per_query_us"]),
                }
            )
    return results


def plot_search_time_by_scale(results: List[Dict[str, Any]], output_dir: str) -> None:
    """Plot search time vs number of vectors for each dimension."""
    dims = sorted(set(r["dimension"] for r in results))
    n_vecs = sorted(set(r["n_vectors"] for r in results))

    fig, axes = plt.subplots(2, 2, figsize=(12, 10))
    axes = axes.flatten()

    for idx, d in enumerate(dims):
        ax = axes[idx]
        for index_type in ["bruteforce", "hnsw"]:
            data = [
                r
                for r in results
                if r["dimension"] == d and r["index_type"] == index_type
            ]
            data.sort(key=lambda x: x["n_vectors"])
            x = [r["n_vectors"] for r in data]
            y = [r["search_time_ms"] for r in data]
            label = "Brute Force" if index_type == "bruteforce" else "HNSW"
            ax.plot(x, y, "o-", label=label, linewidth=2, markersize=8)

        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlabel("Number of Vectors")
        ax.set_ylabel("Search Time (ms)")
        ax.set_title(f"Dimension {d}")
        ax.legend()
        ax.grid(True, alpha=0.3)

    plt.suptitle("Search Time: HNSW vs Brute Force", fontsize=14, y=1.02)
    plt.tight_layout()
    out_path = os.path.join(output_dir, "search_time_by_scale.png")
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Saved: {out_path}")


def plot_add_time_by_scale(results: List[Dict[str, Any]], output_dir: str) -> None:
    """Plot index build/add time vs number of vectors."""
    dims = sorted(set(r["dimension"] for r in results))

    fig, axes = plt.subplots(2, 2, figsize=(12, 10))
    axes = axes.flatten()

    for idx, d in enumerate(dims):
        ax = axes[idx]
        for index_type in ["bruteforce", "hnsw"]:
            data = [
                r
                for r in results
                if r["dimension"] == d and r["index_type"] == index_type
            ]
            data.sort(key=lambda x: x["n_vectors"])
            x = [r["n_vectors"] for r in data]
            y = [r["add_time_ms"] for r in data]
            label = "Brute Force" if index_type == "bruteforce" else "HNSW"
            ax.plot(x, y, "o-", label=label, linewidth=2, markersize=8)

        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlabel("Number of Vectors")
        ax.set_ylabel("Add/Build Time (ms)")
        ax.set_title(f"Dimension {d}")
        ax.legend()
        ax.grid(True, alpha=0.3)

    plt.suptitle("Index Build Time: HNSW vs Brute Force", fontsize=14, y=1.02)
    plt.tight_layout()
    out_path = os.path.join(output_dir, "add_time_by_scale.png")
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Saved: {out_path}")


def plot_speedup(results: List[Dict[str, Any]], output_dir: str) -> None:
    """Plot HNSW speedup over brute force (search time ratio)."""
    dims = sorted(set(r["dimension"] for r in results))
    n_vecs = sorted(set(r["n_vectors"] for r in results))

    fig, ax = plt.subplots(figsize=(10, 6))

    x = np.arange(len(n_vecs))
    width = 0.2

    for i, d in enumerate(dims):
        speedups = []
        for n in n_vecs:
            bf = next(
                r for r in results
                if r["n_vectors"] == n and r["dimension"] == d and r["index_type"] == "bruteforce"
            )
            hnsw = next(
                r for r in results
                if r["n_vectors"] == n and r["dimension"] == d and r["index_type"] == "hnsw"
            )
            speedups.append(bf["search_time_ms"] / hnsw["search_time_ms"])

        offset = (i - len(dims) / 2 + 0.5) * width
        ax.bar(x + offset, speedups, width, label=f"dim={d}")

    ax.set_xlabel("Number of Vectors")
    ax.set_ylabel("Speedup (Brute Force / HNSW)")
    ax.set_title("HNSW Search Speedup over Brute Force")
    ax.set_xticks(x)
    ax.set_xticklabels([f"{n//1000}k" for n in n_vecs])
    ax.legend()
    ax.axhline(y=1, color="gray", linestyle="--", alpha=0.7)
    ax.grid(True, alpha=0.3, axis="y")
    plt.tight_layout()
    out_path = os.path.join(output_dir, "speedup.png")
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Saved: {out_path}")


def plot_search_per_query_us(results: List[Dict[str, Any]], output_dir: str) -> None:
    """Plot search time per query (μs) vs number of vectors for each dimension."""
    dims = sorted(set(r["dimension"] for r in results))

    fig, axes = plt.subplots(2, 2, figsize=(12, 10))
    axes = axes.flatten()

    for idx, d in enumerate(dims):
        ax = axes[idx]
        for index_type in ["bruteforce", "hnsw"]:
            data = [
                r
                for r in results
                if r["dimension"] == d and r["index_type"] == index_type
            ]
            data.sort(key=lambda x: x["n_vectors"])
            x = [r["n_vectors"] for r in data]
            y = [r["search_per_query_us"] for r in data]
            label = "Brute Force" if index_type == "bruteforce" else "HNSW"
            ax.plot(x, y, "o-", label=label, linewidth=2, markersize=8)

        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlabel("Number of Vectors")
        ax.set_ylabel("Search Time per Query (μs)")
        ax.set_title(f"Dimension {d}")
        ax.legend()
        ax.grid(True, alpha=0.3)

    plt.suptitle("Search Time per Query (μs): HNSW vs Brute Force", fontsize=14, y=1.02)
    plt.tight_layout()
    out_path = os.path.join(output_dir, "search_per_query_us.png")
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Saved: {out_path}")


def plot_heatmap_search_time(results: List[Dict[str, Any]], output_dir: str) -> None:
    """Heatmap of search time for HNSW and Brute Force."""
    dims = sorted(set(r["dimension"] for r in results))
    n_vecs = sorted(set(r["n_vectors"] for r in results))

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    for ax_idx, index_type in enumerate(["bruteforce", "hnsw"]):
        ax = axes[ax_idx]
        data = np.zeros((len(dims), len(n_vecs)))
        for i, d in enumerate(dims):
            for j, n in enumerate(n_vecs):
                r = next(
                    x for x in results
                    if x["n_vectors"] == n and x["dimension"] == d and x["index_type"] == index_type
                )
                data[i, j] = r["search_time_ms"]

        im = ax.imshow(data, aspect="auto", cmap="viridis")
        ax.set_xticks(range(len(n_vecs)))
        ax.set_xticklabels([f"{n//1000}k" for n in n_vecs])
        ax.set_yticks(range(len(dims)))
        ax.set_yticklabels(dims)
        ax.set_xlabel("Number of Vectors")
        ax.set_ylabel("Dimension")
        label = "Brute Force" if index_type == "bruteforce" else "HNSW"
        ax.set_title(f"{label} Search Time (ms)")
        plt.colorbar(im, ax=ax, label="ms")

    plt.suptitle("Search Time Heatmaps", fontsize=14, y=1.02)
    plt.tight_layout()
    out_path = os.path.join(output_dir, "heatmap_search_time.png")
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Saved: {out_path}")


def main():
    parser = argparse.ArgumentParser(description="Plot HNSW vs Brute Force benchmark results")
    parser.add_argument(
        "--input",
        default="results/benchmark_results.csv",
        help="Path to benchmark CSV",
    )
    parser.add_argument(
        "--output-dir",
        default="results",
        help="Directory for output plots",
    )
    args = parser.parse_args()

    if not os.path.exists(args.input):
        print(f"Error: Input file not found: {args.input}")
        print("Run the benchmark first: ./hnsw_benchmark")
        return 1

    Path(args.output_dir).mkdir(parents=True, exist_ok=True)
    results = load_results(args.input)

    plot_search_time_by_scale(results, args.output_dir)
    plot_search_per_query_us(results, args.output_dir)
    plot_add_time_by_scale(results, args.output_dir)
    plot_speedup(results, args.output_dir)
    plot_heatmap_search_time(results, args.output_dir)

    print("All plots generated successfully.")
    return 0


if __name__ == "__main__":
    exit(main())
