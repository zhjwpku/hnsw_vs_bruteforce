/**
 * HNSW vs Brute Force Benchmark using FAISS
 * Tests different scales (1k, 10k, 50k) and dimensions (128, 256, 512, 1024)
 */

#include <faiss/IndexFlat.h>
#include <faiss/IndexHNSW.h>
#include <faiss/utils/random.h>

#include <chrono>
#include <cmath>
#include <cstdlib>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <random>
#include <sstream>
#include <vector>

// Configuration
const std::vector<int> VECTOR_COUNTS = {1000, 10000, 50000};
const std::vector<int> DIMENSIONS = {128, 256, 512, 1024};
const int N_QUERIES = 1000; // Number of query vectors for search benchmark
const int K = 10;           // Number of nearest neighbors to retrieve
const int HNSW_M = 32;      // HNSW M parameter (number of connections per layer)

// Generate random float vectors
void generate_vectors(float *data, int n, int d, int64_t seed)
{
    faiss::float_rand(data, static_cast<size_t>(n) * d, seed);
}

double get_time_ms()
{
    return std::chrono::duration<double, std::milli>(
               std::chrono::high_resolution_clock::now().time_since_epoch())
        .count();
}

struct BenchmarkResult
{
    int n_vectors;
    int dimension;
    std::string index_type;
    double add_time_ms;
    double search_time_ms;
    double search_per_query_us;
};

void run_benchmark(int n_vectors, int d, std::vector<BenchmarkResult> &results)
{
    // Allocate and generate data
    std::vector<float> database(n_vectors * d);
    std::vector<float> queries(N_QUERIES * d);
    generate_vectors(database.data(), n_vectors, d, 12345);
    generate_vectors(queries.data(), N_QUERIES, d, 67890);

    // Output buffers for search
    std::vector<float> distances(N_QUERIES * K);
    std::vector<faiss::idx_t> labels(N_QUERIES * K);

    // ========== Brute Force (IndexFlatL2) ==========
    {
        faiss::IndexFlatL2 index(d);

        double t0 = get_time_ms();
        index.add(n_vectors, database.data());
        double add_time = get_time_ms() - t0;

        // Warmup
        index.search(N_QUERIES, queries.data(), K, distances.data(), labels.data());

        // Timed search (run multiple times for accuracy)
        const int n_search_runs = 5;
        double total_search = 0;
        for (int run = 0; run < n_search_runs; ++run)
        {
            double t1 = get_time_ms();
            index.search(N_QUERIES, queries.data(), K, distances.data(), labels.data());
            total_search += get_time_ms() - t1;
        }
        double search_time = total_search / n_search_runs;

        results.push_back({n_vectors, d, "bruteforce", add_time, search_time,
                           search_time * 1000.0 / N_QUERIES});
    }

    // ========== HNSW (IndexHNSWFlat) ==========
    {
        faiss::IndexHNSWFlat index(d, HNSW_M, faiss::METRIC_L2);

        double t0 = get_time_ms();
        index.add(n_vectors, database.data());
        double add_time = get_time_ms() - t0;

        // Warmup
        index.search(N_QUERIES, queries.data(), K, distances.data(), labels.data());

        // Timed search
        const int n_search_runs = 5;
        double total_search = 0;
        for (int run = 0; run < n_search_runs; ++run)
        {
            double t1 = get_time_ms();
            index.search(N_QUERIES, queries.data(), K, distances.data(), labels.data());
            total_search += get_time_ms() - t1;
        }
        double search_time = total_search / n_search_runs;

        results.push_back({n_vectors, d, "hnsw", add_time, search_time,
                           search_time * 1000.0 / N_QUERIES});
    }
}

void write_csv(const std::vector<BenchmarkResult> &results, const std::string &path)
{
    std::ofstream out(path);
    out << "n_vectors,dimension,index_type,add_time_ms,search_time_ms,search_per_query_us\n";
    for (const auto &r : results)
    {
        out << r.n_vectors << "," << r.dimension << "," << r.index_type << ","
            << std::fixed << std::setprecision(2) << r.add_time_ms << ","
            << r.search_time_ms << "," << r.search_per_query_us << "\n";
    }
    std::cout << "Results written to " << path << "\n";
}

void write_json(const std::vector<BenchmarkResult> &results, const std::string &path)
{
    std::ofstream out(path);
    out << "[\n";
    for (size_t i = 0; i < results.size(); ++i)
    {
        const auto &r = results[i];
        out << "  {\n"
            << "    \"n_vectors\": " << r.n_vectors << ",\n"
            << "    \"dimension\": " << r.dimension << ",\n"
            << "    \"index_type\": \"" << r.index_type << "\",\n"
            << "    \"add_time_ms\": " << std::fixed << std::setprecision(2) << r.add_time_ms
            << ",\n"
            << "    \"search_time_ms\": " << r.search_time_ms << ",\n"
            << "    \"search_per_query_us\": " << r.search_per_query_us << "\n"
            << "  }" << (i + 1 < results.size() ? "," : "") << "\n";
    }
    out << "]\n";
    std::cout << "Results written to " << path << "\n";
}

int main(int argc, char *argv[])
{
    std::string output_dir = "results";
    if (argc > 1)
    {
        output_dir = argv[1];
    }

    std::vector<BenchmarkResult> results;

    std::cout << "HNSW vs Brute Force Benchmark (FAISS)\n";
    std::cout << "=====================================\n";
    std::cout << "Vector counts: ";
    for (int n : VECTOR_COUNTS)
        std::cout << n << " ";
    std::cout << "\nDimensions: ";
    for (int d : DIMENSIONS)
        std::cout << d << " ";
    std::cout << "\nQueries: " << N_QUERIES << ", K: " << K << "\n\n";

    for (int n : VECTOR_COUNTS)
    {
        for (int d : DIMENSIONS)
        {
            std::cout << "Benchmarking n=" << n << ", d=" << d << " ... " << std::flush;
            run_benchmark(n, d, results);
            std::cout << "done\n";
        }
    }

    // Ensure output directory exists
#ifdef _WIN32
    system(("mkdir " + output_dir + " 2>nul").c_str());
#else
    system(("mkdir -p " + output_dir).c_str());
#endif

    std::string csv_path = output_dir + "/benchmark_results.csv";
    std::string json_path = output_dir + "/benchmark_results.json";
    write_csv(results, csv_path);
    write_json(results, json_path);

    std::cout << "\nBenchmark complete. Run 'python scripts/plot_results.py' to generate plots.\n";
    return 0;
}
