#pragma once

#include <chrono>
#include <string>
#include <iostream>
#include <iomanip>
#include <sstream>
#include <vector>
#include <mutex>

class Timer {
public:
    Timer() : start_(std::chrono::high_resolution_clock::now()) {}
    
    void reset() {
        start_ = std::chrono::high_resolution_clock::now();
    }
    
    double elapsed_ms() const {
        auto now = std::chrono::high_resolution_clock::now();
        return std::chrono::duration<double, std::milli>(now - start_).count();
    }
    
    double elapsed_s() const {
        return elapsed_ms() / 1000.0;
    }
    
private:
    std::chrono::high_resolution_clock::time_point start_;
};

// Performance stats storage
struct PerfStats {
    // Ingest stats
    int64_t total_messages_ingested = 0;
    double total_ingest_time_ms = 0;
    double total_embedding_time_ms = 0;
    int64_t total_embeddings_generated = 0;
    
    // Search stats
    int64_t total_searches = 0;
    double total_search_time_ms = 0;
    double total_bm25_time_ms = 0;
    double total_vector_time_ms = 0;
    
    // Last operation times (for display)
    double last_ingest_ms = 0;
    double last_embed_ms = 0;
    double last_search_ms = 0;
    double last_bm25_ms = 0;
    double last_vector_ms = 0;
    int last_result_count = 0;
    
    std::mutex mtx;
    
    void record_ingest(int count, double time_ms, double embed_time_ms, int embed_count) {
        std::lock_guard<std::mutex> lock(mtx);
        total_messages_ingested += count;
        total_ingest_time_ms += time_ms;
        total_embedding_time_ms += embed_time_ms;
        total_embeddings_generated += embed_count;
        last_ingest_ms = time_ms;
        last_embed_ms = embed_time_ms;
    }
    
    void record_search(double total_ms, double bm25_ms, double vector_ms, int result_count) {
        std::lock_guard<std::mutex> lock(mtx);
        total_searches++;
        total_search_time_ms += total_ms;
        total_bm25_time_ms += bm25_ms;
        total_vector_time_ms += vector_ms;
        last_search_ms = total_ms;
        last_bm25_ms = bm25_ms;
        last_vector_ms = vector_ms;
        last_result_count = result_count;
    }
    
    std::string summary() const {
        std::ostringstream ss;
        ss << std::fixed << std::setprecision(2);
        ss << "=== Performance Stats ===\n";
        ss << "Ingest:\n";
        ss << "  Total messages: " << total_messages_ingested << "\n";
        ss << "  Total time: " << total_ingest_time_ms << "ms\n";
        if (total_messages_ingested > 0) {
            ss << "  Avg per message: " << (total_ingest_time_ms / total_messages_ingested) << "ms\n";
        }
        ss << "  Embeddings: " << total_embeddings_generated << " in " << total_embedding_time_ms << "ms\n";
        if (total_embeddings_generated > 0) {
            ss << "  Avg embedding: " << (total_embedding_time_ms / total_embeddings_generated) << "ms\n";
        }
        ss << "\nSearch:\n";
        ss << "  Total searches: " << total_searches << "\n";
        if (total_searches > 0) {
            ss << "  Avg total: " << (total_search_time_ms / total_searches) << "ms\n";
            ss << "  Avg BM25: " << (total_bm25_time_ms / total_searches) << "ms\n";
            ss << "  Avg Vector: " << (total_vector_time_ms / total_searches) << "ms\n";
        }
        ss << "\nLast operation:\n";
        ss << "  Ingest: " << last_ingest_ms << "ms (embed: " << last_embed_ms << "ms)\n";
        ss << "  Search: " << last_search_ms << "ms (BM25: " << last_bm25_ms << "ms, Vector: " << last_vector_ms << "ms)\n";
        ss << "  Results: " << last_result_count << "\n";
        return ss.str();
    }
};

// Global stats instance
inline PerfStats& get_perf_stats() {
    static PerfStats stats;
    return stats;
}

// Helper macro for logging with timing
#define PERF_LOG(msg, time_ms) \
    std::cout << "[PERF] " << msg << " (" << std::fixed << std::setprecision(2) << time_ms << "ms)" << std::endl

