#pragma once

#include <string>
#include <vector>
#include <utility>
#include <memory>
#include <unordered_map>

#ifdef HAVE_FAISS
#include <faiss/IndexFlat.h>
#endif

class FAISSIndex {
public:
    explicit FAISSIndex(int dimensions = 1536);
    ~FAISSIndex();
    
    // Add a vector with its ID
    void add(const std::string& id, const std::vector<float>& vector);
    
    // Add multiple vectors
    void add_batch(const std::vector<std::string>& ids, const std::vector<std::vector<float>>& vectors);
    
    // Search for similar vectors, returns (id, score) pairs
    std::vector<std::pair<std::string, float>> search(const std::vector<float>& query, int top_k);
    
    // Persistence
    void save(const std::string& path);
    void load(const std::string& path);
    
    // Stats
    size_t size() const { return id_map_.size(); }
    bool is_available() const { return true; }  // Always available now with fallback

private:
    int dimensions_;
    std::vector<std::string> id_map_;  // idx -> message_id
    
#ifdef HAVE_FAISS
    std::unique_ptr<faiss::IndexFlatIP> index_;
#else
    // Fallback: store vectors in memory for brute-force search
    std::vector<std::vector<float>> vectors_;
#endif
    
    // Normalize vector for cosine similarity
    static void normalize(std::vector<float>& vec);
    
    // Compute cosine similarity (dot product of normalized vectors)
    static float cosine_similarity(const std::vector<float>& a, const std::vector<float>& b);
};

