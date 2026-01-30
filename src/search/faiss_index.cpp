#include "faiss_index.hpp"
#include <fstream>
#include <stdexcept>
#include <cmath>
#include <algorithm>
#include <queue>

#ifdef HAVE_FAISS
#include <faiss/index_io.h>
#endif

FAISSIndex::FAISSIndex(int dimensions) : dimensions_(dimensions) {
#ifdef HAVE_FAISS
    index_ = std::make_unique<faiss::IndexFlatIP>(dimensions);
#endif
}

FAISSIndex::~FAISSIndex() = default;

void FAISSIndex::normalize(std::vector<float>& vec) {
    float norm = 0.0f;
    for (float v : vec) {
        norm += v * v;
    }
    norm = std::sqrt(norm);
    if (norm > 0) {
        for (float& v : vec) {
            v /= norm;
        }
    }
}

float FAISSIndex::cosine_similarity(const std::vector<float>& a, const std::vector<float>& b) {
    if (a.size() != b.size()) return 0.0f;
    
    float dot = 0.0f;
    for (size_t i = 0; i < a.size(); ++i) {
        dot += a[i] * b[i];
    }
    return dot;  // Already normalized, so dot product = cosine similarity
}

void FAISSIndex::add(const std::string& id, const std::vector<float>& vector) {
    if (static_cast<int>(vector.size()) != dimensions_) {
        throw std::runtime_error("Vector dimension mismatch");
    }
    
    std::vector<float> normalized = vector;
    normalize(normalized);
    
#ifdef HAVE_FAISS
    index_->add(1, normalized.data());
#else
    vectors_.push_back(normalized);
#endif
    id_map_.push_back(id);
}

void FAISSIndex::add_batch(const std::vector<std::string>& ids, const std::vector<std::vector<float>>& vectors) {
    if (ids.size() != vectors.size()) {
        throw std::runtime_error("ID and vector count mismatch");
    }
    
    if (vectors.empty()) return;
    
#ifdef HAVE_FAISS
    // Flatten and normalize vectors
    std::vector<float> flat_vectors(vectors.size() * dimensions_);
    for (size_t i = 0; i < vectors.size(); ++i) {
        if (static_cast<int>(vectors[i].size()) != dimensions_) {
            throw std::runtime_error("Vector dimension mismatch at index " + std::to_string(i));
        }
        
        std::vector<float> normalized = vectors[i];
        normalize(normalized);
        std::copy(normalized.begin(), normalized.end(), flat_vectors.begin() + i * dimensions_);
    }
    
    index_->add(vectors.size(), flat_vectors.data());
    id_map_.insert(id_map_.end(), ids.begin(), ids.end());
#else
    // Fallback: store individually
    for (size_t i = 0; i < vectors.size(); ++i) {
        if (static_cast<int>(vectors[i].size()) != dimensions_) {
            throw std::runtime_error("Vector dimension mismatch at index " + std::to_string(i));
        }
        std::vector<float> normalized = vectors[i];
        normalize(normalized);
        vectors_.push_back(normalized);
        id_map_.push_back(ids[i]);
    }
#endif
}

std::vector<std::pair<std::string, float>> FAISSIndex::search(const std::vector<float>& query, int top_k) {
    if (static_cast<int>(query.size()) != dimensions_) {
        throw std::runtime_error("Query dimension mismatch");
    }
    
    if (id_map_.empty()) {
        return {};
    }
    
    std::vector<float> normalized_query = query;
    normalize(normalized_query);
    
#ifdef HAVE_FAISS
    if (index_->ntotal == 0) {
        return {};
    }
    
    // Adjust k if we have fewer vectors
    int actual_k = std::min(top_k, static_cast<int>(index_->ntotal));
    
    std::vector<float> distances(actual_k);
    std::vector<faiss::idx_t> indices(actual_k);
    
    index_->search(1, normalized_query.data(), actual_k, distances.data(), indices.data());
    
    std::vector<std::pair<std::string, float>> results;
    for (int i = 0; i < actual_k; ++i) {
        if (indices[i] >= 0 && indices[i] < static_cast<faiss::idx_t>(id_map_.size())) {
            results.emplace_back(id_map_[indices[i]], distances[i]);
        }
    }
    
    return results;
#else
    // Fallback: brute-force search with priority queue
    // Use min-heap to keep top-k results
    using ScorePair = std::pair<float, size_t>;  // (score, index)
    std::priority_queue<ScorePair, std::vector<ScorePair>, std::greater<ScorePair>> pq;
    
    for (size_t i = 0; i < vectors_.size(); ++i) {
        float score = cosine_similarity(normalized_query, vectors_[i]);
        
        if (static_cast<int>(pq.size()) < top_k) {
            pq.emplace(score, i);
        } else if (score > pq.top().first) {
            pq.pop();
            pq.emplace(score, i);
        }
    }
    
    // Extract results in descending order
    std::vector<std::pair<std::string, float>> results;
    while (!pq.empty()) {
        auto [score, idx] = pq.top();
        pq.pop();
        results.emplace_back(id_map_[idx], score);
    }
    
    // Reverse to get highest scores first
    std::reverse(results.begin(), results.end());
    return results;
#endif
}

void FAISSIndex::save(const std::string& path) {
#ifdef HAVE_FAISS
    // Save FAISS index
    faiss::write_index(index_.get(), (path + ".faiss").c_str());
#else
    // Fallback: save vectors to binary file
    std::ofstream vofs(path + ".vectors", std::ios::binary);
    if (!vofs) {
        throw std::runtime_error("Failed to open vectors file for writing");
    }
    
    int32_t dims = dimensions_;
    size_t count = vectors_.size();
    vofs.write(reinterpret_cast<const char*>(&dims), sizeof(dims));
    vofs.write(reinterpret_cast<const char*>(&count), sizeof(count));
    
    for (const auto& vec : vectors_) {
        vofs.write(reinterpret_cast<const char*>(vec.data()), vec.size() * sizeof(float));
    }
#endif
    
    // Save ID map (same for both)
    std::ofstream ofs(path + ".idmap", std::ios::binary);
    if (!ofs) {
        throw std::runtime_error("Failed to open ID map file for writing");
    }
    
    size_t size = id_map_.size();
    ofs.write(reinterpret_cast<const char*>(&size), sizeof(size));
    for (const auto& id : id_map_) {
        size_t len = id.size();
        ofs.write(reinterpret_cast<const char*>(&len), sizeof(len));
        ofs.write(id.data(), len);
    }
}

void FAISSIndex::load(const std::string& path) {
#ifdef HAVE_FAISS
    // Load FAISS index
    std::string faiss_path = path + ".faiss";
    std::ifstream check(faiss_path);
    if (check.good()) {
        check.close();
        faiss::Index* loaded = faiss::read_index(faiss_path.c_str());
        index_.reset(dynamic_cast<faiss::IndexFlatIP*>(loaded));
        if (!index_) {
            delete loaded;
            throw std::runtime_error("Loaded index is not IndexFlatIP");
        }
    }
#else
    // Fallback: load vectors from binary file
    std::string vectors_path = path + ".vectors";
    std::ifstream vifs(vectors_path, std::ios::binary);
    if (vifs.good()) {
        int32_t dims;
        size_t count;
        vifs.read(reinterpret_cast<char*>(&dims), sizeof(dims));
        vifs.read(reinterpret_cast<char*>(&count), sizeof(count));
        
        dimensions_ = dims;
        vectors_.clear();
        vectors_.reserve(count);
        
        for (size_t i = 0; i < count; ++i) {
            std::vector<float> vec(dims);
            vifs.read(reinterpret_cast<char*>(vec.data()), dims * sizeof(float));
            vectors_.push_back(std::move(vec));
        }
    }
#endif
    
    // Load ID map (same for both)
    std::string idmap_path = path + ".idmap";
    std::ifstream ifs(idmap_path, std::ios::binary);
    if (!ifs.good()) {
        return;  // No ID map file, start fresh
    }
    
    size_t size;
    ifs.read(reinterpret_cast<char*>(&size), sizeof(size));
    id_map_.clear();
    id_map_.reserve(size);
    
    for (size_t i = 0; i < size; ++i) {
        size_t len;
        ifs.read(reinterpret_cast<char*>(&len), sizeof(len));
        std::string id(len, '\0');
        ifs.read(id.data(), len);
        id_map_.push_back(std::move(id));
    }
}
