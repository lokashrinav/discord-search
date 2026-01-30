#pragma once

#include <string>
#include <vector>
#include <utility>
#include <unordered_map>
#include <algorithm>

namespace rrf {

// Fuse two ranked lists using Reciprocal Rank Fusion with score calibration
// k is the RRF constant (typically 60)
// Returns results sorted by combined relevance with calibrated scores
inline std::vector<std::pair<std::string, double>> fuse(
    const std::vector<std::pair<std::string, float>>& list1,  // from FAISS (id, cosine_similarity)
    const std::vector<std::pair<std::string, double>>& list2, // from BM25 (id, bm25_score)
    int k = 60,
    double weight1 = 1.0,
    double weight2 = 1.0
) {
    std::unordered_map<std::string, double> rrf_scores;
    std::unordered_map<std::string, double> vector_scores;  // Raw cosine similarity
    std::unordered_map<std::string, double> bm25_norm_scores;  // Normalized BM25
    std::unordered_map<std::string, int> appearance_count;  // How many lists contain this id
    std::unordered_map<std::string, size_t> vector_rank;  // Rank in FAISS results
    std::unordered_map<std::string, size_t> bm25_rank;  // Rank in BM25 results
    
    // Normalize BM25 scores
    double max_bm25 = 0.0;
    for (const auto& item : list2) {
        max_bm25 = std::max(max_bm25, item.second);
    }
    
    // Process FAISS results
    for (size_t i = 0; i < list1.size(); ++i) {
        const auto& id = list1[i].first;
        float cosine = list1[i].second;
        
        rrf_scores[id] += weight1 * (1.0 / (k + i + 1));
        vector_scores[id] = cosine;
        vector_rank[id] = i;
        appearance_count[id]++;
    }
    
    // Process BM25 results
    for (size_t i = 0; i < list2.size(); ++i) {
        const auto& id = list2[i].first;
        double bm25 = list2[i].second;
        
        rrf_scores[id] += weight2 * (1.0 / (k + i + 1));
        bm25_norm_scores[id] = max_bm25 > 0 ? bm25 / max_bm25 : 0.0;
        bm25_rank[id] = i;
        appearance_count[id]++;
    }
    
    // Sort by RRF score
    std::vector<std::pair<std::string, double>> sorted_by_rrf;
    for (const auto& [id, score] : rrf_scores) {
        sorted_by_rrf.emplace_back(id, score);
    }
    std::sort(sorted_by_rrf.begin(), sorted_by_rrf.end(),
              [](const auto& a, const auto& b) { return a.second > b.second; });
    
    // Compute final display scores with improved calibration
    std::vector<std::pair<std::string, double>> results;
    
    for (size_t rank = 0; rank < sorted_by_rrf.size(); ++rank) {
        const auto& id = sorted_by_rrf[rank].first;
        
        // Get component scores
        double vec_score = vector_scores.count(id) ? vector_scores[id] : 0.0;
        double bm25_score = bm25_norm_scores.count(id) ? bm25_norm_scores[id] : 0.0;
        bool in_both = appearance_count[id] >= 2;
        
        // Compute blended score with intersection boost
        double final_score;
        if (vec_score > 0 && bm25_score > 0) {
            // Both scores available - intersection boost!
            // Items appearing in both lists are more likely relevant
            double base = 0.7 * vec_score + 0.3 * bm25_score;
            
            // Boost based on ranks in both lists
            size_t vr = vector_rank[id];
            size_t br = bm25_rank[id];
            double rank_boost = 1.0;
            
            // Strong boost if top in both lists
            if (vr < 5 && br < 5) {
                rank_boost = 1.3;  // 30% boost
            } else if (vr < 10 && br < 10) {
                rank_boost = 1.15;  // 15% boost
            } else if (vr < 20 && br < 20) {
                rank_boost = 1.05;  // 5% boost
            }
            
            final_score = std::min(1.0, base * rank_boost);
        } else if (vec_score > 0) {
            // Only vector score - semantic match without keyword
            final_score = vec_score * 0.9;  // Slight penalty for no keyword match
        } else if (bm25_score > 0) {
            // Only BM25 score - keyword match without semantic
            // Cap lower since keyword-only is less reliable
            final_score = std::min(bm25_score * 0.5, 0.5);
        } else {
            final_score = 0.0;
        }
        
        // Apply rank decay for differentiation (smaller decay)
        final_score *= (1.0 - rank * 0.001);  // 0.1% decay per rank
        
        results.emplace_back(id, std::max(0.0, std::min(1.0, final_score)));
    }
    
    return results;
}

// Overload for when both lists have the same score type
inline std::vector<std::pair<std::string, double>> fuse(
    const std::vector<std::string>& list1,
    const std::vector<std::string>& list2,
    int k = 60,
    double weight1 = 1.0,
    double weight2 = 1.0
) {
    std::unordered_map<std::string, double> scores;
    
    for (size_t i = 0; i < list1.size(); ++i) {
        scores[list1[i]] += weight1 * (1.0 / (k + i + 1));
    }
    
    for (size_t i = 0; i < list2.size(); ++i) {
        scores[list2[i]] += weight2 * (1.0 / (k + i + 1));
    }
    
    std::vector<std::pair<std::string, double>> results;
    results.reserve(scores.size());
    for (const auto& [id, score] : scores) {
        results.emplace_back(id, score);
    }
    
    std::sort(results.begin(), results.end(),
              [](const auto& a, const auto& b) { return a.second > b.second; });
    
    return results;
}

} // namespace rrf

