#pragma once

#include <string>
#include <vector>
#include <utility>

class CohereReranker {
public:
    explicit CohereReranker(const std::string& api_key = "");
    
    // Rerank documents for a query
    // Returns vector of (original_index, relevance_score) sorted by score descending
    std::vector<std::pair<size_t, double>> rerank(
        const std::string& query,
        const std::vector<std::string>& documents,
        int top_n = 20
    );
    
    // Check if reranker is available (has API key)
    bool is_available() const;
    
    // Set API key
    void set_api_key(const std::string& api_key);

private:
    std::string api_key_;
    std::string api_url_ = "https://api.cohere.ai/v1/rerank";
    std::string model_ = "rerank-english-v3.0";
    
    // Make HTTP request to Cohere API
    std::string make_request(const std::string& query, 
                            const std::vector<std::string>& documents,
                            int top_n);
};
