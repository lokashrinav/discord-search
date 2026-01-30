#pragma once

#include <string>
#include <vector>

class OpenAIEmbedder {
public:
    explicit OpenAIEmbedder(const std::string& api_key);
    ~OpenAIEmbedder();
    
    // Embed a single text
    std::vector<float> embed_single(const std::string& text);
    
    // Embed multiple texts in batch (more efficient)
    std::vector<std::vector<float>> embed_batch(const std::vector<std::string>& texts);
    
    // Check if embedder is functional
    bool is_available() const { return !api_key_.empty(); }
    
    // Get embedding dimensions
    static constexpr int dimensions() { return 1536; } // text-embedding-3-small

private:
    std::string api_key_;
    std::string model_ = "text-embedding-3-small";
    int max_batch_size_ = 100;
    int max_retries_ = 3;
    
    std::string make_request(const std::string& body);
    void sleep_with_backoff(int attempt);
};

