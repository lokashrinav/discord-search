#pragma once

#include <string>
#include <vector>
#include <utility>
#include <memory>

#ifdef HAVE_ONNX
#include <onnxruntime_cxx_api.h>
#endif

#include "embeddings/tokenizer.hpp"

class CrossEncoderReranker {
public:
    explicit CrossEncoderReranker(const std::string& model_path, const std::string& tokenizer_path);
    ~CrossEncoderReranker();
    
    // Score a single query-document pair
    float score(const std::string& query, const std::string& document);
    
    // Score multiple query-document pairs
    std::vector<float> score_batch(const std::vector<std::pair<std::string, std::string>>& pairs);
    
    // Rerank documents for a query, returns indices sorted by relevance (descending)
    std::vector<size_t> rerank(const std::string& query, 
                                const std::vector<std::string>& documents,
                                int top_k = -1);
    
    // Check if reranker is functional
    bool is_available() const;

private:
    int max_length_ = 256;
    
    std::unique_ptr<WordPieceTokenizer> tokenizer_;
    
#ifdef HAVE_ONNX
    Ort::Env env_;
    Ort::SessionOptions session_options_;
    std::unique_ptr<Ort::Session> session_;
    Ort::MemoryInfo memory_info_;
    
    std::vector<const char*> input_names_;
    std::vector<const char*> output_names_;
#endif
    
    // Tokenize a query-document pair
    std::pair<std::vector<int64_t>, std::vector<int64_t>> encode_pair(
        const std::string& query, 
        const std::string& document
    );
};

