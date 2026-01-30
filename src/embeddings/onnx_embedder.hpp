#pragma once

#include <string>
#include <vector>
#include <memory>

#ifdef HAVE_ONNX
#include <onnxruntime_cxx_api.h>
#endif

#include "tokenizer.hpp"

class ONNXEmbedder {
public:
    explicit ONNXEmbedder(const std::string& model_path, const std::string& tokenizer_path);
    ~ONNXEmbedder();
    
    // Embed a single text
    std::vector<float> embed_single(const std::string& text);
    
    // Embed multiple texts in batch
    std::vector<std::vector<float>> embed_batch(const std::vector<std::string>& texts);
    
    // Check if embedder is functional
    bool is_available() const;
    
    // Get embedding dimensions
    int dimensions() const { return dimensions_; }

private:
    int dimensions_ = 384;  // Default for bge-small
    int max_length_ = 512;
    
    std::unique_ptr<WordPieceTokenizer> tokenizer_;
    
#ifdef HAVE_ONNX
    Ort::Env env_;
    Ort::SessionOptions session_options_;
    std::unique_ptr<Ort::Session> session_;
    Ort::MemoryInfo memory_info_;
    
    std::vector<const char*> input_names_;
    std::vector<const char*> output_names_;
#endif
    
    // Mean pooling over token embeddings
    std::vector<float> mean_pool(const float* hidden_states, 
                                  const std::vector<int64_t>& attention_mask,
                                  int seq_length, int hidden_size);
    
    // L2 normalize vector
    void normalize(std::vector<float>& vec);
};

