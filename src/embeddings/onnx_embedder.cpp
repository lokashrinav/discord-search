#include "onnx_embedder.hpp"
#include <cmath>
#include <stdexcept>
#include <numeric>
#include <algorithm>

#ifdef HAVE_ONNX

ONNXEmbedder::ONNXEmbedder(const std::string& model_path, const std::string& tokenizer_path)
    : env_(ORT_LOGGING_LEVEL_WARNING, "ONNXEmbedder")
    , memory_info_(Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault))
{
    // Load tokenizer
    tokenizer_ = std::make_unique<WordPieceTokenizer>(tokenizer_path);
    
    // Configure session options
    session_options_.SetIntraOpNumThreads(4);
    session_options_.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_ENABLE_ALL);
    
    // Load ONNX model
    session_ = std::make_unique<Ort::Session>(env_, model_path.c_str(), session_options_);
    
    // Get input/output names
    Ort::AllocatorWithDefaultOptions allocator;
    
    size_t num_inputs = session_->GetInputCount();
    for (size_t i = 0; i < num_inputs; ++i) {
        auto name = session_->GetInputNameAllocated(i, allocator);
        input_names_.push_back(strdup(name.get()));
    }
    
    size_t num_outputs = session_->GetOutputCount();
    for (size_t i = 0; i < num_outputs; ++i) {
        auto name = session_->GetOutputNameAllocated(i, allocator);
        output_names_.push_back(strdup(name.get()));
    }
    
    // Determine embedding dimensions from output shape
    auto output_info = session_->GetOutputTypeInfo(0);
    auto shape = output_info.GetTensorTypeAndShapeInfo().GetShape();
    if (shape.size() >= 2) {
        dimensions_ = static_cast<int>(shape.back());
    }
}

ONNXEmbedder::~ONNXEmbedder() {
    for (auto name : input_names_) {
        free(const_cast<char*>(name));
    }
    for (auto name : output_names_) {
        free(const_cast<char*>(name));
    }
}

bool ONNXEmbedder::is_available() const {
    return session_ != nullptr && tokenizer_ != nullptr;
}

std::vector<float> ONNXEmbedder::embed_single(const std::string& text) {
    auto batch_result = embed_batch({text});
    if (batch_result.empty()) {
        throw std::runtime_error("Failed to embed text");
    }
    return batch_result[0];
}

std::vector<std::vector<float>> ONNXEmbedder::embed_batch(const std::vector<std::string>& texts) {
    if (!is_available()) {
        throw std::runtime_error("ONNX embedder not available");
    }
    
    if (texts.empty()) {
        return {};
    }
    
    int batch_size = static_cast<int>(texts.size());
    
    // Tokenize all texts
    std::vector<std::vector<int64_t>> all_input_ids;
    std::vector<std::vector<int64_t>> all_attention_masks;
    int actual_max_length = 0;
    
    for (const auto& text : texts) {
        auto tokens = tokenizer_->tokenize(text);
        auto [input_ids, attention_mask] = tokenizer_->encode(tokens, max_length_);
        
        all_input_ids.push_back(std::move(input_ids));
        all_attention_masks.push_back(std::move(attention_mask));
        actual_max_length = std::max(actual_max_length, static_cast<int>(all_input_ids.back().size()));
    }
    
    // Pad to uniform length
    for (size_t i = 0; i < texts.size(); ++i) {
        while (all_input_ids[i].size() < static_cast<size_t>(actual_max_length)) {
            all_input_ids[i].push_back(0);  // PAD token
            all_attention_masks[i].push_back(0);
        }
    }
    
    // Flatten to contiguous arrays
    std::vector<int64_t> flat_input_ids;
    std::vector<int64_t> flat_attention_mask;
    
    for (size_t i = 0; i < texts.size(); ++i) {
        flat_input_ids.insert(flat_input_ids.end(), 
                              all_input_ids[i].begin(), 
                              all_input_ids[i].end());
        flat_attention_mask.insert(flat_attention_mask.end(), 
                                   all_attention_masks[i].begin(), 
                                   all_attention_masks[i].end());
    }
    
    // Create tensors
    std::vector<int64_t> input_shape = {batch_size, actual_max_length};
    
    Ort::Value input_ids_tensor = Ort::Value::CreateTensor<int64_t>(
        memory_info_, flat_input_ids.data(), flat_input_ids.size(),
        input_shape.data(), input_shape.size()
    );
    
    Ort::Value attention_mask_tensor = Ort::Value::CreateTensor<int64_t>(
        memory_info_, flat_attention_mask.data(), flat_attention_mask.size(),
        input_shape.data(), input_shape.size()
    );
    
    // Run inference
    std::vector<Ort::Value> inputs;
    inputs.push_back(std::move(input_ids_tensor));
    inputs.push_back(std::move(attention_mask_tensor));
    
    auto outputs = session_->Run(
        Ort::RunOptions{nullptr},
        input_names_.data(),
        inputs.data(),
        inputs.size(),
        output_names_.data(),
        output_names_.size()
    );
    
    // Extract embeddings with mean pooling
    auto& output = outputs[0];
    auto output_shape = output.GetTensorTypeAndShapeInfo().GetShape();
    
    const float* hidden_states = output.GetTensorData<float>();
    int hidden_size = static_cast<int>(output_shape.back());
    
    std::vector<std::vector<float>> embeddings;
    
    for (int i = 0; i < batch_size; ++i) {
        const float* batch_hidden = hidden_states + i * actual_max_length * hidden_size;
        auto embedding = mean_pool(batch_hidden, all_attention_masks[i], actual_max_length, hidden_size);
        normalize(embedding);
        embeddings.push_back(std::move(embedding));
    }
    
    return embeddings;
}

std::vector<float> ONNXEmbedder::mean_pool(const float* hidden_states,
                                            const std::vector<int64_t>& attention_mask,
                                            int seq_length, int hidden_size) {
    std::vector<float> pooled(hidden_size, 0.0f);
    int valid_tokens = 0;
    
    for (int t = 0; t < seq_length; ++t) {
        if (attention_mask[t] == 0) continue;
        
        valid_tokens++;
        for (int h = 0; h < hidden_size; ++h) {
            pooled[h] += hidden_states[t * hidden_size + h];
        }
    }
    
    if (valid_tokens > 0) {
        for (int h = 0; h < hidden_size; ++h) {
            pooled[h] /= valid_tokens;
        }
    }
    
    return pooled;
}

void ONNXEmbedder::normalize(std::vector<float>& vec) {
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

#else

// Stub implementation when ONNX is not available
ONNXEmbedder::ONNXEmbedder(const std::string&, const std::string&) {}
ONNXEmbedder::~ONNXEmbedder() = default;
bool ONNXEmbedder::is_available() const { return false; }
std::vector<float> ONNXEmbedder::embed_single(const std::string&) {
    throw std::runtime_error("ONNX not available");
}
std::vector<std::vector<float>> ONNXEmbedder::embed_batch(const std::vector<std::string>&) {
    throw std::runtime_error("ONNX not available");
}
std::vector<float> ONNXEmbedder::mean_pool(const float*, const std::vector<int64_t>&, int, int) {
    return {};
}
void ONNXEmbedder::normalize(std::vector<float>&) {}

#endif

