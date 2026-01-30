#include "cross_encoder.hpp"
#include <algorithm>
#include <stdexcept>
#include <numeric>

#ifdef HAVE_ONNX

CrossEncoderReranker::CrossEncoderReranker(const std::string& model_path, const std::string& tokenizer_path)
    : env_(ORT_LOGGING_LEVEL_WARNING, "CrossEncoderReranker")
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
}

CrossEncoderReranker::~CrossEncoderReranker() {
    for (auto name : input_names_) {
        free(const_cast<char*>(name));
    }
    for (auto name : output_names_) {
        free(const_cast<char*>(name));
    }
}

bool CrossEncoderReranker::is_available() const {
    return session_ != nullptr && tokenizer_ != nullptr;
}

std::pair<std::vector<int64_t>, std::vector<int64_t>> CrossEncoderReranker::encode_pair(
    const std::string& query, 
    const std::string& document) {
    
    // Tokenize both texts
    auto query_tokens = tokenizer_->tokenize(query);
    auto doc_tokens = tokenizer_->tokenize(document);
    
    std::vector<int64_t> input_ids;
    std::vector<int64_t> attention_mask;
    
    // [CLS] query [SEP] document [SEP]
    input_ids.push_back(WordPieceTokenizer::CLS_ID);
    attention_mask.push_back(1);
    
    // Add query tokens
    int remaining = max_length_ - 3;  // Reserve [CLS], 2x[SEP]
    int query_limit = remaining / 2;
    
    for (size_t i = 0; i < query_tokens.size() && static_cast<int>(i) < query_limit; ++i) {
        input_ids.push_back(tokenizer_->token_to_id(query_tokens[i]));
        attention_mask.push_back(1);
    }
    
    input_ids.push_back(WordPieceTokenizer::SEP_ID);
    attention_mask.push_back(1);
    
    // Add document tokens
    int doc_limit = max_length_ - static_cast<int>(input_ids.size()) - 1;
    
    for (size_t i = 0; i < doc_tokens.size() && static_cast<int>(i) < doc_limit; ++i) {
        input_ids.push_back(tokenizer_->token_to_id(doc_tokens[i]));
        attention_mask.push_back(1);
    }
    
    input_ids.push_back(WordPieceTokenizer::SEP_ID);
    attention_mask.push_back(1);
    
    // Pad to max_length
    while (static_cast<int>(input_ids.size()) < max_length_) {
        input_ids.push_back(WordPieceTokenizer::PAD_ID);
        attention_mask.push_back(0);
    }
    
    return {input_ids, attention_mask};
}

float CrossEncoderReranker::score(const std::string& query, const std::string& document) {
    auto scores = score_batch({{query, document}});
    return scores.empty() ? 0.0f : scores[0];
}

std::vector<float> CrossEncoderReranker::score_batch(
    const std::vector<std::pair<std::string, std::string>>& pairs) {
    
    if (!is_available()) {
        throw std::runtime_error("Cross-encoder reranker not available");
    }
    
    if (pairs.empty()) {
        return {};
    }
    
    int batch_size = static_cast<int>(pairs.size());
    
    // Encode all pairs
    std::vector<int64_t> flat_input_ids;
    std::vector<int64_t> flat_attention_mask;
    
    for (const auto& [query, doc] : pairs) {
        auto [ids, mask] = encode_pair(query, doc);
        flat_input_ids.insert(flat_input_ids.end(), ids.begin(), ids.end());
        flat_attention_mask.insert(flat_attention_mask.end(), mask.begin(), mask.end());
    }
    
    // Create tensors
    std::vector<int64_t> input_shape = {batch_size, max_length_};
    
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
    
    // Extract scores
    const float* logits = outputs[0].GetTensorData<float>();
    
    std::vector<float> scores(batch_size);
    for (int i = 0; i < batch_size; ++i) {
        scores[i] = logits[i];
    }
    
    return scores;
}

std::vector<size_t> CrossEncoderReranker::rerank(
    const std::string& query,
    const std::vector<std::string>& documents,
    int top_k) {
    
    if (documents.empty()) {
        return {};
    }
    
    // Create pairs
    std::vector<std::pair<std::string, std::string>> pairs;
    for (const auto& doc : documents) {
        pairs.emplace_back(query, doc);
    }
    
    // Score all pairs
    auto scores = score_batch(pairs);
    
    // Create indices and sort by score (descending)
    std::vector<size_t> indices(documents.size());
    std::iota(indices.begin(), indices.end(), 0);
    
    std::sort(indices.begin(), indices.end(),
              [&scores](size_t a, size_t b) { return scores[a] > scores[b]; });
    
    // Return top_k if specified
    if (top_k > 0 && static_cast<size_t>(top_k) < indices.size()) {
        indices.resize(top_k);
    }
    
    return indices;
}

#else

// Stub implementation when ONNX is not available
CrossEncoderReranker::CrossEncoderReranker(const std::string&, const std::string&) {}
CrossEncoderReranker::~CrossEncoderReranker() = default;
bool CrossEncoderReranker::is_available() const { return false; }
float CrossEncoderReranker::score(const std::string&, const std::string&) {
    throw std::runtime_error("ONNX not available");
}
std::vector<float> CrossEncoderReranker::score_batch(const std::vector<std::pair<std::string, std::string>>&) {
    throw std::runtime_error("ONNX not available");
}
std::vector<size_t> CrossEncoderReranker::rerank(const std::string&, const std::vector<std::string>&, int) {
    throw std::runtime_error("ONNX not available");
}
std::pair<std::vector<int64_t>, std::vector<int64_t>> CrossEncoderReranker::encode_pair(const std::string&, const std::string&) {
    return {{}, {}};
}

#endif

