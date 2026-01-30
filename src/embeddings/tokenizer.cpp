#include "tokenizer.hpp"
#include <fstream>
#include <sstream>
#include <algorithm>
#include <cctype>
#include <stdexcept>

WordPieceTokenizer::WordPieceTokenizer(const std::string& vocab_path) {
    load_vocab(vocab_path);
}

void WordPieceTokenizer::load_vocab(const std::string& path) {
    std::ifstream file(path);
    if (!file.is_open()) {
        // Try vocab.txt in the directory
        std::ifstream vocab_file(path + "/vocab.txt");
        if (!vocab_file.is_open()) {
            throw std::runtime_error("Could not open vocabulary file: " + path);
        }
        file = std::move(vocab_file);
    }
    
    std::string line;
    int64_t id = 0;
    while (std::getline(file, line)) {
        // Remove trailing whitespace
        while (!line.empty() && std::isspace(line.back())) {
            line.pop_back();
        }
        if (!line.empty()) {
            vocab_[line] = id++;
        }
    }
    
    // Update UNK ID if present in vocab
    auto it = vocab_.find("[UNK]");
    if (it != vocab_.end()) {
        unk_id_ = it->second;
    }
}

std::vector<std::string> WordPieceTokenizer::basic_tokenize(const std::string& text) {
    std::vector<std::string> tokens;
    std::string current;
    
    for (char c : text) {
        if (std::isspace(static_cast<unsigned char>(c))) {
            if (!current.empty()) {
                tokens.push_back(current);
                current.clear();
            }
        } else if (std::ispunct(static_cast<unsigned char>(c))) {
            if (!current.empty()) {
                tokens.push_back(current);
                current.clear();
            }
            tokens.push_back(std::string(1, c));
        } else {
            current += std::tolower(static_cast<unsigned char>(c));
        }
    }
    
    if (!current.empty()) {
        tokens.push_back(current);
    }
    
    return tokens;
}

std::vector<std::string> WordPieceTokenizer::wordpiece_tokenize(const std::string& word) {
    if (word.empty()) {
        return {};
    }
    
    // Check if whole word is in vocabulary
    if (vocab_.count(word)) {
        return {word};
    }
    
    std::vector<std::string> tokens;
    size_t start = 0;
    
    while (start < word.size()) {
        size_t end = word.size();
        std::string cur_substr;
        bool found = false;
        
        while (start < end) {
            std::string substr = word.substr(start, end - start);
            if (start > 0) {
                substr = "##" + substr;
            }
            
            if (vocab_.count(substr)) {
                cur_substr = substr;
                found = true;
                break;
            }
            end--;
        }
        
        if (!found) {
            // Unknown subword
            tokens.push_back("[UNK]");
            break;
        }
        
        tokens.push_back(cur_substr);
        start = end;
    }
    
    return tokens;
}

std::vector<std::string> WordPieceTokenizer::tokenize(const std::string& text) {
    std::vector<std::string> tokens;
    
    auto basic_tokens = basic_tokenize(text);
    
    for (const auto& token : basic_tokens) {
        auto wordpieces = wordpiece_tokenize(token);
        tokens.insert(tokens.end(), wordpieces.begin(), wordpieces.end());
    }
    
    return tokens;
}

int64_t WordPieceTokenizer::token_to_id(const std::string& token) {
    auto it = vocab_.find(token);
    if (it != vocab_.end()) {
        return it->second;
    }
    return unk_id_;
}

std::pair<std::vector<int64_t>, std::vector<int64_t>> WordPieceTokenizer::encode(
    const std::vector<std::string>& tokens,
    int max_length) {
    
    std::vector<int64_t> input_ids;
    std::vector<int64_t> attention_mask;
    
    // Add [CLS] token
    input_ids.push_back(CLS_ID);
    attention_mask.push_back(1);
    
    // Add tokens (leaving room for [SEP])
    int max_tokens = max_length - 2;  // Reserve for [CLS] and [SEP]
    
    for (size_t i = 0; i < tokens.size() && static_cast<int>(i) < max_tokens; ++i) {
        input_ids.push_back(token_to_id(tokens[i]));
        attention_mask.push_back(1);
    }
    
    // Add [SEP] token
    input_ids.push_back(SEP_ID);
    attention_mask.push_back(1);
    
    // Pad to max_length if needed
    while (static_cast<int>(input_ids.size()) < max_length) {
        input_ids.push_back(PAD_ID);
        attention_mask.push_back(0);
    }
    
    return {input_ids, attention_mask};
}

