#pragma once

#include <string>
#include <vector>
#include <unordered_map>
#include <utility>

class WordPieceTokenizer {
public:
    explicit WordPieceTokenizer(const std::string& vocab_path);
    
    // Tokenize text into word pieces
    std::vector<std::string> tokenize(const std::string& text);
    
    // Convert tokens to IDs and create attention mask
    std::pair<std::vector<int64_t>, std::vector<int64_t>> encode(
        const std::vector<std::string>& tokens,
        int max_length = 512
    );
    
    // Get token ID
    int64_t token_to_id(const std::string& token);
    
    // Special tokens
    static constexpr int64_t PAD_ID = 0;
    static constexpr int64_t UNK_ID = 100;
    static constexpr int64_t CLS_ID = 101;
    static constexpr int64_t SEP_ID = 102;

private:
    std::unordered_map<std::string, int64_t> vocab_;
    int64_t unk_id_ = UNK_ID;
    
    // WordPiece algorithm
    std::vector<std::string> wordpiece_tokenize(const std::string& word);
    
    // Basic tokenization (split on whitespace/punctuation)
    std::vector<std::string> basic_tokenize(const std::string& text);
    
    // Load vocabulary from file
    void load_vocab(const std::string& path);
};

