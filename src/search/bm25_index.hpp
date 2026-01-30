#pragma once

#include <string>
#include <vector>
#include <unordered_map>
#include <unordered_set>
#include <utility>

class BM25Index {
public:
    BM25Index(double k1 = 1.5, double b = 0.75);
    
    // Add a document
    void add(const std::string& id, const std::string& content);
    
    // Add multiple documents
    void add_batch(const std::vector<std::string>& ids, const std::vector<std::string>& contents);
    
    // Search, returns (id, score) pairs sorted by score descending
    std::vector<std::pair<std::string, double>> search(const std::string& query, int top_k);
    
    // Persistence
    void save(const std::string& path);
    void load(const std::string& path);
    
    // Stats
    size_t size() const { return doc_lengths_.size(); }
    size_t vocabulary_size() const { return inverted_index_.size(); }

private:
    double k1_;
    double b_;
    
    // Inverted index: term -> list of (doc_id, term_frequency)
    std::unordered_map<std::string, std::vector<std::pair<std::string, int>>> inverted_index_;
    
    // Document lengths (number of tokens)
    std::unordered_map<std::string, int> doc_lengths_;
    
    // Average document length
    double avg_doc_length_ = 0.0;
    
    // Total documents
    size_t total_docs_ = 0;
    
    // Stopwords
    static const std::unordered_set<std::string> stopwords_;
    
    // Tokenize text
    std::vector<std::string> tokenize(const std::string& text);
    
    // Calculate IDF
    double idf(const std::string& term);
    
    // Update average document length
    void update_avg_doc_length();
};

