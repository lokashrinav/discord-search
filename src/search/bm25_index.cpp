#include "bm25_index.hpp"
#include <algorithm>
#include <cctype>
#include <cmath>
#include <fstream>
#include <sstream>
#include <queue>

const std::unordered_set<std::string> BM25Index::stopwords_ = {
    "a", "an", "and", "are", "as", "at", "be", "by", "for", "from",
    "has", "have", "he", "in", "is", "it", "its", "of", "on", "or",
    "that", "the", "to", "was", "were", "will", "with", "you", "your",
    "i", "me", "my", "we", "our", "they", "them", "their", "this",
    "but", "if", "not", "what", "which", "who", "would", "there",
    "been", "being", "do", "does", "did", "doing", "so", "can", "could",
    "should", "would", "just", "now", "then", "than", "too", "very"
};

BM25Index::BM25Index(double k1, double b) : k1_(k1), b_(b) {}

std::vector<std::string> BM25Index::tokenize(const std::string& text) {
    std::vector<std::string> tokens;
    std::string current_token;
    
    for (char c : text) {
        if (std::isalnum(static_cast<unsigned char>(c))) {
            current_token += std::tolower(static_cast<unsigned char>(c));
        } else {
            if (!current_token.empty()) {
                // Filter stopwords and short tokens
                if (current_token.length() > 1 && stopwords_.find(current_token) == stopwords_.end()) {
                    tokens.push_back(current_token);
                }
                current_token.clear();
            }
        }
    }
    
    // Don't forget the last token
    if (!current_token.empty() && current_token.length() > 1 && 
        stopwords_.find(current_token) == stopwords_.end()) {
        tokens.push_back(current_token);
    }
    
    return tokens;
}

void BM25Index::add(const std::string& id, const std::string& content) {
    std::vector<std::string> tokens = tokenize(content);
    
    // Count term frequencies
    std::unordered_map<std::string, int> term_freqs;
    for (const auto& token : tokens) {
        term_freqs[token]++;
    }
    
    // Update inverted index
    for (const auto& [term, freq] : term_freqs) {
        inverted_index_[term].emplace_back(id, freq);
    }
    
    // Store document length
    doc_lengths_[id] = static_cast<int>(tokens.size());
    total_docs_++;
    
    update_avg_doc_length();
}

void BM25Index::add_batch(const std::vector<std::string>& ids, const std::vector<std::string>& contents) {
    for (size_t i = 0; i < ids.size(); ++i) {
        // Don't update avg_doc_length on each add
        std::vector<std::string> tokens = tokenize(contents[i]);
        
        std::unordered_map<std::string, int> term_freqs;
        for (const auto& token : tokens) {
            term_freqs[token]++;
        }
        
        for (const auto& [term, freq] : term_freqs) {
            inverted_index_[term].emplace_back(ids[i], freq);
        }
        
        doc_lengths_[ids[i]] = static_cast<int>(tokens.size());
        total_docs_++;
    }
    
    update_avg_doc_length();
}

void BM25Index::update_avg_doc_length() {
    if (total_docs_ == 0) {
        avg_doc_length_ = 0.0;
        return;
    }
    
    double total_length = 0.0;
    for (const auto& [id, len] : doc_lengths_) {
        total_length += len;
    }
    avg_doc_length_ = total_length / total_docs_;
}

double BM25Index::idf(const std::string& term) {
    auto it = inverted_index_.find(term);
    if (it == inverted_index_.end()) {
        return 0.0;
    }
    
    double df = static_cast<double>(it->second.size());
    double N = static_cast<double>(total_docs_);
    
    // BM25 IDF formula
    return std::log((N - df + 0.5) / (df + 0.5) + 1.0);
}

std::vector<std::pair<std::string, double>> BM25Index::search(const std::string& query, int top_k) {
    std::vector<std::string> query_tokens = tokenize(query);
    
    if (query_tokens.empty() || total_docs_ == 0) {
        return {};
    }
    
    // Score accumulator for each document
    std::unordered_map<std::string, double> scores;
    
    for (const auto& term : query_tokens) {
        double term_idf = idf(term);
        if (term_idf <= 0) continue;
        
        auto it = inverted_index_.find(term);
        if (it == inverted_index_.end()) continue;
        
        for (const auto& [doc_id, tf] : it->second) {
            int doc_len = doc_lengths_[doc_id];
            
            // BM25 scoring formula
            double numerator = tf * (k1_ + 1.0);
            double denominator = tf + k1_ * (1.0 - b_ + b_ * doc_len / avg_doc_length_);
            double score = term_idf * (numerator / denominator);
            
            scores[doc_id] += score;
        }
    }
    
    // Use priority queue to get top-k
    using ScorePair = std::pair<double, std::string>;
    std::priority_queue<ScorePair, std::vector<ScorePair>, std::greater<ScorePair>> min_heap;
    
    for (const auto& [doc_id, score] : scores) {
        if (static_cast<int>(min_heap.size()) < top_k) {
            min_heap.emplace(score, doc_id);
        } else if (score > min_heap.top().first) {
            min_heap.pop();
            min_heap.emplace(score, doc_id);
        }
    }
    
    // Extract results in descending order
    std::vector<std::pair<std::string, double>> results;
    while (!min_heap.empty()) {
        auto [score, doc_id] = min_heap.top();
        min_heap.pop();
        results.emplace_back(doc_id, score);
    }
    
    // Reverse to get descending order
    std::reverse(results.begin(), results.end());
    
    return results;
}

void BM25Index::save(const std::string& path) {
    std::ofstream ofs(path, std::ios::binary);
    if (!ofs) {
        throw std::runtime_error("Failed to open BM25 index file for writing");
    }
    
    // Write parameters
    ofs.write(reinterpret_cast<const char*>(&k1_), sizeof(k1_));
    ofs.write(reinterpret_cast<const char*>(&b_), sizeof(b_));
    ofs.write(reinterpret_cast<const char*>(&avg_doc_length_), sizeof(avg_doc_length_));
    ofs.write(reinterpret_cast<const char*>(&total_docs_), sizeof(total_docs_));
    
    // Write doc lengths
    size_t doc_count = doc_lengths_.size();
    ofs.write(reinterpret_cast<const char*>(&doc_count), sizeof(doc_count));
    for (const auto& [id, len] : doc_lengths_) {
        size_t id_len = id.size();
        ofs.write(reinterpret_cast<const char*>(&id_len), sizeof(id_len));
        ofs.write(id.data(), id_len);
        ofs.write(reinterpret_cast<const char*>(&len), sizeof(len));
    }
    
    // Write inverted index
    size_t term_count = inverted_index_.size();
    ofs.write(reinterpret_cast<const char*>(&term_count), sizeof(term_count));
    for (const auto& [term, postings] : inverted_index_) {
        size_t term_len = term.size();
        ofs.write(reinterpret_cast<const char*>(&term_len), sizeof(term_len));
        ofs.write(term.data(), term_len);
        
        size_t posting_count = postings.size();
        ofs.write(reinterpret_cast<const char*>(&posting_count), sizeof(posting_count));
        for (const auto& [doc_id, freq] : postings) {
            size_t doc_id_len = doc_id.size();
            ofs.write(reinterpret_cast<const char*>(&doc_id_len), sizeof(doc_id_len));
            ofs.write(doc_id.data(), doc_id_len);
            ofs.write(reinterpret_cast<const char*>(&freq), sizeof(freq));
        }
    }
}

void BM25Index::load(const std::string& path) {
    std::ifstream ifs(path, std::ios::binary);
    if (!ifs) {
        throw std::runtime_error("Failed to open BM25 index file for reading");
    }
    
    // Read parameters
    ifs.read(reinterpret_cast<char*>(&k1_), sizeof(k1_));
    ifs.read(reinterpret_cast<char*>(&b_), sizeof(b_));
    ifs.read(reinterpret_cast<char*>(&avg_doc_length_), sizeof(avg_doc_length_));
    ifs.read(reinterpret_cast<char*>(&total_docs_), sizeof(total_docs_));
    
    // Read doc lengths
    doc_lengths_.clear();
    size_t doc_count;
    ifs.read(reinterpret_cast<char*>(&doc_count), sizeof(doc_count));
    for (size_t i = 0; i < doc_count; ++i) {
        size_t id_len;
        ifs.read(reinterpret_cast<char*>(&id_len), sizeof(id_len));
        std::string id(id_len, '\0');
        ifs.read(id.data(), id_len);
        int len;
        ifs.read(reinterpret_cast<char*>(&len), sizeof(len));
        doc_lengths_[id] = len;
    }
    
    // Read inverted index
    inverted_index_.clear();
    size_t term_count;
    ifs.read(reinterpret_cast<char*>(&term_count), sizeof(term_count));
    for (size_t i = 0; i < term_count; ++i) {
        size_t term_len;
        ifs.read(reinterpret_cast<char*>(&term_len), sizeof(term_len));
        std::string term(term_len, '\0');
        ifs.read(term.data(), term_len);
        
        size_t posting_count;
        ifs.read(reinterpret_cast<char*>(&posting_count), sizeof(posting_count));
        
        std::vector<std::pair<std::string, int>> postings;
        postings.reserve(posting_count);
        for (size_t j = 0; j < posting_count; ++j) {
            size_t doc_id_len;
            ifs.read(reinterpret_cast<char*>(&doc_id_len), sizeof(doc_id_len));
            std::string doc_id(doc_id_len, '\0');
            ifs.read(doc_id.data(), doc_id_len);
            int freq;
            ifs.read(reinterpret_cast<char*>(&freq), sizeof(freq));
            postings.emplace_back(doc_id, freq);
        }
        
        inverted_index_[term] = std::move(postings);
    }
}

