#pragma once

#include <string>
#include <vector>
#include <memory>

#include "thread_detector.hpp"
#include "db/sqlite_store.hpp"
#include "embeddings/openai_client.hpp"
#include "search/faiss_index.hpp"

class ThreadEmbedder {
public:
    static constexpr int MAX_THREAD_TOKENS = 8000;  // Leave room for OpenAI's limit
    static constexpr int MAX_MESSAGES_PER_THREAD = 50;  // Reasonable context limit
    
    ThreadEmbedder(SQLiteStore& db, OpenAIEmbedder& embedder, int dimensions = 1536);
    ~ThreadEmbedder();
    
    // Process all messages and build thread index
    void build_thread_index();
    
    // Add a single thread to the index
    void add_thread(const DetectedThread& thread);
    
    // Search for similar threads
    std::vector<std::pair<std::string, float>> search(const std::vector<float>& query, int top_k);
    
    // Search by text query
    std::vector<std::pair<std::string, float>> search(const std::string& query, int top_k);
    
    // Get thread content as formatted text
    std::string get_thread_text(const std::string& thread_id);
    
    // Persistence
    void save(const std::string& path);
    void load(const std::string& path);
    
    // Stats
    size_t size() const { return thread_index_ ? thread_index_->size() : 0; }
    bool is_available() const;

private:
    SQLiteStore& db_;
    OpenAIEmbedder& embedder_;
    std::unique_ptr<FAISSIndex> thread_index_;
    ThreadDetector detector_;
    int dimensions_;
    
    // Format thread messages as single text block
    std::string format_thread_content(const std::vector<Message>& messages);
    
    // Truncate text to approximate token limit
    std::string truncate_to_tokens(const std::string& text, int max_tokens);
};

