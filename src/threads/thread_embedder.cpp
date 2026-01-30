#include "thread_embedder.hpp"
#include <algorithm>
#include <iostream>
#include <sstream>

ThreadEmbedder::ThreadEmbedder(SQLiteStore& db, OpenAIEmbedder& embedder, int dimensions)
    : db_(db)
    , embedder_(embedder)
    , dimensions_(dimensions)
{
    thread_index_ = std::make_unique<FAISSIndex>(dimensions);
}

ThreadEmbedder::~ThreadEmbedder() = default;

bool ThreadEmbedder::is_available() const {
    return thread_index_ && thread_index_->is_available() && embedder_.is_available();
}

void ThreadEmbedder::build_thread_index() {
    std::cout << "Building thread index..." << std::endl;
    
    // Get all messages for threading
    auto messages = db_.get_all_messages_for_threading();
    if (messages.empty()) {
        std::cout << "No messages to process" << std::endl;
        return;
    }
    
    std::cout << "Processing " << messages.size() << " messages..." << std::endl;
    
    // Convert to ThreadMessage format
    std::vector<ThreadMessage> thread_messages;
    for (const auto& msg : messages) {
        ThreadMessage tm;
        tm.id = msg.id;
        tm.channel_id = msg.channel_id;
        tm.author_id = msg.author_id;
        tm.author_name = msg.author_name;
        tm.content = msg.content;
        tm.timestamp = msg.timestamp;
        tm.reply_to_id = msg.reply_to_id.value_or("");
        thread_messages.push_back(tm);
    }
    
    // Detect threads
    auto detected_threads = detector_.detect_threads(thread_messages);
    std::cout << "Detected " << detected_threads.size() << " threads" << std::endl;
    
    // Update message thread IDs in database
    std::vector<std::pair<std::string, std::string>> thread_mappings;
    for (const auto& thread : detected_threads) {
        for (const auto& msg_id : thread.message_ids) {
            thread_mappings.emplace_back(msg_id, thread.thread_id);
        }
    }
    db_.update_message_thread_ids(thread_mappings);
    
    // Store threads in database
    std::vector<Thread> db_threads;
    for (const auto& dt : detected_threads) {
        Thread t;
        t.thread_id = dt.thread_id;
        t.message_ids = dt.message_ids;
        t.channel_id = dt.channel_id;
        t.start_time = dt.start_time;
        t.end_time = dt.end_time;
        db_threads.push_back(t);
    }
    db_.insert_threads(db_threads);
    
    // Embed threads in batches (only if FAISS and embedder are available)
    if (!embedder_.is_available() || !thread_index_ || !thread_index_->is_available()) {
        std::cout << "Embeddings not available, thread detection complete without embeddings" << std::endl;
        return;
    }
    
    const int batch_size = 20;  // Smaller batches for threads (they're longer)
    int processed = 0;
    
    for (size_t i = 0; i < detected_threads.size(); i += batch_size) {
        size_t end = std::min(i + batch_size, detected_threads.size());
        
        std::vector<std::string> batch_ids;
        std::vector<std::string> batch_texts;
        
        for (size_t j = i; j < end; ++j) {
            const auto& thread = detected_threads[j];
            std::string thread_text = get_thread_text(thread.thread_id);
            
            if (!thread_text.empty()) {
                batch_ids.push_back(thread.thread_id);
                batch_texts.push_back(truncate_to_tokens(thread_text, MAX_THREAD_TOKENS));
            }
        }
        
        if (batch_texts.empty()) continue;
        
        try {
            auto embeddings = embedder_.embed_batch(batch_texts);
            
            for (size_t k = 0; k < batch_ids.size(); ++k) {
                thread_index_->add(batch_ids[k], embeddings[k]);
                db_.insert_thread_embedding(batch_ids[k], embeddings[k]);
            }
            
            processed += batch_ids.size();
            std::cout << "Embedded " << processed << "/" << detected_threads.size() << " threads" << std::endl;
            
        } catch (const std::exception& e) {
            std::cerr << "Error embedding thread batch: " << e.what() << std::endl;
        }
    }
    
    std::cout << "Thread index built with " << thread_index_->size() << " threads" << std::endl;
}

void ThreadEmbedder::add_thread(const DetectedThread& thread) {
    if (!embedder_.is_available()) return;
    
    std::string thread_text = get_thread_text(thread.thread_id);
    if (thread_text.empty()) return;
    
    try {
        auto embedding = embedder_.embed_single(truncate_to_tokens(thread_text, MAX_THREAD_TOKENS));
        thread_index_->add(thread.thread_id, embedding);
        db_.insert_thread_embedding(thread.thread_id, embedding);
    } catch (const std::exception& e) {
        std::cerr << "Error embedding thread: " << e.what() << std::endl;
    }
}

std::vector<std::pair<std::string, float>> ThreadEmbedder::search(const std::vector<float>& query, int top_k) {
    if (!thread_index_ || thread_index_->size() == 0) {
        return {};
    }
    return thread_index_->search(query, top_k);
}

std::vector<std::pair<std::string, float>> ThreadEmbedder::search(const std::string& query, int top_k) {
    if (!embedder_.is_available()) {
        return {};
    }
    
    try {
        auto query_embedding = embedder_.embed_single(query);
        return search(query_embedding, top_k);
    } catch (const std::exception& e) {
        std::cerr << "Error embedding query: " << e.what() << std::endl;
        return {};
    }
}

std::string ThreadEmbedder::get_thread_text(const std::string& thread_id) {
    auto messages = db_.get_messages_by_thread(thread_id);
    return format_thread_content(messages);
}

std::string ThreadEmbedder::format_thread_content(const std::vector<Message>& messages) {
    if (messages.empty()) return "";
    
    std::ostringstream oss;
    
    // Limit to MAX_MESSAGES_PER_THREAD
    size_t limit = std::min(messages.size(), static_cast<size_t>(MAX_MESSAGES_PER_THREAD));
    
    for (size_t i = 0; i < limit; ++i) {
        const auto& msg = messages[i];
        oss << msg.author_name << ": " << msg.content << "\n";
    }
    
    return oss.str();
}

std::string ThreadEmbedder::truncate_to_tokens(const std::string& text, int max_tokens) {
    // Rough approximation: 1 token ≈ 4 characters for English text
    const int chars_per_token = 4;
    int max_chars = max_tokens * chars_per_token;
    
    if (static_cast<int>(text.size()) <= max_chars) {
        return text;
    }
    
    // Truncate and add ellipsis
    return text.substr(0, max_chars - 3) + "...";
}

void ThreadEmbedder::save(const std::string& path) {
    if (thread_index_ && thread_index_->is_available() && thread_index_->size() > 0) {
        thread_index_->save(path);
    }
}

void ThreadEmbedder::load(const std::string& path) {
    if (thread_index_ && thread_index_->is_available()) {
        try {
            thread_index_->load(path);
        } catch (...) {
            // Ignore load failures - start with empty index
        }
    }
}

