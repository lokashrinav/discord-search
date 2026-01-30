#pragma once

#include <string>
#include <vector>
#include <optional>
#include <cstdint>
#include <sqlite3.h>

struct Message {
    std::string id;
    std::string content;
    std::string author_id;
    std::string author_name;
    std::string channel_id;
    std::string server_id;
    int64_t timestamp;
    std::optional<std::string> reply_to_id;
    std::optional<std::string> thread_id;
    int reaction_count = 0;
    bool is_pinned = false;
};

struct Thread {
    std::string thread_id;
    std::vector<std::string> message_ids;
    int64_t start_time;
    int64_t end_time;
    std::string channel_id;
};

class SQLiteStore {
public:
    explicit SQLiteStore(const std::string& db_path);
    ~SQLiteStore();
    
    // Disable copy
    SQLiteStore(const SQLiteStore&) = delete;
    SQLiteStore& operator=(const SQLiteStore&) = delete;
    
    // Message CRUD
    void insert_message(const Message& msg);
    void insert_messages(const std::vector<Message>& messages);
    std::optional<Message> get_message(const std::string& id);
    std::vector<Message> get_messages_by_ids(const std::vector<std::string>& ids);
    std::vector<Message> get_messages_by_channel(const std::string& channel_id, int limit = 100, const std::string& before = "");
    std::vector<Message> get_messages_by_author(const std::string& author_id, int limit = 100);
    std::vector<Message> get_messages_by_time_range(int64_t start_time, int64_t end_time, int limit = 100);
    
    // Embedding storage
    void insert_embedding(const std::string& message_id, const std::vector<float>& vector);
    void insert_embeddings(const std::vector<std::pair<std::string, std::vector<float>>>& embeddings);
    std::optional<std::vector<float>> get_embedding(const std::string& message_id);
    
    // Stats
    int64_t get_message_count();
    int64_t get_embedding_count();
    
    // Author lookup (for query understanding)
    std::vector<std::pair<std::string, std::string>> get_all_authors(); // id -> name
    std::optional<std::string> find_author_id_by_name(const std::string& name);
    
    // Thread operations
    void update_message_thread_id(const std::string& message_id, const std::string& thread_id);
    void update_message_thread_ids(const std::vector<std::pair<std::string, std::string>>& mappings);
    void insert_thread(const Thread& thread);
    void insert_threads(const std::vector<Thread>& threads);
    std::optional<Thread> get_thread(const std::string& thread_id);
    std::vector<Message> get_messages_by_thread(const std::string& thread_id);
    std::optional<std::string> get_message_thread_id(const std::string& message_id);
    std::vector<Message> get_all_messages_for_threading();
    int64_t get_thread_count();
    
    // Thread embeddings
    void insert_thread_embedding(const std::string& thread_id, const std::vector<float>& vector);
    std::optional<std::vector<float>> get_thread_embedding(const std::string& thread_id);
    
    // Channel sync info
    std::optional<std::string> get_latest_message_id(const std::string& channel_id);
    std::optional<std::string> get_oldest_message_id(const std::string& channel_id);
    int64_t get_channel_message_count(const std::string& channel_id);

private:
    sqlite3* db_ = nullptr;
    
    void execute(const std::string& sql);
    void init_schema();
};

