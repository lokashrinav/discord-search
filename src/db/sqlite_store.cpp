#include "sqlite_store.hpp"
#include <stdexcept>
#include <cstring>

SQLiteStore::SQLiteStore(const std::string& db_path) {
    int rc = sqlite3_open(db_path.c_str(), &db_);
    if (rc != SQLITE_OK) {
        std::string error = sqlite3_errmsg(db_);
        sqlite3_close(db_);
        throw std::runtime_error("Failed to open database: " + error);
    }
    
    // Enable WAL mode for better concurrency
    execute("PRAGMA journal_mode=WAL;");
    execute("PRAGMA synchronous=NORMAL;");
    
    init_schema();
}

SQLiteStore::~SQLiteStore() {
    if (db_) {
        sqlite3_close(db_);
    }
}

void SQLiteStore::execute(const std::string& sql) {
    char* error_msg = nullptr;
    int rc = sqlite3_exec(db_, sql.c_str(), nullptr, nullptr, &error_msg);
    if (rc != SQLITE_OK) {
        std::string error = error_msg ? error_msg : "Unknown error";
        sqlite3_free(error_msg);
        throw std::runtime_error("SQL error: " + error);
    }
}

void SQLiteStore::init_schema() {
    const char* schema = R"(
        CREATE TABLE IF NOT EXISTS messages (
            id TEXT PRIMARY KEY,
            content TEXT NOT NULL,
            author_id TEXT NOT NULL,
            author_name TEXT NOT NULL,
            channel_id TEXT NOT NULL,
            server_id TEXT NOT NULL,
            timestamp INTEGER NOT NULL,
            reply_to_id TEXT,
            thread_id TEXT,
            reaction_count INTEGER DEFAULT 0,
            is_pinned INTEGER DEFAULT 0
        );

        CREATE TABLE IF NOT EXISTS embeddings (
            message_id TEXT PRIMARY KEY REFERENCES messages(id),
            vector BLOB NOT NULL
        );

        CREATE TABLE IF NOT EXISTS threads (
            thread_id TEXT PRIMARY KEY,
            message_ids TEXT NOT NULL,
            channel_id TEXT,
            start_time INTEGER NOT NULL,
            end_time INTEGER NOT NULL
        );

        CREATE TABLE IF NOT EXISTS thread_embeddings (
            thread_id TEXT PRIMARY KEY REFERENCES threads(thread_id),
            vector BLOB NOT NULL
        );

        CREATE INDEX IF NOT EXISTS idx_messages_channel ON messages(channel_id);
        CREATE INDEX IF NOT EXISTS idx_messages_author ON messages(author_id);
        CREATE INDEX IF NOT EXISTS idx_messages_timestamp ON messages(timestamp);
        CREATE INDEX IF NOT EXISTS idx_messages_author_name ON messages(author_name);
        CREATE INDEX IF NOT EXISTS idx_messages_thread ON messages(thread_id);
    )";
    
    execute(schema);
    
    // Add thread_id column if it doesn't exist (migration for existing databases)
    try {
        execute("ALTER TABLE messages ADD COLUMN thread_id TEXT;");
    } catch (...) {
        // Column already exists, ignore
    }
    
    try {
        execute("ALTER TABLE threads ADD COLUMN channel_id TEXT;");
    } catch (...) {
        // Column already exists, ignore
    }
}

void SQLiteStore::insert_message(const Message& msg) {
    const char* sql = R"(
        INSERT OR REPLACE INTO messages 
        (id, content, author_id, author_name, channel_id, server_id, timestamp, reply_to_id, reaction_count, is_pinned)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
    )";
    
    sqlite3_stmt* stmt;
    if (sqlite3_prepare_v2(db_, sql, -1, &stmt, nullptr) != SQLITE_OK) {
        throw std::runtime_error("Failed to prepare insert statement");
    }
    
    sqlite3_bind_text(stmt, 1, msg.id.c_str(), -1, SQLITE_TRANSIENT);
    sqlite3_bind_text(stmt, 2, msg.content.c_str(), -1, SQLITE_TRANSIENT);
    sqlite3_bind_text(stmt, 3, msg.author_id.c_str(), -1, SQLITE_TRANSIENT);
    sqlite3_bind_text(stmt, 4, msg.author_name.c_str(), -1, SQLITE_TRANSIENT);
    sqlite3_bind_text(stmt, 5, msg.channel_id.c_str(), -1, SQLITE_TRANSIENT);
    sqlite3_bind_text(stmt, 6, msg.server_id.c_str(), -1, SQLITE_TRANSIENT);
    sqlite3_bind_int64(stmt, 7, msg.timestamp);
    
    if (msg.reply_to_id) {
        sqlite3_bind_text(stmt, 8, msg.reply_to_id->c_str(), -1, SQLITE_TRANSIENT);
    } else {
        sqlite3_bind_null(stmt, 8);
    }
    
    sqlite3_bind_int(stmt, 9, msg.reaction_count);
    sqlite3_bind_int(stmt, 10, msg.is_pinned ? 1 : 0);
    
    int rc = sqlite3_step(stmt);
    sqlite3_finalize(stmt);
    
    if (rc != SQLITE_DONE) {
        throw std::runtime_error("Failed to insert message: " + std::string(sqlite3_errmsg(db_)));
    }
}

void SQLiteStore::insert_messages(const std::vector<Message>& messages) {
    execute("BEGIN TRANSACTION;");
    try {
        for (const auto& msg : messages) {
            insert_message(msg);
        }
        execute("COMMIT;");
    } catch (...) {
        execute("ROLLBACK;");
        throw;
    }
}

std::optional<Message> SQLiteStore::get_message(const std::string& id) {
    const char* sql = R"(
        SELECT id, content, author_id, author_name, channel_id, server_id, 
               timestamp, reply_to_id, reaction_count, is_pinned
        FROM messages WHERE id = ?
    )";
    
    sqlite3_stmt* stmt;
    if (sqlite3_prepare_v2(db_, sql, -1, &stmt, nullptr) != SQLITE_OK) {
        throw std::runtime_error("Failed to prepare select statement");
    }
    
    sqlite3_bind_text(stmt, 1, id.c_str(), -1, SQLITE_TRANSIENT);
    
    std::optional<Message> result;
    if (sqlite3_step(stmt) == SQLITE_ROW) {
        Message msg;
        msg.id = reinterpret_cast<const char*>(sqlite3_column_text(stmt, 0));
        msg.content = reinterpret_cast<const char*>(sqlite3_column_text(stmt, 1));
        msg.author_id = reinterpret_cast<const char*>(sqlite3_column_text(stmt, 2));
        msg.author_name = reinterpret_cast<const char*>(sqlite3_column_text(stmt, 3));
        msg.channel_id = reinterpret_cast<const char*>(sqlite3_column_text(stmt, 4));
        msg.server_id = reinterpret_cast<const char*>(sqlite3_column_text(stmt, 5));
        msg.timestamp = sqlite3_column_int64(stmt, 6);
        
        const char* reply_to = reinterpret_cast<const char*>(sqlite3_column_text(stmt, 7));
        if (reply_to) {
            msg.reply_to_id = std::string(reply_to);
        }
        
        msg.reaction_count = sqlite3_column_int(stmt, 8);
        msg.is_pinned = sqlite3_column_int(stmt, 9) != 0;
        
        result = msg;
    }
    
    sqlite3_finalize(stmt);
    return result;
}

std::vector<Message> SQLiteStore::get_messages_by_ids(const std::vector<std::string>& ids) {
    std::vector<Message> results;
    if (ids.empty()) return results;
    
    // Build query with placeholders
    std::string sql = R"(
        SELECT id, content, author_id, author_name, channel_id, server_id, 
               timestamp, reply_to_id, reaction_count, is_pinned
        FROM messages WHERE id IN (
    )";
    
    for (size_t i = 0; i < ids.size(); ++i) {
        if (i > 0) sql += ",";
        sql += "?";
    }
    sql += ")";
    
    sqlite3_stmt* stmt;
    if (sqlite3_prepare_v2(db_, sql.c_str(), -1, &stmt, nullptr) != SQLITE_OK) {
        throw std::runtime_error("Failed to prepare select statement");
    }
    
    for (size_t i = 0; i < ids.size(); ++i) {
        sqlite3_bind_text(stmt, static_cast<int>(i + 1), ids[i].c_str(), -1, SQLITE_TRANSIENT);
    }
    
    while (sqlite3_step(stmt) == SQLITE_ROW) {
        Message msg;
        msg.id = reinterpret_cast<const char*>(sqlite3_column_text(stmt, 0));
        msg.content = reinterpret_cast<const char*>(sqlite3_column_text(stmt, 1));
        msg.author_id = reinterpret_cast<const char*>(sqlite3_column_text(stmt, 2));
        msg.author_name = reinterpret_cast<const char*>(sqlite3_column_text(stmt, 3));
        msg.channel_id = reinterpret_cast<const char*>(sqlite3_column_text(stmt, 4));
        msg.server_id = reinterpret_cast<const char*>(sqlite3_column_text(stmt, 5));
        msg.timestamp = sqlite3_column_int64(stmt, 6);
        
        const char* reply_to = reinterpret_cast<const char*>(sqlite3_column_text(stmt, 7));
        if (reply_to) {
            msg.reply_to_id = std::string(reply_to);
        }
        
        msg.reaction_count = sqlite3_column_int(stmt, 8);
        msg.is_pinned = sqlite3_column_int(stmt, 9) != 0;
        
        results.push_back(msg);
    }
    
    sqlite3_finalize(stmt);
    return results;
}

std::vector<Message> SQLiteStore::get_messages_by_channel(const std::string& channel_id, int limit, const std::string& before) {
    std::string sql = R"(
        SELECT id, content, author_id, author_name, channel_id, server_id, 
               timestamp, reply_to_id, reaction_count, is_pinned
        FROM messages WHERE channel_id = ?
    )";
    
    if (!before.empty()) {
        sql += " AND id < ?";
    }
    sql += " ORDER BY timestamp DESC LIMIT ?";
    
    sqlite3_stmt* stmt;
    if (sqlite3_prepare_v2(db_, sql.c_str(), -1, &stmt, nullptr) != SQLITE_OK) {
        throw std::runtime_error("Failed to prepare select statement");
    }
    
    int param = 1;
    sqlite3_bind_text(stmt, param++, channel_id.c_str(), -1, SQLITE_TRANSIENT);
    if (!before.empty()) {
        sqlite3_bind_text(stmt, param++, before.c_str(), -1, SQLITE_TRANSIENT);
    }
    sqlite3_bind_int(stmt, param, limit);
    
    std::vector<Message> results;
    while (sqlite3_step(stmt) == SQLITE_ROW) {
        Message msg;
        msg.id = reinterpret_cast<const char*>(sqlite3_column_text(stmt, 0));
        msg.content = reinterpret_cast<const char*>(sqlite3_column_text(stmt, 1));
        msg.author_id = reinterpret_cast<const char*>(sqlite3_column_text(stmt, 2));
        msg.author_name = reinterpret_cast<const char*>(sqlite3_column_text(stmt, 3));
        msg.channel_id = reinterpret_cast<const char*>(sqlite3_column_text(stmt, 4));
        msg.server_id = reinterpret_cast<const char*>(sqlite3_column_text(stmt, 5));
        msg.timestamp = sqlite3_column_int64(stmt, 6);
        
        const char* reply_to = reinterpret_cast<const char*>(sqlite3_column_text(stmt, 7));
        if (reply_to) {
            msg.reply_to_id = std::string(reply_to);
        }
        
        msg.reaction_count = sqlite3_column_int(stmt, 8);
        msg.is_pinned = sqlite3_column_int(stmt, 9) != 0;
        
        results.push_back(msg);
    }
    
    sqlite3_finalize(stmt);
    return results;
}

std::vector<Message> SQLiteStore::get_messages_by_author(const std::string& author_id, int limit) {
    const char* sql = R"(
        SELECT id, content, author_id, author_name, channel_id, server_id, 
               timestamp, reply_to_id, reaction_count, is_pinned
        FROM messages WHERE author_id = ?
        ORDER BY timestamp DESC LIMIT ?
    )";
    
    sqlite3_stmt* stmt;
    if (sqlite3_prepare_v2(db_, sql, -1, &stmt, nullptr) != SQLITE_OK) {
        throw std::runtime_error("Failed to prepare select statement");
    }
    
    sqlite3_bind_text(stmt, 1, author_id.c_str(), -1, SQLITE_TRANSIENT);
    sqlite3_bind_int(stmt, 2, limit);
    
    std::vector<Message> results;
    while (sqlite3_step(stmt) == SQLITE_ROW) {
        Message msg;
        msg.id = reinterpret_cast<const char*>(sqlite3_column_text(stmt, 0));
        msg.content = reinterpret_cast<const char*>(sqlite3_column_text(stmt, 1));
        msg.author_id = reinterpret_cast<const char*>(sqlite3_column_text(stmt, 2));
        msg.author_name = reinterpret_cast<const char*>(sqlite3_column_text(stmt, 3));
        msg.channel_id = reinterpret_cast<const char*>(sqlite3_column_text(stmt, 4));
        msg.server_id = reinterpret_cast<const char*>(sqlite3_column_text(stmt, 5));
        msg.timestamp = sqlite3_column_int64(stmt, 6);
        
        const char* reply_to = reinterpret_cast<const char*>(sqlite3_column_text(stmt, 7));
        if (reply_to) {
            msg.reply_to_id = std::string(reply_to);
        }
        
        msg.reaction_count = sqlite3_column_int(stmt, 8);
        msg.is_pinned = sqlite3_column_int(stmt, 9) != 0;
        
        results.push_back(msg);
    }
    
    sqlite3_finalize(stmt);
    return results;
}

std::vector<Message> SQLiteStore::get_messages_by_time_range(int64_t start_time, int64_t end_time, int limit) {
    const char* sql = R"(
        SELECT id, content, author_id, author_name, channel_id, server_id, 
               timestamp, reply_to_id, reaction_count, is_pinned
        FROM messages WHERE timestamp >= ? AND timestamp <= ?
        ORDER BY timestamp DESC LIMIT ?
    )";
    
    sqlite3_stmt* stmt;
    if (sqlite3_prepare_v2(db_, sql, -1, &stmt, nullptr) != SQLITE_OK) {
        throw std::runtime_error("Failed to prepare select statement");
    }
    
    sqlite3_bind_int64(stmt, 1, start_time);
    sqlite3_bind_int64(stmt, 2, end_time);
    sqlite3_bind_int(stmt, 3, limit);
    
    std::vector<Message> results;
    while (sqlite3_step(stmt) == SQLITE_ROW) {
        Message msg;
        msg.id = reinterpret_cast<const char*>(sqlite3_column_text(stmt, 0));
        msg.content = reinterpret_cast<const char*>(sqlite3_column_text(stmt, 1));
        msg.author_id = reinterpret_cast<const char*>(sqlite3_column_text(stmt, 2));
        msg.author_name = reinterpret_cast<const char*>(sqlite3_column_text(stmt, 3));
        msg.channel_id = reinterpret_cast<const char*>(sqlite3_column_text(stmt, 4));
        msg.server_id = reinterpret_cast<const char*>(sqlite3_column_text(stmt, 5));
        msg.timestamp = sqlite3_column_int64(stmt, 6);
        
        const char* reply_to = reinterpret_cast<const char*>(sqlite3_column_text(stmt, 7));
        if (reply_to) {
            msg.reply_to_id = std::string(reply_to);
        }
        
        msg.reaction_count = sqlite3_column_int(stmt, 8);
        msg.is_pinned = sqlite3_column_int(stmt, 9) != 0;
        
        results.push_back(msg);
    }
    
    sqlite3_finalize(stmt);
    return results;
}

void SQLiteStore::insert_embedding(const std::string& message_id, const std::vector<float>& vector) {
    const char* sql = R"(
        INSERT OR REPLACE INTO embeddings (message_id, vector) VALUES (?, ?)
    )";
    
    sqlite3_stmt* stmt;
    if (sqlite3_prepare_v2(db_, sql, -1, &stmt, nullptr) != SQLITE_OK) {
        throw std::runtime_error("Failed to prepare insert statement");
    }
    
    sqlite3_bind_text(stmt, 1, message_id.c_str(), -1, SQLITE_TRANSIENT);
    sqlite3_bind_blob(stmt, 2, vector.data(), static_cast<int>(vector.size() * sizeof(float)), SQLITE_TRANSIENT);
    
    int rc = sqlite3_step(stmt);
    sqlite3_finalize(stmt);
    
    if (rc != SQLITE_DONE) {
        throw std::runtime_error("Failed to insert embedding");
    }
}

void SQLiteStore::insert_embeddings(const std::vector<std::pair<std::string, std::vector<float>>>& embeddings) {
    execute("BEGIN TRANSACTION;");
    try {
        for (const auto& [id, vec] : embeddings) {
            insert_embedding(id, vec);
        }
        execute("COMMIT;");
    } catch (...) {
        execute("ROLLBACK;");
        throw;
    }
}

std::optional<std::vector<float>> SQLiteStore::get_embedding(const std::string& message_id) {
    const char* sql = "SELECT vector FROM embeddings WHERE message_id = ?";
    
    sqlite3_stmt* stmt;
    if (sqlite3_prepare_v2(db_, sql, -1, &stmt, nullptr) != SQLITE_OK) {
        throw std::runtime_error("Failed to prepare select statement");
    }
    
    sqlite3_bind_text(stmt, 1, message_id.c_str(), -1, SQLITE_TRANSIENT);
    
    std::optional<std::vector<float>> result;
    if (sqlite3_step(stmt) == SQLITE_ROW) {
        const void* blob = sqlite3_column_blob(stmt, 0);
        int size = sqlite3_column_bytes(stmt, 0);
        int num_floats = size / sizeof(float);
        
        std::vector<float> vec(num_floats);
        std::memcpy(vec.data(), blob, size);
        result = vec;
    }
    
    sqlite3_finalize(stmt);
    return result;
}

int64_t SQLiteStore::get_message_count() {
    const char* sql = "SELECT COUNT(*) FROM messages";
    
    sqlite3_stmt* stmt;
    if (sqlite3_prepare_v2(db_, sql, -1, &stmt, nullptr) != SQLITE_OK) {
        throw std::runtime_error("Failed to prepare count statement");
    }
    
    int64_t count = 0;
    if (sqlite3_step(stmt) == SQLITE_ROW) {
        count = sqlite3_column_int64(stmt, 0);
    }
    
    sqlite3_finalize(stmt);
    return count;
}

int64_t SQLiteStore::get_embedding_count() {
    const char* sql = "SELECT COUNT(*) FROM embeddings";
    
    sqlite3_stmt* stmt;
    if (sqlite3_prepare_v2(db_, sql, -1, &stmt, nullptr) != SQLITE_OK) {
        throw std::runtime_error("Failed to prepare count statement");
    }
    
    int64_t count = 0;
    if (sqlite3_step(stmt) == SQLITE_ROW) {
        count = sqlite3_column_int64(stmt, 0);
    }
    
    sqlite3_finalize(stmt);
    return count;
}

std::vector<std::pair<std::string, std::string>> SQLiteStore::get_all_authors() {
    const char* sql = "SELECT DISTINCT author_id, author_name FROM messages";
    
    sqlite3_stmt* stmt;
    if (sqlite3_prepare_v2(db_, sql, -1, &stmt, nullptr) != SQLITE_OK) {
        throw std::runtime_error("Failed to prepare select statement");
    }
    
    std::vector<std::pair<std::string, std::string>> results;
    while (sqlite3_step(stmt) == SQLITE_ROW) {
        std::string id = reinterpret_cast<const char*>(sqlite3_column_text(stmt, 0));
        std::string name = reinterpret_cast<const char*>(sqlite3_column_text(stmt, 1));
        results.emplace_back(id, name);
    }
    
    sqlite3_finalize(stmt);
    return results;
}

std::optional<std::string> SQLiteStore::find_author_id_by_name(const std::string& name) {
    // Case-insensitive search
    const char* sql = "SELECT author_id FROM messages WHERE LOWER(author_name) = LOWER(?) LIMIT 1";
    
    sqlite3_stmt* stmt;
    if (sqlite3_prepare_v2(db_, sql, -1, &stmt, nullptr) != SQLITE_OK) {
        throw std::runtime_error("Failed to prepare select statement");
    }
    
    sqlite3_bind_text(stmt, 1, name.c_str(), -1, SQLITE_TRANSIENT);
    
    std::optional<std::string> result;
    if (sqlite3_step(stmt) == SQLITE_ROW) {
        result = reinterpret_cast<const char*>(sqlite3_column_text(stmt, 0));
    }
    
    sqlite3_finalize(stmt);
    return result;
}

// Thread operations

void SQLiteStore::update_message_thread_id(const std::string& message_id, const std::string& thread_id) {
    const char* sql = "UPDATE messages SET thread_id = ? WHERE id = ?";
    
    sqlite3_stmt* stmt;
    if (sqlite3_prepare_v2(db_, sql, -1, &stmt, nullptr) != SQLITE_OK) {
        throw std::runtime_error("Failed to prepare update statement");
    }
    
    sqlite3_bind_text(stmt, 1, thread_id.c_str(), -1, SQLITE_TRANSIENT);
    sqlite3_bind_text(stmt, 2, message_id.c_str(), -1, SQLITE_TRANSIENT);
    
    sqlite3_step(stmt);
    sqlite3_finalize(stmt);
}

void SQLiteStore::update_message_thread_ids(const std::vector<std::pair<std::string, std::string>>& mappings) {
    execute("BEGIN TRANSACTION;");
    try {
        for (const auto& [message_id, thread_id] : mappings) {
            update_message_thread_id(message_id, thread_id);
        }
        execute("COMMIT;");
    } catch (...) {
        execute("ROLLBACK;");
        throw;
    }
}

void SQLiteStore::insert_thread(const Thread& thread) {
    const char* sql = R"(
        INSERT OR REPLACE INTO threads (thread_id, message_ids, channel_id, start_time, end_time)
        VALUES (?, ?, ?, ?, ?)
    )";
    
    sqlite3_stmt* stmt;
    if (sqlite3_prepare_v2(db_, sql, -1, &stmt, nullptr) != SQLITE_OK) {
        throw std::runtime_error("Failed to prepare insert statement");
    }
    
    // Serialize message_ids as comma-separated string
    std::string message_ids_str;
    for (size_t i = 0; i < thread.message_ids.size(); ++i) {
        if (i > 0) message_ids_str += ",";
        message_ids_str += thread.message_ids[i];
    }
    
    sqlite3_bind_text(stmt, 1, thread.thread_id.c_str(), -1, SQLITE_TRANSIENT);
    sqlite3_bind_text(stmt, 2, message_ids_str.c_str(), -1, SQLITE_TRANSIENT);
    sqlite3_bind_text(stmt, 3, thread.channel_id.c_str(), -1, SQLITE_TRANSIENT);
    sqlite3_bind_int64(stmt, 4, thread.start_time);
    sqlite3_bind_int64(stmt, 5, thread.end_time);
    
    int rc = sqlite3_step(stmt);
    sqlite3_finalize(stmt);
    
    if (rc != SQLITE_DONE) {
        throw std::runtime_error("Failed to insert thread");
    }
}

void SQLiteStore::insert_threads(const std::vector<Thread>& threads) {
    execute("BEGIN TRANSACTION;");
    try {
        for (const auto& thread : threads) {
            insert_thread(thread);
        }
        execute("COMMIT;");
    } catch (...) {
        execute("ROLLBACK;");
        throw;
    }
}

std::optional<Thread> SQLiteStore::get_thread(const std::string& thread_id) {
    const char* sql = "SELECT thread_id, message_ids, channel_id, start_time, end_time FROM threads WHERE thread_id = ?";
    
    sqlite3_stmt* stmt;
    if (sqlite3_prepare_v2(db_, sql, -1, &stmt, nullptr) != SQLITE_OK) {
        throw std::runtime_error("Failed to prepare select statement");
    }
    
    sqlite3_bind_text(stmt, 1, thread_id.c_str(), -1, SQLITE_TRANSIENT);
    
    std::optional<Thread> result;
    if (sqlite3_step(stmt) == SQLITE_ROW) {
        Thread thread;
        thread.thread_id = reinterpret_cast<const char*>(sqlite3_column_text(stmt, 0));
        
        // Parse message_ids from comma-separated string
        std::string message_ids_str = reinterpret_cast<const char*>(sqlite3_column_text(stmt, 1));
        std::string current;
        for (char c : message_ids_str) {
            if (c == ',') {
                if (!current.empty()) {
                    thread.message_ids.push_back(current);
                    current.clear();
                }
            } else {
                current += c;
            }
        }
        if (!current.empty()) {
            thread.message_ids.push_back(current);
        }
        
        const char* channel = reinterpret_cast<const char*>(sqlite3_column_text(stmt, 2));
        if (channel) {
            thread.channel_id = channel;
        }
        
        thread.start_time = sqlite3_column_int64(stmt, 3);
        thread.end_time = sqlite3_column_int64(stmt, 4);
        
        result = thread;
    }
    
    sqlite3_finalize(stmt);
    return result;
}

std::vector<Message> SQLiteStore::get_messages_by_thread(const std::string& thread_id) {
    const char* sql = R"(
        SELECT id, content, author_id, author_name, channel_id, server_id, 
               timestamp, reply_to_id, thread_id, reaction_count, is_pinned
        FROM messages WHERE thread_id = ?
        ORDER BY timestamp ASC
    )";
    
    sqlite3_stmt* stmt;
    if (sqlite3_prepare_v2(db_, sql, -1, &stmt, nullptr) != SQLITE_OK) {
        throw std::runtime_error("Failed to prepare select statement");
    }
    
    sqlite3_bind_text(stmt, 1, thread_id.c_str(), -1, SQLITE_TRANSIENT);
    
    std::vector<Message> results;
    while (sqlite3_step(stmt) == SQLITE_ROW) {
        Message msg;
        msg.id = reinterpret_cast<const char*>(sqlite3_column_text(stmt, 0));
        msg.content = reinterpret_cast<const char*>(sqlite3_column_text(stmt, 1));
        msg.author_id = reinterpret_cast<const char*>(sqlite3_column_text(stmt, 2));
        msg.author_name = reinterpret_cast<const char*>(sqlite3_column_text(stmt, 3));
        msg.channel_id = reinterpret_cast<const char*>(sqlite3_column_text(stmt, 4));
        msg.server_id = reinterpret_cast<const char*>(sqlite3_column_text(stmt, 5));
        msg.timestamp = sqlite3_column_int64(stmt, 6);
        
        const char* reply_to = reinterpret_cast<const char*>(sqlite3_column_text(stmt, 7));
        if (reply_to) {
            msg.reply_to_id = std::string(reply_to);
        }
        
        const char* tid = reinterpret_cast<const char*>(sqlite3_column_text(stmt, 8));
        if (tid) {
            msg.thread_id = std::string(tid);
        }
        
        msg.reaction_count = sqlite3_column_int(stmt, 9);
        msg.is_pinned = sqlite3_column_int(stmt, 10) != 0;
        
        results.push_back(msg);
    }
    
    sqlite3_finalize(stmt);
    return results;
}

std::optional<std::string> SQLiteStore::get_message_thread_id(const std::string& message_id) {
    const char* sql = "SELECT thread_id FROM messages WHERE id = ?";
    
    sqlite3_stmt* stmt;
    if (sqlite3_prepare_v2(db_, sql, -1, &stmt, nullptr) != SQLITE_OK) {
        throw std::runtime_error("Failed to prepare select statement");
    }
    
    sqlite3_bind_text(stmt, 1, message_id.c_str(), -1, SQLITE_TRANSIENT);
    
    std::optional<std::string> result;
    if (sqlite3_step(stmt) == SQLITE_ROW) {
        const char* tid = reinterpret_cast<const char*>(sqlite3_column_text(stmt, 0));
        if (tid) {
            result = std::string(tid);
        }
    }
    
    sqlite3_finalize(stmt);
    return result;
}

std::vector<Message> SQLiteStore::get_all_messages_for_threading() {
    const char* sql = R"(
        SELECT id, content, author_id, author_name, channel_id, server_id, 
               timestamp, reply_to_id, thread_id, reaction_count, is_pinned
        FROM messages
        ORDER BY timestamp ASC
    )";
    
    sqlite3_stmt* stmt;
    if (sqlite3_prepare_v2(db_, sql, -1, &stmt, nullptr) != SQLITE_OK) {
        throw std::runtime_error("Failed to prepare select statement");
    }
    
    std::vector<Message> results;
    while (sqlite3_step(stmt) == SQLITE_ROW) {
        Message msg;
        msg.id = reinterpret_cast<const char*>(sqlite3_column_text(stmt, 0));
        msg.content = reinterpret_cast<const char*>(sqlite3_column_text(stmt, 1));
        msg.author_id = reinterpret_cast<const char*>(sqlite3_column_text(stmt, 2));
        msg.author_name = reinterpret_cast<const char*>(sqlite3_column_text(stmt, 3));
        msg.channel_id = reinterpret_cast<const char*>(sqlite3_column_text(stmt, 4));
        msg.server_id = reinterpret_cast<const char*>(sqlite3_column_text(stmt, 5));
        msg.timestamp = sqlite3_column_int64(stmt, 6);
        
        const char* reply_to = reinterpret_cast<const char*>(sqlite3_column_text(stmt, 7));
        if (reply_to) {
            msg.reply_to_id = std::string(reply_to);
        }
        
        const char* tid = reinterpret_cast<const char*>(sqlite3_column_text(stmt, 8));
        if (tid) {
            msg.thread_id = std::string(tid);
        }
        
        msg.reaction_count = sqlite3_column_int(stmt, 9);
        msg.is_pinned = sqlite3_column_int(stmt, 10) != 0;
        
        results.push_back(msg);
    }
    
    sqlite3_finalize(stmt);
    return results;
}

int64_t SQLiteStore::get_thread_count() {
    const char* sql = "SELECT COUNT(*) FROM threads";
    
    sqlite3_stmt* stmt;
    if (sqlite3_prepare_v2(db_, sql, -1, &stmt, nullptr) != SQLITE_OK) {
        throw std::runtime_error("Failed to prepare count statement");
    }
    
    int64_t count = 0;
    if (sqlite3_step(stmt) == SQLITE_ROW) {
        count = sqlite3_column_int64(stmt, 0);
    }
    
    sqlite3_finalize(stmt);
    return count;
}

void SQLiteStore::insert_thread_embedding(const std::string& thread_id, const std::vector<float>& vector) {
    const char* sql = R"(
        INSERT OR REPLACE INTO thread_embeddings (thread_id, vector) VALUES (?, ?)
    )";
    
    sqlite3_stmt* stmt;
    if (sqlite3_prepare_v2(db_, sql, -1, &stmt, nullptr) != SQLITE_OK) {
        throw std::runtime_error("Failed to prepare insert statement");
    }
    
    sqlite3_bind_text(stmt, 1, thread_id.c_str(), -1, SQLITE_TRANSIENT);
    sqlite3_bind_blob(stmt, 2, vector.data(), static_cast<int>(vector.size() * sizeof(float)), SQLITE_TRANSIENT);
    
    int rc = sqlite3_step(stmt);
    sqlite3_finalize(stmt);
    
    if (rc != SQLITE_DONE) {
        throw std::runtime_error("Failed to insert thread embedding");
    }
}

std::optional<std::vector<float>> SQLiteStore::get_thread_embedding(const std::string& thread_id) {
    const char* sql = "SELECT vector FROM thread_embeddings WHERE thread_id = ?";
    
    sqlite3_stmt* stmt;
    if (sqlite3_prepare_v2(db_, sql, -1, &stmt, nullptr) != SQLITE_OK) {
        throw std::runtime_error("Failed to prepare select statement");
    }
    
    sqlite3_bind_text(stmt, 1, thread_id.c_str(), -1, SQLITE_TRANSIENT);
    
    std::optional<std::vector<float>> result;
    if (sqlite3_step(stmt) == SQLITE_ROW) {
        const void* blob = sqlite3_column_blob(stmt, 0);
        int size = sqlite3_column_bytes(stmt, 0);
        int num_floats = size / sizeof(float);
        
        std::vector<float> vec(num_floats);
        std::memcpy(vec.data(), blob, size);
        result = vec;
    }
    
    sqlite3_finalize(stmt);
    return result;
}

std::optional<std::string> SQLiteStore::get_latest_message_id(const std::string& channel_id) {
    const char* sql = "SELECT id FROM messages WHERE channel_id = ? ORDER BY timestamp DESC, id DESC LIMIT 1";
    
    sqlite3_stmt* stmt;
    if (sqlite3_prepare_v2(db_, sql, -1, &stmt, nullptr) != SQLITE_OK) {
        throw std::runtime_error("Failed to prepare select statement");
    }
    
    sqlite3_bind_text(stmt, 1, channel_id.c_str(), -1, SQLITE_TRANSIENT);
    
    std::optional<std::string> result;
    if (sqlite3_step(stmt) == SQLITE_ROW) {
        result = reinterpret_cast<const char*>(sqlite3_column_text(stmt, 0));
    }
    
    sqlite3_finalize(stmt);
    return result;
}

std::optional<std::string> SQLiteStore::get_oldest_message_id(const std::string& channel_id) {
    const char* sql = "SELECT id FROM messages WHERE channel_id = ? ORDER BY timestamp ASC, id ASC LIMIT 1";
    
    sqlite3_stmt* stmt;
    if (sqlite3_prepare_v2(db_, sql, -1, &stmt, nullptr) != SQLITE_OK) {
        throw std::runtime_error("Failed to prepare select statement");
    }
    
    sqlite3_bind_text(stmt, 1, channel_id.c_str(), -1, SQLITE_TRANSIENT);
    
    std::optional<std::string> result;
    if (sqlite3_step(stmt) == SQLITE_ROW) {
        result = reinterpret_cast<const char*>(sqlite3_column_text(stmt, 0));
    }
    
    sqlite3_finalize(stmt);
    return result;
}

int64_t SQLiteStore::get_channel_message_count(const std::string& channel_id) {
    const char* sql = "SELECT COUNT(*) FROM messages WHERE channel_id = ?";
    
    sqlite3_stmt* stmt;
    if (sqlite3_prepare_v2(db_, sql, -1, &stmt, nullptr) != SQLITE_OK) {
        throw std::runtime_error("Failed to prepare count statement");
    }
    
    sqlite3_bind_text(stmt, 1, channel_id.c_str(), -1, SQLITE_TRANSIENT);
    
    int64_t count = 0;
    if (sqlite3_step(stmt) == SQLITE_ROW) {
        count = sqlite3_column_int64(stmt, 0);
    }
    
    sqlite3_finalize(stmt);
    return count;
}

