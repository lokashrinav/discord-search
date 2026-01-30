#pragma once

#include <string>
#include <vector>
#include <unordered_map>
#include <unordered_set>
#include <cstdint>

struct ThreadMessage {
    std::string id;
    std::string channel_id;
    std::string author_id;
    std::string author_name;
    std::string content;
    int64_t timestamp;
    std::string reply_to_id;
};

struct DetectedThread {
    std::string thread_id;
    std::vector<std::string> message_ids;
    int64_t start_time;
    int64_t end_time;
    std::string channel_id;
};

class ThreadDetector {
public:
    // Time thresholds in seconds
    static constexpr int64_t TIME_PROXIMITY_THRESHOLD = 5 * 60;   // 5 minutes
    static constexpr int64_t THREAD_SPLIT_THRESHOLD = 30 * 60;    // 30 minutes
    
    ThreadDetector() = default;
    
    // Detect threads from a list of messages
    std::vector<DetectedThread> detect_threads(const std::vector<ThreadMessage>& messages);
    
    // Get thread ID for a specific message after detection
    std::string get_thread_id(const std::string& message_id) const;
    
    // Get all messages in a thread
    std::vector<std::string> get_thread_messages(const std::string& thread_id) const;

private:
    // Union-Find data structure for reply chain grouping
    class UnionFind {
    public:
        void add(const std::string& id);
        void unite(const std::string& a, const std::string& b);
        std::string find(const std::string& id);
        std::vector<std::vector<std::string>> get_components();
        
    private:
        std::unordered_map<std::string, std::string> parent_;
        std::unordered_map<std::string, int> rank_;
    };
    
    // Message ID to thread ID mapping
    std::unordered_map<std::string, std::string> message_to_thread_;
    
    // Thread ID to message IDs mapping
    std::unordered_map<std::string, std::vector<std::string>> thread_to_messages_;
    
    // Build reply graph and find connected components
    std::vector<std::vector<std::string>> find_reply_chains(const std::vector<ThreadMessage>& messages);
    
    // Split a chain on time gaps
    std::vector<std::vector<std::string>> split_on_time_gaps(
        const std::vector<std::string>& chain,
        const std::unordered_map<std::string, const ThreadMessage*>& msg_map);
    
    // Group orphan messages by time proximity
    std::vector<std::vector<std::string>> group_by_time_proximity(
        const std::vector<std::string>& orphans,
        const std::unordered_map<std::string, const ThreadMessage*>& msg_map);
    
    // Generate a unique thread ID
    static std::string generate_thread_id(const std::string& first_message_id);
};

