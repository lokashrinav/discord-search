#include "thread_detector.hpp"
#include <algorithm>
#include <functional>

// UnionFind implementation
void ThreadDetector::UnionFind::add(const std::string& id) {
    if (parent_.find(id) == parent_.end()) {
        parent_[id] = id;
        rank_[id] = 0;
    }
}

void ThreadDetector::UnionFind::unite(const std::string& a, const std::string& b) {
    std::string root_a = find(a);
    std::string root_b = find(b);
    
    if (root_a == root_b) return;
    
    // Union by rank
    if (rank_[root_a] < rank_[root_b]) {
        parent_[root_a] = root_b;
    } else if (rank_[root_a] > rank_[root_b]) {
        parent_[root_b] = root_a;
    } else {
        parent_[root_b] = root_a;
        rank_[root_a]++;
    }
}

std::string ThreadDetector::UnionFind::find(const std::string& id) {
    if (parent_.find(id) == parent_.end()) {
        add(id);
    }
    
    // Path compression
    if (parent_[id] != id) {
        parent_[id] = find(parent_[id]);
    }
    return parent_[id];
}

std::vector<std::vector<std::string>> ThreadDetector::UnionFind::get_components() {
    std::unordered_map<std::string, std::vector<std::string>> components;
    
    for (const auto& [id, _] : parent_) {
        std::string root = find(id);
        components[root].push_back(id);
    }
    
    std::vector<std::vector<std::string>> result;
    for (auto& [_, component] : components) {
        result.push_back(std::move(component));
    }
    
    return result;
}

// ThreadDetector implementation
std::vector<DetectedThread> ThreadDetector::detect_threads(const std::vector<ThreadMessage>& messages) {
    message_to_thread_.clear();
    thread_to_messages_.clear();
    
    if (messages.empty()) {
        return {};
    }
    
    // Build message lookup map
    std::unordered_map<std::string, const ThreadMessage*> msg_map;
    for (const auto& msg : messages) {
        msg_map[msg.id] = &msg;
    }
    
    // Step 1: Find reply chains using Union-Find
    auto reply_chains = find_reply_chains(messages);
    
    // Step 2: Split chains on time gaps
    std::vector<std::vector<std::string>> thread_groups;
    std::unordered_set<std::string> processed_messages;
    
    for (const auto& chain : reply_chains) {
        auto split_chains = split_on_time_gaps(chain, msg_map);
        for (auto& sub_chain : split_chains) {
            if (!sub_chain.empty()) {
                thread_groups.push_back(std::move(sub_chain));
                for (const auto& id : thread_groups.back()) {
                    processed_messages.insert(id);
                }
            }
        }
    }
    
    // Step 3: Find orphan messages (not in any reply chain)
    std::vector<std::string> orphans;
    for (const auto& msg : messages) {
        if (processed_messages.find(msg.id) == processed_messages.end()) {
            orphans.push_back(msg.id);
        }
    }
    
    // Step 4: Group orphans by time proximity within same channel
    auto orphan_groups = group_by_time_proximity(orphans, msg_map);
    for (auto& group : orphan_groups) {
        if (!group.empty()) {
            thread_groups.push_back(std::move(group));
        }
    }
    
    // Step 5: Create DetectedThread objects
    std::vector<DetectedThread> threads;
    
    for (const auto& group : thread_groups) {
        if (group.empty()) continue;
        
        DetectedThread thread;
        thread.thread_id = generate_thread_id(group[0]);
        thread.message_ids = group;
        
        // Find time range and channel
        int64_t min_time = INT64_MAX;
        int64_t max_time = INT64_MIN;
        
        for (const auto& id : group) {
            auto it = msg_map.find(id);
            if (it != msg_map.end()) {
                min_time = std::min(min_time, it->second->timestamp);
                max_time = std::max(max_time, it->second->timestamp);
                thread.channel_id = it->second->channel_id;
            }
        }
        
        thread.start_time = min_time;
        thread.end_time = max_time;
        
        // Update mappings
        for (const auto& id : group) {
            message_to_thread_[id] = thread.thread_id;
        }
        thread_to_messages_[thread.thread_id] = group;
        
        threads.push_back(std::move(thread));
    }
    
    return threads;
}

std::vector<std::vector<std::string>> ThreadDetector::find_reply_chains(const std::vector<ThreadMessage>& messages) {
    UnionFind uf;
    
    // Add all messages and unite by reply relationships
    for (const auto& msg : messages) {
        uf.add(msg.id);
        if (!msg.reply_to_id.empty()) {
            uf.add(msg.reply_to_id);
            uf.unite(msg.id, msg.reply_to_id);
        }
    }
    
    return uf.get_components();
}

std::vector<std::vector<std::string>> ThreadDetector::split_on_time_gaps(
    const std::vector<std::string>& chain,
    const std::unordered_map<std::string, const ThreadMessage*>& msg_map) {
    
    if (chain.empty()) {
        return {};
    }
    
    // Sort messages by timestamp
    std::vector<std::pair<int64_t, std::string>> sorted_msgs;
    for (const auto& id : chain) {
        auto it = msg_map.find(id);
        if (it != msg_map.end()) {
            sorted_msgs.emplace_back(it->second->timestamp, id);
        }
    }
    
    std::sort(sorted_msgs.begin(), sorted_msgs.end());
    
    std::vector<std::vector<std::string>> result;
    std::vector<std::string> current_group;
    int64_t last_time = 0;
    
    for (const auto& [timestamp, id] : sorted_msgs) {
        if (!current_group.empty() && (timestamp - last_time) > THREAD_SPLIT_THRESHOLD) {
            // Time gap detected, start new group
            result.push_back(std::move(current_group));
            current_group.clear();
        }
        current_group.push_back(id);
        last_time = timestamp;
    }
    
    if (!current_group.empty()) {
        result.push_back(std::move(current_group));
    }
    
    return result;
}

std::vector<std::vector<std::string>> ThreadDetector::group_by_time_proximity(
    const std::vector<std::string>& orphans,
    const std::unordered_map<std::string, const ThreadMessage*>& msg_map) {
    
    if (orphans.empty()) {
        return {};
    }
    
    // Group by channel first
    std::unordered_map<std::string, std::vector<std::pair<int64_t, std::string>>> by_channel;
    
    for (const auto& id : orphans) {
        auto it = msg_map.find(id);
        if (it != msg_map.end()) {
            by_channel[it->second->channel_id].emplace_back(it->second->timestamp, id);
        }
    }
    
    std::vector<std::vector<std::string>> result;
    
    // For each channel, group by time proximity
    for (auto& [channel_id, msgs] : by_channel) {
        // Sort by timestamp
        std::sort(msgs.begin(), msgs.end());
        
        std::vector<std::string> current_group;
        int64_t last_time = 0;
        
        for (const auto& [timestamp, id] : msgs) {
            if (!current_group.empty() && (timestamp - last_time) > TIME_PROXIMITY_THRESHOLD) {
                // Time gap detected, start new group
                result.push_back(std::move(current_group));
                current_group.clear();
            }
            current_group.push_back(id);
            last_time = timestamp;
        }
        
        if (!current_group.empty()) {
            result.push_back(std::move(current_group));
        }
    }
    
    return result;
}

std::string ThreadDetector::get_thread_id(const std::string& message_id) const {
    auto it = message_to_thread_.find(message_id);
    if (it != message_to_thread_.end()) {
        return it->second;
    }
    return "";
}

std::vector<std::string> ThreadDetector::get_thread_messages(const std::string& thread_id) const {
    auto it = thread_to_messages_.find(thread_id);
    if (it != thread_to_messages_.end()) {
        return it->second;
    }
    return {};
}

std::string ThreadDetector::generate_thread_id(const std::string& first_message_id) {
    // Use the first message ID as a base for the thread ID
    return "thread_" + first_message_id;
}

