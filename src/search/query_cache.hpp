#pragma once

#include <string>
#include <vector>
#include <list>
#include <unordered_map>
#include <mutex>
#include <chrono>

// Thread-safe LRU cache for search results
template<typename Key, typename Value>
class LRUCache {
public:
    explicit LRUCache(size_t capacity = 100, int ttl_seconds = 300)
        : capacity_(capacity)
        , ttl_seconds_(ttl_seconds)
    {}
    
    void put(const Key& key, const Value& value) {
        std::lock_guard<std::mutex> lock(mutex_);
        
        auto now = std::chrono::steady_clock::now();
        
        auto it = cache_map_.find(key);
        if (it != cache_map_.end()) {
            // Update existing entry
            cache_list_.erase(it->second);
        }
        
        // Add new entry
        cache_list_.emplace_front(key, value, now);
        cache_map_[key] = cache_list_.begin();
        
        // Evict if over capacity
        while (cache_list_.size() > capacity_) {
            auto last = cache_list_.end();
            --last;
            cache_map_.erase(last->key);
            cache_list_.pop_back();
        }
    }
    
    bool get(const Key& key, Value& value) {
        std::lock_guard<std::mutex> lock(mutex_);
        
        auto it = cache_map_.find(key);
        if (it == cache_map_.end()) {
            return false;
        }
        
        auto now = std::chrono::steady_clock::now();
        auto& entry = *(it->second);
        
        // Check TTL
        auto age = std::chrono::duration_cast<std::chrono::seconds>(now - entry.timestamp).count();
        if (age > ttl_seconds_) {
            // Entry expired
            cache_list_.erase(it->second);
            cache_map_.erase(it);
            return false;
        }
        
        // Move to front (most recently used)
        cache_list_.splice(cache_list_.begin(), cache_list_, it->second);
        value = entry.value;
        return true;
    }
    
    void clear() {
        std::lock_guard<std::mutex> lock(mutex_);
        cache_list_.clear();
        cache_map_.clear();
    }
    
    size_t size() const {
        std::lock_guard<std::mutex> lock(mutex_);
        return cache_list_.size();
    }
    
    // Get cache hit statistics
    struct Stats {
        size_t hits = 0;
        size_t misses = 0;
        size_t current_size = 0;
    };
    
    Stats get_stats() const {
        std::lock_guard<std::mutex> lock(mutex_);
        return {hits_, misses_, cache_list_.size()};
    }

private:
    struct CacheEntry {
        Key key;
        Value value;
        std::chrono::steady_clock::time_point timestamp;
        
        CacheEntry(const Key& k, const Value& v, std::chrono::steady_clock::time_point t)
            : key(k), value(v), timestamp(t) {}
    };
    
    size_t capacity_;
    int ttl_seconds_;
    
    std::list<CacheEntry> cache_list_;
    std::unordered_map<Key, typename std::list<CacheEntry>::iterator> cache_map_;
    
    mutable std::mutex mutex_;
    mutable size_t hits_ = 0;
    mutable size_t misses_ = 0;
};

// Specialized cache for search queries
struct CachedSearchResult {
    std::vector<std::pair<std::string, double>> results;  // id, score
    std::chrono::steady_clock::time_point timestamp;
};

using QueryCache = LRUCache<std::string, CachedSearchResult>;

