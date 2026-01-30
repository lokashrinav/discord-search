#pragma once

#include <string>
#include <vector>
#include <optional>
#include <regex>
#include <unordered_map>

struct ExtractedEntities {
    std::vector<std::string> mentions;          // @username references
    std::vector<std::string> channels;          // #channel references
    std::vector<std::string> urls;              // URLs mentioned
    std::string cleaned_query;                  // Query with entities and fillers removed
    std::string original_cleaned;               // Query with only entities removed (for logging)
};

class EntityExtractor {
public:
    EntityExtractor() = default;
    
    // Extract all entities from query
    ExtractedEntities extract(const std::string& query);
    
    // Update author lookup table
    void set_author_lookup(const std::unordered_map<std::string, std::string>& name_to_id);
    
    // Resolve mention to author ID
    std::optional<std::string> resolve_mention(const std::string& mention);

private:
    std::unordered_map<std::string, std::string> author_lookup_;  // lowercase name -> id
    
    static const std::regex mention_regex_;
    static const std::regex channel_regex_;
    static const std::regex url_regex_;
};

