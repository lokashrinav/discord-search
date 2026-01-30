#pragma once

#include <string>
#include <vector>
#include <optional>
#include <cstdint>

#include "entity_extractor.hpp"
#include "time_parser.hpp"
#include "intent_classifier.hpp"

struct ParsedQuery {
    std::string original_query;
    std::string search_query;  // Cleaned query for search
    
    Intent intent;
    
    // Extracted entities
    std::vector<std::string> author_ids;
    std::vector<std::string> channel_names;
    
    // Time constraints
    std::optional<int64_t> time_start;
    std::optional<int64_t> time_end;
    
    // Search weights
    double vector_weight = 1.0;
    double bm25_weight = 1.0;
    
    // Result limits
    int top_k = 20;
};

class QueryRouter {
public:
    QueryRouter() = default;
    
    // Parse and route a query
    ParsedQuery parse(const std::string& query);
    
    // Update author lookup from database
    void update_author_lookup(const std::vector<std::pair<std::string, std::string>>& authors);

private:
    EntityExtractor entity_extractor_;
    TimeParser time_parser_;
    IntentClassifier intent_classifier_;
    
    // Adjust search weights based on intent
    void adjust_weights(ParsedQuery& parsed);
};

