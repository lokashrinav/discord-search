#include "query_router.hpp"
#include <algorithm>
#include <regex>

ParsedQuery QueryRouter::parse(const std::string& query) {
    ParsedQuery result;
    result.original_query = query;
    
    // Extract entities
    auto entities = entity_extractor_.extract(query);
    
    // Resolve mentions to author IDs
    for (const auto& mention : entities.mentions) {
        auto author_id = entity_extractor_.resolve_mention(mention);
        if (author_id) {
            result.author_ids.push_back(*author_id);
        }
    }
    
    result.channel_names = entities.channels;
    
    // Parse time expressions
    auto [time_range, time_cleaned] = time_parser_.parse(entities.cleaned_query);
    
    if (time_range.start) {
        result.time_start = time_range.start;
    }
    if (time_range.end) {
        result.time_end = time_range.end;
    }
    
    result.search_query = time_cleaned;
    
    // Classify intent
    ClassificationContext context;
    context.has_author = !result.author_ids.empty();
    context.has_time_range = result.time_start.has_value() || result.time_end.has_value();
    context.has_topic = !result.search_query.empty();
    context.query = result.search_query;
    
    result.intent = intent_classifier_.classify(context);
    
    // Adjust weights based on intent
    adjust_weights(result);
    
    return result;
}

void QueryRouter::adjust_weights(ParsedQuery& parsed) {
    // Default: heavily favor semantic search
    // Semantic search understands context, BM25 just matches keywords
    parsed.vector_weight = 2.5;
    parsed.bm25_weight = 0.5;
    
    switch (parsed.intent) {
        case Intent::FIND_BY_PERSON:
            // When looking for what someone said, balance both
            parsed.vector_weight = 2.0;
            parsed.bm25_weight = 1.0;
            parsed.top_k = 30; // Get more results to filter
            break;
            
        case Intent::FIND_BY_TIME:
            // Time-based queries rely heavily on semantic search
            parsed.vector_weight = 3.0;
            parsed.bm25_weight = 0.3;
            break;
            
        case Intent::FIND_MESSAGE:
            // Looking for specific message, still favor semantic but include keywords
            parsed.vector_weight = 1.5;
            parsed.bm25_weight = 1.5;
            break;
            
        case Intent::FIND_CONVERSATION:
            // Conversations are very semantic - questions need understanding
            parsed.vector_weight = 3.0;
            parsed.bm25_weight = 0.5;
            parsed.top_k = 30; // Get more for conversation context
            break;
            
        case Intent::GENERAL:
        default:
            // Default: favor semantic
            parsed.vector_weight = 2.5;
            parsed.bm25_weight = 0.5;
            break;
    }
    
    // Detect year mentions (2020-2030) - these need strong semantic matching
    std::regex year_regex(R"(\b(202[0-9]|2030)\b)");
    if (std::regex_search(parsed.original_query, year_regex)) {
        // Year mentioned - semantic search MUST understand this context
        parsed.vector_weight *= 1.5;
        parsed.bm25_weight *= 0.5;
    }
    
    // If query has quoted terms, boost BM25 for exact match
    if (parsed.original_query.find('"') != std::string::npos) {
        parsed.bm25_weight *= 2.0;
    }
    
    // If query is very short (1-2 words), balance more evenly
    int word_count = 0;
    bool in_word = false;
    for (char c : parsed.search_query) {
        if (std::isspace(static_cast<unsigned char>(c))) {
            in_word = false;
        } else if (!in_word) {
            in_word = true;
            word_count++;
        }
    }
    
    if (word_count <= 2) {
        // Short queries: keyword match matters more
        parsed.bm25_weight *= 1.5;
    } else if (word_count >= 5) {
        // Long queries: semantic understanding is crucial
        parsed.vector_weight *= 1.3;
    }
}

void QueryRouter::update_author_lookup(const std::vector<std::pair<std::string, std::string>>& authors) {
    std::unordered_map<std::string, std::string> name_to_id;
    for (const auto& [id, name] : authors) {
        name_to_id[name] = id;
    }
    entity_extractor_.set_author_lookup(name_to_id);
}

