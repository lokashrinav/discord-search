#include "intent_classifier.hpp"
#include <algorithm>
#include <regex>

Intent IntentClassifier::classify(const ClassificationContext& context) {
    // Priority-based classification
    
    // If we have both author and topic, it's likely FIND_BY_PERSON
    if (context.has_author && context.has_topic) {
        return Intent::FIND_BY_PERSON;
    }
    
    // If we have a time range with content, it's FIND_BY_TIME
    if (context.has_time_range && !context.query.empty()) {
        return Intent::FIND_BY_TIME;
    }
    
    // Check for question patterns suggesting conversation search
    if (has_question_words(context.query) || has_conversation_indicators(context.query)) {
        return Intent::FIND_CONVERSATION;
    }
    
    // Check for specific message indicators
    std::regex specific_regex(R"(\b(that|the)\s+(message|post|link|url)\b)", std::regex::icase);
    if (std::regex_search(context.query, specific_regex)) {
        return Intent::FIND_MESSAGE;
    }
    
    // Default to general semantic search
    return Intent::GENERAL;
}

bool IntentClassifier::has_question_words(const std::string& query) {
    std::regex question_regex(R"(\b(what|where|when|why|how|who|which)\b)", std::regex::icase);
    return std::regex_search(query, question_regex);
}

bool IntentClassifier::has_conversation_indicators(const std::string& query) {
    std::regex conversation_regex(
        R"(\b(discuss|discussion|conversation|talk|talked|talking|said|mentioned|thread)\b)", 
        std::regex::icase
    );
    return std::regex_search(query, conversation_regex);
}

std::string IntentClassifier::intent_to_string(Intent intent) {
    switch (intent) {
        case Intent::FIND_MESSAGE: return "FIND_MESSAGE";
        case Intent::FIND_CONVERSATION: return "FIND_CONVERSATION";
        case Intent::FIND_BY_PERSON: return "FIND_BY_PERSON";
        case Intent::FIND_BY_TIME: return "FIND_BY_TIME";
        case Intent::GENERAL: return "GENERAL";
        default: return "UNKNOWN";
    }
}

