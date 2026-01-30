#pragma once

#include <string>
#include <vector>

enum class Intent {
    FIND_MESSAGE,       // Looking for a specific message
    FIND_CONVERSATION,  // Looking for a discussion/thread
    FIND_BY_PERSON,     // "What did X say about Y"
    FIND_BY_TIME,       // "What did we discuss last week"
    GENERAL             // Open semantic search
};

struct ClassificationContext {
    bool has_author = false;
    bool has_time_range = false;
    bool has_topic = false;
    std::string query;
};

class IntentClassifier {
public:
    IntentClassifier() = default;
    
    // Classify the intent of a query
    Intent classify(const ClassificationContext& context);
    
    // Get string representation of intent
    static std::string intent_to_string(Intent intent);

private:
    // Check for question words
    static bool has_question_words(const std::string& query);
    
    // Check for conversation indicators
    static bool has_conversation_indicators(const std::string& query);
};

