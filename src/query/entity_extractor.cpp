#include "entity_extractor.hpp"
#include <algorithm>
#include <cctype>

const std::regex EntityExtractor::mention_regex_(R"(@(\w+))");
const std::regex EntityExtractor::channel_regex_(R"(#(\w+))");
const std::regex EntityExtractor::url_regex_(R"(https?://[^\s]+)");

ExtractedEntities EntityExtractor::extract(const std::string& query) {
    ExtractedEntities result;
    result.cleaned_query = query;
    
    // Extract @mentions
    std::sregex_iterator mentions_begin(query.begin(), query.end(), mention_regex_);
    std::sregex_iterator mentions_end;
    for (auto it = mentions_begin; it != mentions_end; ++it) {
        result.mentions.push_back((*it)[1].str());
    }
    
    // Extract #channels
    std::sregex_iterator channels_begin(query.begin(), query.end(), channel_regex_);
    for (auto it = channels_begin; it != mentions_end; ++it) {
        result.channels.push_back((*it)[1].str());
    }
    
    // Extract URLs
    std::sregex_iterator urls_begin(query.begin(), query.end(), url_regex_);
    for (auto it = urls_begin; it != mentions_end; ++it) {
        result.urls.push_back((*it)[0].str());
    }
    
    // Clean query by removing entities
    result.cleaned_query = std::regex_replace(result.cleaned_query, mention_regex_, "");
    result.cleaned_query = std::regex_replace(result.cleaned_query, channel_regex_, "");
    result.cleaned_query = std::regex_replace(result.cleaned_query, url_regex_, "");
    
    // Trim whitespace
    auto start = result.cleaned_query.find_first_not_of(" \t\n\r");
    auto end = result.cleaned_query.find_last_not_of(" \t\n\r");
    if (start != std::string::npos && end != std::string::npos) {
        result.cleaned_query = result.cleaned_query.substr(start, end - start + 1);
    } else {
        result.cleaned_query.clear();
    }
    
    // Collapse multiple spaces
    std::string collapsed;
    bool prev_space = false;
    for (char c : result.cleaned_query) {
        if (std::isspace(static_cast<unsigned char>(c))) {
            if (!prev_space) {
                collapsed += ' ';
                prev_space = true;
            }
        } else {
            collapsed += c;
            prev_space = false;
        }
    }
    result.cleaned_query = collapsed;
    
    // Remove common search filler phrases (improves embedding quality)
    static const std::vector<std::regex> filler_patterns = {
        // Beginning fillers
        std::regex(R"(^find\s+(me\s+)?)", std::regex::icase),
        std::regex(R"(^show\s+(me\s+)?)", std::regex::icase),
        std::regex(R"(^search\s+(for\s+)?)", std::regex::icase),
        std::regex(R"(^look\s+(for\s+|up\s+)?)", std::regex::icase),
        std::regex(R"(^get\s+(me\s+)?)", std::regex::icase),
        std::regex(R"(^give\s+(me\s+)?)", std::regex::icase),
        std::regex(R"(^where\s+(is|are|can\s+i\s+find)\s+)", std::regex::icase),
        std::regex(R"(^what\s+(is|are|was|were)\s+)", std::regex::icase),
        std::regex(R"(^who\s+(said|mentioned|talked\s+about)\s+)", std::regex::icase),
        std::regex(R"(^when\s+(did|was|were)\s+)", std::regex::icase),
        std::regex(R"(^i\s+(want|need)\s+(to\s+)?(find|see|know)\s+)", std::regex::icase),
        std::regex(R"(^can\s+(you|someone)\s+(help\s+me\s+)?(find|show|get)\s+)", std::regex::icase),
        std::regex(R"(^anyone\s+(know|remember|have)\s+)", std::regex::icase),
        std::regex(R"(^does\s+anyone\s+(know|remember)\s+)", std::regex::icase),
        
        // Ending fillers
        std::regex(R"(\s+please\s*$)", std::regex::icase),
        std::regex(R"(\s+thanks\s*$)", std::regex::icase),
        std::regex(R"(\?\s*$)"),
    };
    
    for (const auto& pattern : filler_patterns) {
        result.cleaned_query = std::regex_replace(result.cleaned_query, pattern, "");
    }
    
    // Trim again after removing fillers
    start = result.cleaned_query.find_first_not_of(" \t\n\r");
    end = result.cleaned_query.find_last_not_of(" \t\n\r");
    if (start != std::string::npos && end != std::string::npos) {
        result.cleaned_query = result.cleaned_query.substr(start, end - start + 1);
    } else {
        result.cleaned_query.clear();
    }
    
    // Store original cleaned query for potential expansion
    result.original_cleaned = result.cleaned_query;
    
    return result;
}

void EntityExtractor::set_author_lookup(const std::unordered_map<std::string, std::string>& name_to_id) {
    author_lookup_.clear();
    for (const auto& [name, id] : name_to_id) {
        std::string lower_name = name;
        std::transform(lower_name.begin(), lower_name.end(), lower_name.begin(),
                       [](unsigned char c) { return std::tolower(c); });
        author_lookup_[lower_name] = id;
    }
}

std::optional<std::string> EntityExtractor::resolve_mention(const std::string& mention) {
    std::string lower_mention = mention;
    std::transform(lower_mention.begin(), lower_mention.end(), lower_mention.begin(),
                   [](unsigned char c) { return std::tolower(c); });
    
    auto it = author_lookup_.find(lower_mention);
    if (it != author_lookup_.end()) {
        return it->second;
    }
    return std::nullopt;
}

