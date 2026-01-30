#include "time_parser.hpp"
#include <regex>
#include <chrono>
#include <algorithm>
#include <cctype>

int64_t TimeParser::now() {
    return std::chrono::duration_cast<std::chrono::seconds>(
        std::chrono::system_clock::now().time_since_epoch()
    ).count();
}

std::pair<TimeRange, std::string> TimeParser::parse(const std::string& query) {
    TimeRange range;
    std::string cleaned = query;
    int64_t current_time = now();
    
    // Pattern for "X days/hours/weeks ago"
    std::regex ago_regex(R"((\d+)\s*(day|hour|week|minute|month)s?\s*ago)", std::regex::icase);
    std::smatch match;
    
    if (std::regex_search(query, match, ago_regex)) {
        int count = std::stoi(match[1].str());
        std::string unit = match[2].str();
        std::transform(unit.begin(), unit.end(), unit.begin(),
                       [](unsigned char c) { return std::tolower(c); });
        
        int64_t offset = 0;
        if (unit == "minute") offset = count * SECONDS_PER_MINUTE;
        else if (unit == "hour") offset = count * SECONDS_PER_HOUR;
        else if (unit == "day") offset = count * SECONDS_PER_DAY;
        else if (unit == "week") offset = count * SECONDS_PER_WEEK;
        else if (unit == "month") offset = count * SECONDS_PER_DAY * 30;
        
        range.start = current_time - offset;
        range.end = current_time;
        
        cleaned = std::regex_replace(cleaned, ago_regex, "");
    }
    
    // Pattern for "yesterday"
    std::regex yesterday_regex(R"(\byesterday\b)", std::regex::icase);
    if (std::regex_search(query, yesterday_regex)) {
        int64_t day_start = current_time - (current_time % SECONDS_PER_DAY) - SECONDS_PER_DAY;
        range.start = day_start;
        range.end = day_start + SECONDS_PER_DAY - 1;
        
        cleaned = std::regex_replace(cleaned, yesterday_regex, "");
    }
    
    // Pattern for "today"
    std::regex today_regex(R"(\btoday\b)", std::regex::icase);
    if (std::regex_search(query, today_regex)) {
        int64_t day_start = current_time - (current_time % SECONDS_PER_DAY);
        range.start = day_start;
        range.end = current_time;
        
        cleaned = std::regex_replace(cleaned, today_regex, "");
    }
    
    // Pattern for "last week"
    std::regex last_week_regex(R"(\blast\s*week\b)", std::regex::icase);
    if (std::regex_search(query, last_week_regex)) {
        range.start = current_time - SECONDS_PER_WEEK;
        range.end = current_time;
        
        cleaned = std::regex_replace(cleaned, last_week_regex, "");
    }
    
    // Pattern for "last month"
    std::regex last_month_regex(R"(\blast\s*month\b)", std::regex::icase);
    if (std::regex_search(query, last_month_regex)) {
        range.start = current_time - (SECONDS_PER_DAY * 30);
        range.end = current_time;
        
        cleaned = std::regex_replace(cleaned, last_month_regex, "");
    }
    
    // Pattern for "this week"
    std::regex this_week_regex(R"(\bthis\s*week\b)", std::regex::icase);
    if (std::regex_search(query, this_week_regex)) {
        // Start from beginning of current week (approximate)
        range.start = current_time - SECONDS_PER_WEEK;
        range.end = current_time;
        
        cleaned = std::regex_replace(cleaned, this_week_regex, "");
    }
    
    // Pattern for "before/after DATE" - simplified ISO date format
    std::regex before_regex(R"(\bbefore\s+(\d{4}-\d{2}-\d{2})\b)", std::regex::icase);
    if (std::regex_search(query, match, before_regex)) {
        // Parse YYYY-MM-DD
        std::string date_str = match[1].str();
        std::tm tm = {};
        tm.tm_year = std::stoi(date_str.substr(0, 4)) - 1900;
        tm.tm_mon = std::stoi(date_str.substr(5, 2)) - 1;
        tm.tm_mday = std::stoi(date_str.substr(8, 2));
        
        range.end = std::mktime(&tm);
        cleaned = std::regex_replace(cleaned, before_regex, "");
    }
    
    std::regex after_regex(R"(\bafter\s+(\d{4}-\d{2}-\d{2})\b)", std::regex::icase);
    if (std::regex_search(query, match, after_regex)) {
        std::string date_str = match[1].str();
        std::tm tm = {};
        tm.tm_year = std::stoi(date_str.substr(0, 4)) - 1900;
        tm.tm_mon = std::stoi(date_str.substr(5, 2)) - 1;
        tm.tm_mday = std::stoi(date_str.substr(8, 2));
        
        range.start = std::mktime(&tm);
        cleaned = std::regex_replace(cleaned, after_regex, "");
    }
    
    // Trim whitespace from cleaned query
    auto start = cleaned.find_first_not_of(" \t\n\r");
    auto end = cleaned.find_last_not_of(" \t\n\r");
    if (start != std::string::npos && end != std::string::npos) {
        cleaned = cleaned.substr(start, end - start + 1);
    } else {
        cleaned.clear();
    }
    
    // Collapse multiple spaces
    std::string collapsed;
    bool prev_space = false;
    for (char c : cleaned) {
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
    cleaned = collapsed;
    
    return {range, cleaned};
}

