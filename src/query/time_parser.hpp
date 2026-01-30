#pragma once

#include <string>
#include <optional>
#include <cstdint>

struct TimeRange {
    std::optional<int64_t> start;  // Unix timestamp, inclusive
    std::optional<int64_t> end;    // Unix timestamp, inclusive
};

class TimeParser {
public:
    TimeParser() = default;
    
    // Parse time expressions from query
    // Returns time range and cleaned query
    std::pair<TimeRange, std::string> parse(const std::string& query);

private:
    // Get current time as Unix timestamp
    static int64_t now();
    
    // Time constants
    static constexpr int64_t SECONDS_PER_MINUTE = 60;
    static constexpr int64_t SECONDS_PER_HOUR = 3600;
    static constexpr int64_t SECONDS_PER_DAY = 86400;
    static constexpr int64_t SECONDS_PER_WEEK = 604800;
};

