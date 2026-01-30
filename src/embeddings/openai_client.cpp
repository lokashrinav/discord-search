#include "openai_client.hpp"
#include <curl/curl.h>
#include <nlohmann/json.hpp>
#include <stdexcept>
#include <thread>
#include <chrono>
#include <cmath>

using json = nlohmann::json;

namespace {
    size_t write_callback(void* contents, size_t size, size_t nmemb, std::string* userp) {
        size_t total_size = size * nmemb;
        userp->append(static_cast<char*>(contents), total_size);
        return total_size;
    }
}

OpenAIEmbedder::OpenAIEmbedder(const std::string& api_key) : api_key_(api_key) {
    curl_global_init(CURL_GLOBAL_DEFAULT);
}

OpenAIEmbedder::~OpenAIEmbedder() {
    curl_global_cleanup();
}

std::string OpenAIEmbedder::make_request(const std::string& body) {
    CURL* curl = curl_easy_init();
    if (!curl) {
        throw std::runtime_error("Failed to initialize CURL");
    }
    
    std::string response_string;
    struct curl_slist* headers = nullptr;
    
    headers = curl_slist_append(headers, "Content-Type: application/json");
    std::string auth_header = "Authorization: Bearer " + api_key_;
    headers = curl_slist_append(headers, auth_header.c_str());
    
    curl_easy_setopt(curl, CURLOPT_URL, "https://api.openai.com/v1/embeddings");
    curl_easy_setopt(curl, CURLOPT_HTTPHEADER, headers);
    curl_easy_setopt(curl, CURLOPT_POSTFIELDS, body.c_str());
    curl_easy_setopt(curl, CURLOPT_WRITEFUNCTION, write_callback);
    curl_easy_setopt(curl, CURLOPT_WRITEDATA, &response_string);
    curl_easy_setopt(curl, CURLOPT_TIMEOUT, 60L);
    // Force HTTP/1.1 to avoid HTTP/2 framing errors
    curl_easy_setopt(curl, CURLOPT_HTTP_VERSION, CURL_HTTP_VERSION_1_1);
    
    CURLcode res = curl_easy_perform(curl);
    
    long http_code = 0;
    curl_easy_getinfo(curl, CURLINFO_RESPONSE_CODE, &http_code);
    
    curl_slist_free_all(headers);
    curl_easy_cleanup(curl);
    
    if (res != CURLE_OK) {
        throw std::runtime_error("CURL error: " + std::string(curl_easy_strerror(res)));
    }
    
    if (http_code == 429) {
        throw std::runtime_error("rate_limit");
    }
    
    if (http_code != 200) {
        throw std::runtime_error("HTTP error " + std::to_string(http_code) + ": " + response_string);
    }
    
    return response_string;
}

void OpenAIEmbedder::sleep_with_backoff(int attempt) {
    int sleep_ms = static_cast<int>(std::pow(2, attempt) * 1000);
    std::this_thread::sleep_for(std::chrono::milliseconds(sleep_ms));
}

std::vector<float> OpenAIEmbedder::embed_single(const std::string& text) {
    auto batch_result = embed_batch({text});
    if (batch_result.empty()) {
        throw std::runtime_error("Failed to get embedding");
    }
    return batch_result[0];
}

std::vector<std::vector<float>> OpenAIEmbedder::embed_batch(const std::vector<std::string>& texts) {
    if (!is_available()) {
        throw std::runtime_error("OpenAI API key not set");
    }
    
    if (texts.empty()) {
        return {};
    }
    
    std::vector<std::vector<float>> all_embeddings;
    
    // Process in chunks of max_batch_size_
    for (size_t i = 0; i < texts.size(); i += max_batch_size_) {
        size_t end = std::min(i + max_batch_size_, texts.size());
        std::vector<std::string> batch(texts.begin() + i, texts.begin() + end);
        
        json request_body;
        request_body["model"] = model_;
        request_body["input"] = batch;
        
        std::string response;
        int attempt = 0;
        
        while (attempt < max_retries_) {
            try {
                response = make_request(request_body.dump());
                break;
            } catch (const std::runtime_error& e) {
                if (std::string(e.what()) == "rate_limit") {
                    attempt++;
                    if (attempt < max_retries_) {
                        sleep_with_backoff(attempt);
                        continue;
                    }
                }
                throw;
            }
        }
        
        json response_json = json::parse(response);
        
        if (!response_json.contains("data")) {
            throw std::runtime_error("Invalid response format: " + response);
        }
        
        // Extract embeddings in order
        std::vector<std::pair<int, std::vector<float>>> indexed_embeddings;
        for (const auto& item : response_json["data"]) {
            int index = item["index"];
            std::vector<float> embedding = item["embedding"].get<std::vector<float>>();
            indexed_embeddings.emplace_back(index, std::move(embedding));
        }
        
        // Sort by index to maintain order
        std::sort(indexed_embeddings.begin(), indexed_embeddings.end(),
                  [](const auto& a, const auto& b) { return a.first < b.first; });
        
        for (auto& [idx, emb] : indexed_embeddings) {
            all_embeddings.push_back(std::move(emb));
        }
    }
    
    return all_embeddings;
}

