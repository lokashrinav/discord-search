#include "cohere_reranker.hpp"
#include <curl/curl.h>
#include <nlohmann/json.hpp>
#include <iostream>
#include <algorithm>

using json = nlohmann::json;

namespace {
    size_t WriteCallback(void* contents, size_t size, size_t nmemb, std::string* userp) {
        userp->append((char*)contents, size * nmemb);
        return size * nmemb;
    }
}

CohereReranker::CohereReranker(const std::string& api_key) 
    : api_key_(api_key) {}

bool CohereReranker::is_available() const {
    return !api_key_.empty();
}

void CohereReranker::set_api_key(const std::string& api_key) {
    api_key_ = api_key;
}

std::string CohereReranker::make_request(const std::string& query,
                                          const std::vector<std::string>& documents,
                                          int top_n) {
    CURL* curl = curl_easy_init();
    if (!curl) {
        throw std::runtime_error("Failed to initialize CURL");
    }
    
    // Build JSON request body
    json request_body;
    request_body["model"] = model_;
    request_body["query"] = query;
    request_body["documents"] = documents;
    request_body["top_n"] = top_n;
    request_body["return_documents"] = false;
    
    std::string request_str = request_body.dump();
    std::string response_str;
    
    struct curl_slist* headers = nullptr;
    headers = curl_slist_append(headers, "Content-Type: application/json");
    headers = curl_slist_append(headers, ("Authorization: Bearer " + api_key_).c_str());
    
    curl_easy_setopt(curl, CURLOPT_URL, api_url_.c_str());
    curl_easy_setopt(curl, CURLOPT_HTTPHEADER, headers);
    curl_easy_setopt(curl, CURLOPT_POSTFIELDS, request_str.c_str());
    curl_easy_setopt(curl, CURLOPT_WRITEFUNCTION, WriteCallback);
    curl_easy_setopt(curl, CURLOPT_WRITEDATA, &response_str);
    curl_easy_setopt(curl, CURLOPT_TIMEOUT, 30L);
    // Force HTTP/1.1 to avoid stream errors
    curl_easy_setopt(curl, CURLOPT_HTTP_VERSION, CURL_HTTP_VERSION_1_1);
    
    CURLcode res = curl_easy_perform(curl);
    
    curl_slist_free_all(headers);
    curl_easy_cleanup(curl);
    
    if (res != CURLE_OK) {
        throw std::runtime_error(std::string("Cohere API request failed: ") + curl_easy_strerror(res));
    }
    
    return response_str;
}

std::vector<std::pair<size_t, double>> CohereReranker::rerank(
    const std::string& query,
    const std::vector<std::string>& documents,
    int top_n
) {
    std::vector<std::pair<size_t, double>> results;
    
    if (!is_available()) {
        std::cerr << "Cohere reranker not available (no API key)" << std::endl;
        // Return original order with decreasing scores
        for (size_t i = 0; i < documents.size() && static_cast<int>(i) < top_n; ++i) {
            results.emplace_back(i, 1.0 - (i * 0.01));
        }
        return results;
    }
    
    if (documents.empty()) {
        return results;
    }
    
    // Limit documents to avoid API limits (max 1000 per request)
    std::vector<std::string> docs_to_rerank;
    size_t max_docs = std::min(documents.size(), size_t(100));
    for (size_t i = 0; i < max_docs; ++i) {
        // Truncate long documents (Cohere has token limits)
        std::string doc = documents[i];
        if (doc.length() > 4000) {
            doc = doc.substr(0, 4000);
        }
        docs_to_rerank.push_back(doc);
    }
    
    try {
        std::string response = make_request(query, docs_to_rerank, top_n);
        
        json response_json = json::parse(response);
        
        if (response_json.contains("results") && response_json["results"].is_array()) {
            for (const auto& result : response_json["results"]) {
                size_t index = result["index"].get<size_t>();
                double score = result["relevance_score"].get<double>();
                results.emplace_back(index, score);
            }
        } else if (response_json.contains("message")) {
            std::cerr << "Cohere API error: " << response_json["message"].get<std::string>() << std::endl;
            // Fall back to original order
            for (size_t i = 0; i < docs_to_rerank.size() && static_cast<int>(i) < top_n; ++i) {
                results.emplace_back(i, 1.0 - (i * 0.01));
            }
        }
    } catch (const std::exception& e) {
        std::cerr << "Cohere rerank error: " << e.what() << std::endl;
        // Fall back to original order
        for (size_t i = 0; i < docs_to_rerank.size() && static_cast<int>(i) < top_n; ++i) {
            results.emplace_back(i, 1.0 - (i * 0.01));
        }
    }
    
    return results;
}
