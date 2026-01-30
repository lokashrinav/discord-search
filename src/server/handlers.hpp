#pragma once

#include <string>
#include <httplib.h>

#include "db/sqlite_store.hpp"
#include "embeddings/openai_client.hpp"
#include "search/faiss_index.hpp"
#include "search/bm25_index.hpp"
#include "query/query_router.hpp"
#include "threads/thread_embedder.hpp"
#include "reranker/cohere_reranker.hpp"

class Handlers {
public:
    Handlers(SQLiteStore& db, 
             OpenAIEmbedder& embedder,
             FAISSIndex& faiss_index,
             BM25Index& bm25_index,
             QueryRouter& query_router,
             ThreadEmbedder& thread_embedder,
             CohereReranker& reranker,
             const std::string& data_dir);
    
    // Register all routes with the server
    void register_routes(httplib::Server& svr);

private:
    SQLiteStore& db_;
    OpenAIEmbedder& embedder_;
    FAISSIndex& faiss_index_;
    BM25Index& bm25_index_;
    QueryRouter& query_router_;
    ThreadEmbedder& thread_embedder_;
    CohereReranker& reranker_;
    std::string data_dir_;
    
    // Endpoint handlers
    void handle_ingest(const httplib::Request& req, httplib::Response& res);
    void handle_search(const httplib::Request& req, httplib::Response& res);
    void handle_status(const httplib::Request& req, httplib::Response& res);
    void handle_build_threads(const httplib::Request& req, httplib::Response& res);
    void handle_get_thread(const httplib::Request& req, httplib::Response& res);
    void handle_channel_sync_info(const httplib::Request& req, httplib::Response& res);
    
    // Helper to set CORS headers
    void set_cors_headers(httplib::Response& res);
    
    // Save indices to disk
    void save_indices();
    
    // Get thread context for a message
    std::vector<Message> get_thread_context(const std::string& message_id, int before = 5, int after = 5);
};

