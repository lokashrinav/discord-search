#include <iostream>
#include <string>
#include <cstdlib>
#include <filesystem>

#include <httplib.h>
#include <nlohmann/json.hpp>

#include "db/sqlite_store.hpp"
#include "embeddings/openai_client.hpp"
#include "search/faiss_index.hpp"
#include "search/bm25_index.hpp"
#include "search/rrf_fusion.hpp"
#include "server/handlers.hpp"
#include "query/query_router.hpp"
#include "threads/thread_embedder.hpp"
#include "reranker/cohere_reranker.hpp"

using json = nlohmann::json;

int main(int argc, char* argv[]) {
    std::cout << "Discord Search Server v0.3.0" << std::endl;
    std::cout << "================================" << std::endl;
    
    // Get configuration from environment
    const char* api_key_env = std::getenv("OPENAI_API_KEY");
    std::string api_key = api_key_env ? api_key_env : "";
    
    const char* cohere_key_env = std::getenv("COHERE_API_KEY");
    std::string cohere_key = cohere_key_env ? cohere_key_env : "";
    
    if (api_key.empty()) {
        std::cerr << "\n⚠️  OPENAI_API_KEY not set - semantic search disabled" << std::endl;
        std::cerr << "   To enable: export OPENAI_API_KEY=sk-your-key-here" << std::endl;
        std::cerr << "   (BM25 keyword search still works)\n" << std::endl;
    } else {
        std::cout << "✓ OpenAI API key found - semantic search enabled" << std::endl;
    }
    
    if (cohere_key.empty()) {
        std::cerr << "⚠️  COHERE_API_KEY not set - reranking disabled" << std::endl;
        std::cerr << "   To enable: export COHERE_API_KEY=your-key-here" << std::endl;
        std::cerr << "   (Search still works but with lower accuracy)\n" << std::endl;
    } else {
        std::cout << "✓ Cohere API key found - reranking enabled" << std::endl;
    }
    
    int port = 8080;
    if (argc > 1) {
        port = std::stoi(argv[1]);
    }
    
    // Initialize components
    std::string data_dir = "data";
    
    // Ensure data directory exists
    std::filesystem::create_directories(data_dir);
    
    try {
        // Initialize SQLite store
        SQLiteStore db(data_dir + "/messages.db");
        std::cout << "SQLite database initialized" << std::endl;
        
        // Initialize OpenAI embedder
        OpenAIEmbedder embedder(api_key);
        std::cout << "OpenAI embedder initialized" << std::endl;
        
        // Initialize vector index (FAISS or fallback)
        FAISSIndex faiss_index(1536); // text-embedding-3-small dimension
        std::string vector_index_path = data_dir + "/faiss.index";
        bool loaded_vectors = false;
        
        // Try to load existing vectors
        if (std::filesystem::exists(vector_index_path + ".idmap")) {
            try {
                faiss_index.load(vector_index_path);
                loaded_vectors = true;
                std::cout << "✓ Loaded vector index with " << faiss_index.size() << " embeddings" << std::endl;
            } catch (const std::exception& e) {
                std::cerr << "Warning: Could not load vector index: " << e.what() << std::endl;
            }
        }
        
        if (!loaded_vectors) {
            std::cout << "  Starting with empty vector index" << std::endl;
        }
        
        // Initialize BM25 index
        BM25Index bm25_index;
        if (std::filesystem::exists(data_dir + "/bm25.idx")) {
            bm25_index.load(data_dir + "/bm25.idx");
            std::cout << "Loaded existing BM25 index with " << bm25_index.size() << " documents" << std::endl;
        } else {
            std::cout << "Starting with empty BM25 index" << std::endl;
        }
        
        // Initialize thread embedder
        ThreadEmbedder thread_embedder(db, embedder);
        if (std::filesystem::exists(data_dir + "/thread_faiss.index.faiss")) {
            thread_embedder.load(data_dir + "/thread_faiss.index");
            std::cout << "Loaded existing thread index with " << thread_embedder.size() << " threads" << std::endl;
        } else {
            std::cout << "Starting with empty thread index" << std::endl;
        }
        
        // Initialize query router
        QueryRouter query_router;
        
        // Initialize Cohere reranker
        CohereReranker reranker(cohere_key);
        if (reranker.is_available()) {
            std::cout << "✓ Cohere reranker ready for high-accuracy search" << std::endl;
        }
        
        // Create HTTP server
        httplib::Server svr;
        
        // Register handlers
        Handlers handlers(db, embedder, faiss_index, bm25_index, query_router, thread_embedder, reranker, data_dir);
        handlers.register_routes(svr);
        
        std::cout << "Starting server on http://localhost:" << port << std::endl;
        std::cout << "Endpoints:" << std::endl;
        std::cout << "  POST /ingest        - Ingest messages" << std::endl;
        std::cout << "  POST /search        - Search messages (level: message|thread)" << std::endl;
        std::cout << "  POST /build-threads - Build thread index" << std::endl;
        std::cout << "  GET  /thread/:id    - Get thread details" << std::endl;
        std::cout << "  GET  /status        - Get index status" << std::endl;
        
        svr.listen("0.0.0.0", port);
        
    } catch (const std::exception& e) {
        std::cerr << "Error: " << e.what() << std::endl;
        return 1;
    }
    
    return 0;
}

