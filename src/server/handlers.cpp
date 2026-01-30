#include "handlers.hpp"
#include "search/rrf_fusion.hpp"
#include "utils/timer.hpp"
#include <nlohmann/json.hpp>
#include <iostream>
#include <algorithm>
#include <regex>

using json = nlohmann::json;

Handlers::Handlers(SQLiteStore& db,
                   OpenAIEmbedder& embedder,
                   FAISSIndex& faiss_index,
                   BM25Index& bm25_index,
                   QueryRouter& query_router,
                   ThreadEmbedder& thread_embedder,
                   CohereReranker& reranker,
                   const std::string& data_dir)
    : db_(db)
    , embedder_(embedder)
    , faiss_index_(faiss_index)
    , bm25_index_(bm25_index)
    , query_router_(query_router)
    , thread_embedder_(thread_embedder)
    , reranker_(reranker)
    , data_dir_(data_dir)
{
    // Update query router with existing authors
    auto authors = db_.get_all_authors();
    query_router_.update_author_lookup(authors);
}

void Handlers::set_cors_headers(httplib::Response& res) {
    res.set_header("Access-Control-Allow-Origin", "*");
    res.set_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS");
    res.set_header("Access-Control-Allow-Headers", "Content-Type");
}

void Handlers::register_routes(httplib::Server& svr) {
    // CORS preflight
    svr.Options(".*", [this](const httplib::Request&, httplib::Response& res) {
        set_cors_headers(res);
        res.status = 204;
    });
    
    // POST /ingest - Ingest messages
    svr.Post("/ingest", [this](const httplib::Request& req, httplib::Response& res) {
        handle_ingest(req, res);
    });
    
    // POST /search - Search messages
    svr.Post("/search", [this](const httplib::Request& req, httplib::Response& res) {
        handle_search(req, res);
    });
    
    // GET /status - Get index status
    svr.Get("/status", [this](const httplib::Request& req, httplib::Response& res) {
        handle_status(req, res);
    });
    
    // POST /build-threads - Build thread index
    svr.Post("/build-threads", [this](const httplib::Request& req, httplib::Response& res) {
        handle_build_threads(req, res);
    });
    
    // GET /thread/:id - Get thread details
    svr.Get(R"(/thread/(.+))", [this](const httplib::Request& req, httplib::Response& res) {
        handle_get_thread(req, res);
    });
    
    // GET /channel/:id/sync - Get channel sync info for incremental indexing
    svr.Get(R"(/channel/([^/]+)/sync)", [this](const httplib::Request& req, httplib::Response& res) {
        handle_channel_sync_info(req, res);
    });
}

void Handlers::handle_ingest(const httplib::Request& req, httplib::Response& res) {
    set_cors_headers(res);
    Timer total_timer;
    
    try {
        json body = json::parse(req.body);
        
        if (!body.contains("messages") || !body["messages"].is_array()) {
            res.status = 400;
            res.set_content(R"({"error": "Missing or invalid 'messages' array"})", "application/json");
            return;
        }
        
        std::vector<Message> messages;
        std::vector<std::string> contents;
        std::vector<std::string> ids;
        
        for (const auto& msg_json : body["messages"]) {
            Message msg;
            msg.id = msg_json["id"].get<std::string>();
            msg.content = msg_json["content"].get<std::string>();
            msg.author_id = msg_json["author_id"].get<std::string>();
            msg.author_name = msg_json["author_name"].get<std::string>();
            msg.channel_id = msg_json["channel_id"].get<std::string>();
            msg.server_id = msg_json["server_id"].get<std::string>();
            msg.timestamp = msg_json["timestamp"].get<int64_t>();
            
            if (msg_json.contains("reply_to_id") && !msg_json["reply_to_id"].is_null()) {
                msg.reply_to_id = msg_json["reply_to_id"].get<std::string>();
            }
            
            if (msg_json.contains("reaction_count")) {
                msg.reaction_count = msg_json["reaction_count"].get<int>();
            }
            
            if (msg_json.contains("is_pinned")) {
                msg.is_pinned = msg_json["is_pinned"].get<bool>();
            }
            
            // Skip empty messages for embedding
            if (!msg.content.empty()) {
                ids.push_back(msg.id);
                contents.push_back(msg.content);
            }
            
            messages.push_back(msg);
        }
        
        // Store messages in SQLite
        Timer db_timer;
        db_.insert_messages(messages);
        double db_time = db_timer.elapsed_ms();
        PERF_LOG("SQLite insert " << messages.size() << " messages", db_time);
        
        // Generate embeddings and index
        double embed_time = 0;
        int embed_count = 0;
        if (embedder_.is_available() && !contents.empty()) {
            try {
                Timer embed_timer;
                auto embeddings = embedder_.embed_batch(contents);
                embed_time = embed_timer.elapsed_ms();
                embed_count = embeddings.size();
                PERF_LOG("OpenAI embed " << embed_count << " texts", embed_time);
                
                // Store embeddings and add to FAISS
                Timer faiss_timer;
                std::vector<std::pair<std::string, std::vector<float>>> embedding_pairs;
                for (size_t i = 0; i < ids.size(); ++i) {
                    embedding_pairs.emplace_back(ids[i], embeddings[i]);
                }
                db_.insert_embeddings(embedding_pairs);
                
                if (faiss_index_.is_available()) {
                    faiss_index_.add_batch(ids, embeddings);
                    PERF_LOG("FAISS index " << ids.size() << " vectors", faiss_timer.elapsed_ms());
                }
            } catch (const std::exception& e) {
                std::cerr << "Embedding error: " << e.what() << std::endl;
            }
        }
        
        // Add to BM25 index
        Timer bm25_timer;
        bm25_index_.add_batch(ids, contents);
        PERF_LOG("BM25 index " << ids.size() << " docs", bm25_timer.elapsed_ms());
        
        // Update author lookup
        auto authors = db_.get_all_authors();
        query_router_.update_author_lookup(authors);
        
        // Save indices periodically
        save_indices();
        
        double total_time = total_timer.elapsed_ms();
        get_perf_stats().record_ingest(messages.size(), total_time, embed_time, embed_count);
        PERF_LOG("Total ingest " << messages.size() << " messages", total_time);
        
        json response;
        response["success"] = true;
        response["count"] = messages.size();
        response["indexed"] = ids.size();
        response["perf"] = {
            {"total_ms", total_time},
            {"embed_ms", embed_time},
            {"embed_count", embed_count}
        };
        
        res.set_content(response.dump(), "application/json");
        
    } catch (const json::exception& e) {
        res.status = 400;
        json error;
        error["error"] = "Invalid JSON: " + std::string(e.what());
        res.set_content(error.dump(), "application/json");
    } catch (const std::exception& e) {
        res.status = 500;
        json error;
        error["error"] = std::string(e.what());
        res.set_content(error.dump(), "application/json");
    }
}

void Handlers::handle_search(const httplib::Request& req, httplib::Response& res) {
    set_cors_headers(res);
    Timer total_timer;
    double bm25_time = 0, vector_time = 0;
    
    try {
        json body = json::parse(req.body);
        
        if (!body.contains("query") || !body["query"].is_string()) {
            res.status = 400;
            res.set_content(R"({"error": "Missing or invalid 'query' string"})", "application/json");
            return;
        }
        
        std::string query = body["query"].get<std::string>();
        int top_k = body.value("top_k", 20);
        std::string level = body.value("level", "message");  // "message" or "thread"
        bool include_context = body.value("include_context", false);
        int context_before = body.value("context_before", 3);
        int context_after = body.value("context_after", 3);
        
        // Optional server/channel filtering
        std::string filter_server_id = body.value("server_id", "");
        std::string filter_channel_id = body.value("channel_id", "");
        
        // Search mode: 'hybrid' (default), 'semantic', 'keyword'
        std::string search_mode = body.value("search_mode", "hybrid");
        
        // Parse query for intent and entities
        auto parsed = query_router_.parse(query);
        
        json response;
        response["query_info"] = {
            {"intent", IntentClassifier::intent_to_string(parsed.intent)},
            {"search_query", parsed.search_query},
            {"vector_weight", parsed.vector_weight},
            {"bm25_weight", parsed.bm25_weight},
            {"level", level},
            {"search_mode", search_mode}
        };
        
        if (level == "thread") {
            // Thread-level search
            auto thread_results = thread_embedder_.search(
                parsed.search_query.empty() ? query : parsed.search_query, 
                top_k
            );
            
            response["results"] = json::array();
            
            for (const auto& [thread_id, score] : thread_results) {
                auto thread_opt = db_.get_thread(thread_id);
                if (!thread_opt) continue;
                
                auto messages = db_.get_messages_by_thread(thread_id);
                
                json thread_result;
                thread_result["thread_id"] = thread_id;
                thread_result["score"] = score;
                thread_result["message_count"] = messages.size();
                thread_result["channel_id"] = thread_opt->channel_id;
                thread_result["start_time"] = thread_opt->start_time;
                thread_result["end_time"] = thread_opt->end_time;
                
                // Include first few messages as preview
                thread_result["preview"] = json::array();
                for (size_t i = 0; i < std::min(messages.size(), size_t(3)); ++i) {
                    json msg_preview;
                    msg_preview["author_name"] = messages[i].author_name;
                    msg_preview["content"] = messages[i].content.substr(0, 100);
                    thread_result["preview"].push_back(msg_preview);
                }
                
                // Jump URL to first message
                if (!messages.empty()) {
                    thread_result["jump_url"] = "https://discord.com/channels/" + 
                        messages[0].server_id + "/" + messages[0].channel_id + "/" + messages[0].id;
                }
                
                response["results"].push_back(thread_result);
            }
            
        } else {
            // Message-level search (existing logic)
            std::vector<std::pair<std::string, float>> faiss_results;
            std::vector<std::pair<std::string, double>> bm25_results;
            
            // Vector search (only if mode is 'hybrid' or 'semantic')
            if ((search_mode == "hybrid" || search_mode == "semantic") &&
                embedder_.is_available() && faiss_index_.is_available() && faiss_index_.size() > 0) {
                try {
                    Timer vec_timer;
                    auto query_embedding = embedder_.embed_single(parsed.search_query.empty() ? query : parsed.search_query);
                    faiss_results = faiss_index_.search(query_embedding, top_k * 2);
                    vector_time = vec_timer.elapsed_ms();
                } catch (const std::exception& e) {
                    std::cerr << "FAISS search error: " << e.what() << std::endl;
                }
            }
            
            // BM25 search (only if mode is 'hybrid' or 'keyword')
            if ((search_mode == "hybrid" || search_mode == "keyword") && bm25_index_.size() > 0) {
                Timer bm25_timer;
                bm25_results = bm25_index_.search(parsed.search_query.empty() ? query : parsed.search_query, top_k * 2);
                bm25_time = bm25_timer.elapsed_ms();
            }
            
            // Get final results based on search mode
            std::vector<std::pair<std::string, double>> fused;
            
            if (search_mode == "semantic" && !faiss_results.empty()) {
                // Pure semantic mode - use FAISS results directly (cosine similarity scores)
                for (const auto& [id, score] : faiss_results) {
                    fused.emplace_back(id, static_cast<double>(score));
                }
            } else if (search_mode == "keyword" && !bm25_results.empty()) {
                // Pure keyword mode - use BM25 results directly (normalize scores)
                double max_score = bm25_results.empty() ? 1.0 : bm25_results[0].second;
                for (const auto& [id, score] : bm25_results) {
                    fused.emplace_back(id, max_score > 0 ? score / max_score : 0.0);
                }
            } else {
                // Hybrid mode - fuse results using RRF
                fused = rrf::fuse(faiss_results, bm25_results, 60, parsed.vector_weight, parsed.bm25_weight);
            }
            
            // Extract years from query (2020-2030) for boosting
            std::vector<std::string> query_years;
            std::regex year_regex(R"(\b(202[0-9]|2030)\b)");
            std::smatch year_match;
            std::string temp_query = parsed.search_query.empty() ? query : parsed.search_query;
            while (std::regex_search(temp_query, year_match, year_regex)) {
                query_years.push_back(year_match[1].str());
                temp_query = year_match.suffix();
            }
            
            // If years were mentioned, boost messages containing those years
            if (!query_years.empty()) {
                // Get all message IDs to fetch content for year matching
                std::vector<std::string> all_ids;
                for (const auto& [id, score] : fused) {
                    all_ids.push_back(id);
                }
                auto all_messages = db_.get_messages_by_ids(all_ids);
                
                // Build content lookup
                std::unordered_map<std::string, std::string> id_to_content;
                for (const auto& msg : all_messages) {
                    id_to_content[msg.id] = msg.content;
                }
                
                // Boost scores for messages containing queried years
                for (auto& [id, score] : fused) {
                    if (id_to_content.count(id)) {
                        const auto& content = id_to_content[id];
                        for (const auto& year : query_years) {
                            if (content.find(year) != std::string::npos) {
                                // Strong boost for year match - multiply by 2.5
                                score *= 2.5;
                                break;
                            }
                        }
                    }
                }
                
                // Re-sort after boosting
                std::sort(fused.begin(), fused.end(),
                    [](const auto& a, const auto& b) { return a.second > b.second; });
            }
            
            // Get more candidates for reranking (100 for reranker input)
            const int rerank_candidates = 100;
            if (fused.size() > static_cast<size_t>(rerank_candidates)) {
                fused.resize(rerank_candidates);
            }
            
            // Get message IDs from fused results
            std::vector<std::string> result_ids;
            for (const auto& [id, score] : fused) {
                result_ids.push_back(id);
            }
            
            // Lookup messages from SQLite
            auto messages = db_.get_messages_by_ids(result_ids);
            
            // Create a map from ID to message for ordering
            std::unordered_map<std::string, Message> id_to_msg;
            for (const auto& msg : messages) {
                id_to_msg[msg.id] = msg;
            }
            
            // Reorder messages to match fused order
            std::vector<Message> ordered_messages;
            for (const auto& [id, score] : fused) {
                if (id_to_msg.count(id)) {
                    ordered_messages.push_back(id_to_msg[id]);
                }
            }
            messages = std::move(ordered_messages);
            
            // Stage 2: Rerank with Cohere for much better accuracy
            std::unordered_map<std::string, double> score_map;
            if (reranker_.is_available() && !messages.empty()) {
                Timer rerank_timer;
                
                // Prepare document contents for reranking
                std::vector<std::string> documents;
                for (const auto& msg : messages) {
                    // Include author name for context
                    documents.push_back(msg.author_name + ": " + msg.content);
                }
                
                // Get reranked results
                std::string rerank_query = parsed.search_query.empty() ? query : parsed.search_query;
                auto reranked = reranker_.rerank(rerank_query, documents, top_k);
                
                // Reorder messages based on reranking
                std::vector<Message> reranked_messages;
                for (const auto& [idx, score] : reranked) {
                    if (idx < messages.size()) {
                        reranked_messages.push_back(messages[idx]);
                        score_map[messages[idx].id] = score;  // Use reranker score
                    }
                }
                messages = std::move(reranked_messages);
                
                double rerank_time = rerank_timer.elapsed_ms();
                response["rerank_time_ms"] = rerank_time;
                std::cout << "[PERF] Rerank took " << rerank_time << "ms" << std::endl;
            } else {
                // No reranker - use original scores
                for (const auto& [id, score] : fused) {
                    score_map[id] = score;
                }
                // Limit to top_k
                if (messages.size() > static_cast<size_t>(top_k)) {
                    messages.resize(top_k);
                }
            }
            
            // Filter by author if specified
            if (!parsed.author_ids.empty()) {
                messages.erase(std::remove_if(messages.begin(), messages.end(),
                    [&parsed](const Message& m) {
                        return std::find(parsed.author_ids.begin(), parsed.author_ids.end(), 
                                         m.author_id) == parsed.author_ids.end();
                    }), messages.end());
            }
            
            // Filter by time range if specified
            if (parsed.time_start || parsed.time_end) {
                messages.erase(std::remove_if(messages.begin(), messages.end(),
                    [&parsed](const Message& m) {
                        if (parsed.time_start && m.timestamp < *parsed.time_start) return true;
                        if (parsed.time_end && m.timestamp > *parsed.time_end) return true;
                        return false;
                    }), messages.end());
            }
            
            // Filter by server if specified
            if (!filter_server_id.empty()) {
                messages.erase(std::remove_if(messages.begin(), messages.end(),
                    [&filter_server_id](const Message& m) {
                        return m.server_id != filter_server_id;
                    }), messages.end());
            }
            
            // Filter by channel if specified
            if (!filter_channel_id.empty()) {
                messages.erase(std::remove_if(messages.begin(), messages.end(),
                    [&filter_channel_id](const Message& m) {
                        return m.channel_id != filter_channel_id;
                    }), messages.end());
            }
            
            response["results"] = json::array();
            
            for (const auto& msg : messages) {
                json result;
                result["id"] = msg.id;
                result["content"] = msg.content;
                result["author_id"] = msg.author_id;
                result["author_name"] = msg.author_name;
                result["channel_id"] = msg.channel_id;
                result["server_id"] = msg.server_id;
                result["timestamp"] = msg.timestamp;
                result["score"] = score_map[msg.id];
                result["jump_url"] = "https://discord.com/channels/" + msg.server_id + "/" + msg.channel_id + "/" + msg.id;
                
                if (msg.reply_to_id) {
                    result["reply_to_id"] = *msg.reply_to_id;
                }
                
                if (msg.thread_id) {
                    result["thread_id"] = *msg.thread_id;
                }
                
                // Include thread context if requested
                if (include_context && msg.thread_id) {
                    auto context = get_thread_context(msg.id, context_before, context_after);
                    result["context"] = json::array();
                    
                    for (const auto& ctx_msg : context) {
                        json ctx;
                        ctx["id"] = ctx_msg.id;
                        ctx["content"] = ctx_msg.content;
                        ctx["author_name"] = ctx_msg.author_name;
                        ctx["timestamp"] = ctx_msg.timestamp;
                        ctx["is_match"] = (ctx_msg.id == msg.id);
                        result["context"].push_back(ctx);
                    }
                }
                
                response["results"].push_back(result);
            }
            
            // Add performance metrics
            double total_time = total_timer.elapsed_ms();
            int result_count = response["results"].size();
            get_perf_stats().record_search(total_time, bm25_time, vector_time, result_count);
            
            response["perf"] = {
                {"total_ms", total_time},
                {"bm25_ms", bm25_time},
                {"vector_ms", vector_time},
                {"index_size", {
                    {"bm25", bm25_index_.size()},
                    {"vector", faiss_index_.size()}
                }}
            };
            
            PERF_LOG("Search [" << search_mode << "] '" << query.substr(0, 30) << "' -> " << result_count << " results", total_time);
        }
        
        res.set_content(response.dump(), "application/json");
        
    } catch (const json::exception& e) {
        res.status = 400;
        json error;
        error["error"] = "Invalid JSON: " + std::string(e.what());
        res.set_content(error.dump(), "application/json");
    } catch (const std::exception& e) {
        res.status = 500;
        json error;
        error["error"] = std::string(e.what());
        res.set_content(error.dump(), "application/json");
    }
}

void Handlers::handle_status(const httplib::Request& req, httplib::Response& res) {
    set_cors_headers(res);
    
    try {
        auto& stats = get_perf_stats();
        std::lock_guard<std::mutex> lock(stats.mtx);
        
        json response;
        response["messages_count"] = db_.get_message_count();
        response["embeddings_count"] = db_.get_embedding_count();
        response["faiss_index_size"] = faiss_index_.size();
        response["bm25_index_size"] = bm25_index_.size();
        response["bm25_vocabulary_size"] = bm25_index_.vocabulary_size();
        response["thread_count"] = db_.get_thread_count();
        response["thread_index_size"] = thread_embedder_.size();
        response["embedder_available"] = embedder_.is_available();
        response["faiss_available"] = faiss_index_.is_available();
        response["thread_search_available"] = thread_embedder_.is_available();
        
        // Add performance stats
        response["perf"] = {
            {"total_messages_ingested", stats.total_messages_ingested},
            {"total_embeddings_generated", stats.total_embeddings_generated},
            {"total_searches", stats.total_searches},
            {"avg_ingest_ms", stats.total_messages_ingested > 0 ? stats.total_ingest_time_ms / stats.total_messages_ingested : 0},
            {"avg_embed_ms", stats.total_embeddings_generated > 0 ? stats.total_embedding_time_ms / stats.total_embeddings_generated : 0},
            {"avg_search_ms", stats.total_searches > 0 ? stats.total_search_time_ms / stats.total_searches : 0},
            {"avg_bm25_ms", stats.total_searches > 0 ? stats.total_bm25_time_ms / stats.total_searches : 0},
            {"avg_vector_ms", stats.total_searches > 0 ? stats.total_vector_time_ms / stats.total_searches : 0},
            {"last_search_ms", stats.last_search_ms},
            {"last_ingest_ms", stats.last_ingest_ms}
        };
        
        res.set_content(response.dump(), "application/json");
    } catch (const std::exception& e) {
        res.status = 500;
        json error;
        error["error"] = std::string(e.what());
        res.set_content(error.dump(), "application/json");
    }
}

void Handlers::handle_build_threads(const httplib::Request& req, httplib::Response& res) {
    set_cors_headers(res);
    
    try {
        std::cout << "Building thread index (detection + optional embeddings)..." << std::endl;
        thread_embedder_.build_thread_index();
        
        // Save thread index
        thread_embedder_.save(data_dir_ + "/thread_faiss.index");
        
        json response;
        response["success"] = true;
        response["thread_count"] = db_.get_thread_count();
        response["thread_index_size"] = thread_embedder_.size();
        
        res.set_content(response.dump(), "application/json");
        
    } catch (const std::exception& e) {
        res.status = 500;
        json error;
        error["error"] = std::string(e.what());
        res.set_content(error.dump(), "application/json");
    }
}

void Handlers::handle_get_thread(const httplib::Request& req, httplib::Response& res) {
    set_cors_headers(res);
    
    try {
        std::string thread_id = req.matches[1];
        
        auto thread_opt = db_.get_thread(thread_id);
        if (!thread_opt) {
            res.status = 404;
            res.set_content(R"({"error": "Thread not found"})", "application/json");
            return;
        }
        
        auto messages = db_.get_messages_by_thread(thread_id);
        
        json response;
        response["thread_id"] = thread_opt->thread_id;
        response["channel_id"] = thread_opt->channel_id;
        response["start_time"] = thread_opt->start_time;
        response["end_time"] = thread_opt->end_time;
        response["message_count"] = messages.size();
        response["messages"] = json::array();
        
        for (const auto& msg : messages) {
            json msg_json;
            msg_json["id"] = msg.id;
            msg_json["content"] = msg.content;
            msg_json["author_id"] = msg.author_id;
            msg_json["author_name"] = msg.author_name;
            msg_json["timestamp"] = msg.timestamp;
            msg_json["jump_url"] = "https://discord.com/channels/" + msg.server_id + "/" + msg.channel_id + "/" + msg.id;
            
            if (msg.reply_to_id) {
                msg_json["reply_to_id"] = *msg.reply_to_id;
            }
            
            response["messages"].push_back(msg_json);
        }
        
        res.set_content(response.dump(), "application/json");
        
    } catch (const std::exception& e) {
        res.status = 500;
        json error;
        error["error"] = std::string(e.what());
        res.set_content(error.dump(), "application/json");
    }
}

std::vector<Message> Handlers::get_thread_context(const std::string& message_id, int before, int after) {
    auto thread_id_opt = db_.get_message_thread_id(message_id);
    if (!thread_id_opt) {
        return {};
    }
    
    auto all_messages = db_.get_messages_by_thread(*thread_id_opt);
    
    // Find the index of the target message
    size_t target_idx = 0;
    for (size_t i = 0; i < all_messages.size(); ++i) {
        if (all_messages[i].id == message_id) {
            target_idx = i;
            break;
        }
    }
    
    // Extract context window
    size_t start = (target_idx >= static_cast<size_t>(before)) ? target_idx - before : 0;
    size_t end = std::min(target_idx + after + 1, all_messages.size());
    
    return std::vector<Message>(all_messages.begin() + start, all_messages.begin() + end);
}

void Handlers::save_indices() {
    try {
        if (faiss_index_.is_available() && faiss_index_.size() > 0) {
            faiss_index_.save(data_dir_ + "/faiss.index");
        }
        bm25_index_.save(data_dir_ + "/bm25.idx");
        if (thread_embedder_.size() > 0) {
            thread_embedder_.save(data_dir_ + "/thread_faiss.index");
        }
        std::cout << "Indices saved to disk" << std::endl;
    } catch (const std::exception& e) {
        std::cerr << "Failed to save indices: " << e.what() << std::endl;
    }
}

void Handlers::handle_channel_sync_info(const httplib::Request& req, httplib::Response& res) {
    set_cors_headers(res);
    
    try {
        std::string channel_id = req.matches[1];
        
        json response;
        response["channel_id"] = channel_id;
        response["message_count"] = db_.get_channel_message_count(channel_id);
        
        auto latest = db_.get_latest_message_id(channel_id);
        if (latest) {
            response["latest_message_id"] = *latest;
        } else {
            response["latest_message_id"] = nullptr;
        }
        
        auto oldest = db_.get_oldest_message_id(channel_id);
        if (oldest) {
            response["oldest_message_id"] = *oldest;
        } else {
            response["oldest_message_id"] = nullptr;
        }
        
        res.set_content(response.dump(), "application/json");
        
    } catch (const std::exception& e) {
        res.status = 500;
        json error;
        error["error"] = std::string(e.what());
        res.set_content(error.dump(), "application/json");
    }
}
