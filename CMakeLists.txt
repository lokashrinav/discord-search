cmake_minimum_required(VERSION 3.16)
project(discord-search VERSION 0.2.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

# Find SQLite3
find_path(SQLITE3_INCLUDE_DIR sqlite3.h PATHS /usr/include)
find_library(SQLITE3_LIBRARY sqlite3 PATHS /usr/lib /usr/lib/x86_64-linux-gnu /usr/lib/aarch64-linux-gnu)
if(NOT SQLITE3_INCLUDE_DIR OR NOT SQLITE3_LIBRARY)
    message(FATAL_ERROR "SQLite3 not found. Install with: sudo apt install libsqlite3-dev")
endif()
message(STATUS "Found SQLite3: ${SQLITE3_LIBRARY}")

# Find CURL
find_path(CURL_INCLUDE_DIR curl/curl.h PATHS /usr/include)
find_library(CURL_LIBRARY curl PATHS /usr/lib /usr/lib/x86_64-linux-gnu /usr/lib/aarch64-linux-gnu)
if(NOT CURL_INCLUDE_DIR OR NOT CURL_LIBRARY)
    message(FATAL_ERROR "CURL not found. Install with: sudo apt install libcurl4-openssl-dev")
endif()
message(STATUS "Found CURL: ${CURL_LIBRARY}")

# Find FAISS (optional)
find_path(FAISS_INCLUDE_DIR faiss/IndexFlat.h PATHS /usr/include /usr/local/include)
find_library(FAISS_LIBRARY faiss PATHS /usr/lib /usr/local/lib /usr/lib/x86_64-linux-gnu /usr/lib/aarch64-linux-gnu)
if(FAISS_INCLUDE_DIR AND FAISS_LIBRARY)
    set(FAISS_FOUND TRUE)
    message(STATUS "Found FAISS: ${FAISS_LIBRARY}")
else()
    set(FAISS_FOUND FALSE)
    message(STATUS "FAISS not found - vector search disabled")
endif()

# Find ONNX Runtime (optional)
find_path(ONNXRUNTIME_INCLUDE_DIR onnxruntime_cxx_api.h
    PATHS /usr/include /usr/local/include
    PATH_SUFFIXES onnxruntime/core/session
)
find_library(ONNXRUNTIME_LIBRARY onnxruntime PATHS /usr/lib /usr/local/lib)
if(ONNXRUNTIME_INCLUDE_DIR AND ONNXRUNTIME_LIBRARY)
    set(ONNX_FOUND TRUE)
    message(STATUS "Found ONNX Runtime: ${ONNXRUNTIME_LIBRARY}")
else()
    set(ONNX_FOUND FALSE)
    message(STATUS "ONNX Runtime not found - local inference disabled")
endif()

# Source files
set(SOURCES
    src/main.cpp
    src/db/sqlite_store.cpp
    src/embeddings/openai_client.cpp
    src/embeddings/tokenizer.cpp
    src/embeddings/onnx_embedder.cpp
    src/search/faiss_index.cpp
    src/search/bm25_index.cpp
    src/server/handlers.cpp
    src/query/entity_extractor.cpp
    src/query/time_parser.cpp
    src/query/intent_classifier.cpp
    src/query/query_router.cpp
    src/threads/thread_detector.cpp
    src/threads/thread_embedder.cpp
    src/reranker/cross_encoder.cpp
    src/reranker/cohere_reranker.cpp
)

add_executable(discord-search ${SOURCES})

# Include directories - use local headers
target_include_directories(discord-search PRIVATE
    ${CMAKE_SOURCE_DIR}/src
    ${CMAKE_SOURCE_DIR}/external
    ${SQLITE3_INCLUDE_DIR}
    ${CURL_INCLUDE_DIR}
)

if(FAISS_FOUND)
    target_include_directories(discord-search PRIVATE ${FAISS_INCLUDE_DIR})
    target_compile_definitions(discord-search PRIVATE HAVE_FAISS=1)
endif()

if(ONNX_FOUND)
    target_include_directories(discord-search PRIVATE ${ONNXRUNTIME_INCLUDE_DIR})
    target_compile_definitions(discord-search PRIVATE HAVE_ONNX=1)
endif()

# Link libraries
target_link_libraries(discord-search PRIVATE
    ${SQLITE3_LIBRARY}
    ${CURL_LIBRARY}
    pthread
)

if(FAISS_FOUND)
    target_link_libraries(discord-search PRIVATE ${FAISS_LIBRARY})
endif()

if(ONNX_FOUND)
    target_link_libraries(discord-search PRIVATE ${ONNXRUNTIME_LIBRARY})
endif()

# OpenMP (optional)
find_package(OpenMP QUIET)
if(OpenMP_CXX_FOUND)
    target_link_libraries(discord-search PRIVATE OpenMP::OpenMP_CXX)
    message(STATUS "OpenMP enabled")
endif()
