# Discord Search

A hybrid semantic/keyword search system for Discord messages with thread grouping, custom embeddings, and neural reranking.

## Architecture

```mermaid
flowchart TB
    subgraph browser [Browser]
        US[Tampermonkey Userscript]
        DC[Discord Web App]
    end
    
    subgraph wsl2 [WSL2 Backend]
        HTTP[httplib Server :8080]
        subgraph storage [Storage Layer]
            SQLite[(SQLite DB)]
            FAISS[(FAISS Index)]
            BM25[(BM25 Index)]
            ThreadIdx[(Thread Index)]
        end
        subgraph processing [Processing]
            Embedder[OpenAI/ONNX Embedder]
            Reranker[Cross-Encoder Reranker]
            ThreadDet[Thread Detector]
            RRF[RRF Fusion]
            QU[Query Understanding]
        end
    end
    
    OpenAI[OpenAI API]
    
    US -->|Fetch Messages| DC
    US -->|POST /ingest| HTTP
    US -->|POST /search| HTTP
    HTTP --> SQLite
    HTTP --> FAISS
    HTTP --> BM25
    HTTP --> ThreadIdx
    Embedder -->|embeddings API| OpenAI
```

## Features

### Core Search
- **Hybrid Search**: Combines semantic (FAISS) and keyword (BM25) search using Reciprocal Rank Fusion
- **Query Understanding**: Entity extraction, time parsing, intent classification
- **Thread Grouping**: Automatic conversation detection via reply chains and time proximity
- **Thread-Level Search**: Search for entire conversations, not just individual messages

### Advanced ML
- **Custom Embeddings**: Fine-tune embedding models on your Discord data
- **Neural Reranking**: Cross-encoder reranker for improved relevance
- **Local Inference**: ONNX Runtime support for CPU inference without API calls

### UI
- **Tampermonkey Userscript**: Seamless Discord integration
- **Progress Bar**: Visual feedback during indexing
- **Term Highlighting**: Highlight matching terms in results
- **Thread Context**: Expandable conversation context
- **Settings Panel**: Configure backend URL and search options

## Prerequisites

### WSL2 Setup

```bash
# Install build essentials
sudo apt update
sudo apt install -y build-essential cmake git libssl-dev pkg-config libfaiss-dev

# Clone and bootstrap vcpkg
git clone https://github.com/Microsoft/vcpkg.git ~/vcpkg
~/vcpkg/bootstrap-vcpkg.sh

# Optional: Install ONNX Runtime for local embeddings
sudo apt install -y libonnxruntime-dev
```

### Python (for training custom models)

```bash
pip install -r requirements.txt
```

## Building

```bash
# Navigate to project (in WSL2)
cd /mnt/c/Users/lokas/Discord-Search

# Build
mkdir -p build && cd build
cmake .. -DCMAKE_TOOLCHAIN_FILE=~/vcpkg/scripts/buildsystems/vcpkg.cmake
make -j$(nproc)
```

## Running

```bash
# Set OpenAI API key
export OPENAI_API_KEY="sk-your-key-here"

# Run server
./discord-search
```

## API Endpoints

| Method | Path | Description |
|--------|------|-------------|
| POST | `/ingest` | Ingest messages for indexing |
| POST | `/search` | Search messages (level: message\|thread) |
| POST | `/build-threads` | Build thread index from messages |
| GET | `/thread/:id` | Get thread details and messages |
| GET | `/status` | Get index statistics |

### Search Request

```json
{
  "query": "how to fix the bug",
  "top_k": 20,
  "level": "message",
  "include_context": true,
  "context_before": 3,
  "context_after": 3
}
```

### Search Response

```json
{
  "results": [
    {
      "id": "123456789",
      "content": "I fixed the null pointer bug...",
      "author_name": "Alice",
      "timestamp": 1704067200,
      "score": 0.85,
      "jump_url": "https://discord.com/channels/...",
      "thread_id": "thread_123",
      "context": [
        {"id": "...", "content": "...", "is_match": false},
        {"id": "123456789", "content": "...", "is_match": true},
        {"id": "...", "content": "...", "is_match": false}
      ]
    }
  ],
  "query_info": {
    "intent": "GENERAL",
    "search_query": "how to fix the bug",
    "vector_weight": 1.0,
    "bm25_weight": 1.0
  }
}
```

## Training Custom Models

### 1. Extract Training Data

```bash
python scripts/extract_training_data.py --db data/messages.db --output data/training_pairs.jsonl
```

### 2. Fine-tune Embedding Model

```bash
python scripts/train_embeddings.py \
  --training-data data/training_pairs.jsonl \
  --base-model BAAI/bge-small-en-v1.5 \
  --output-dir models/discord-embedder \
  --epochs 3 \
  --export-onnx
```

### 3. Generate Reranker Training Data

```bash
python scripts/label_reranker_data.py \
  --backend http://localhost:8080 \
  --output data/reranker_training.jsonl
```

### 4. Train Reranker

```bash
python scripts/train_reranker.py \
  --training-data data/reranker_training.jsonl \
  --base-model cross-encoder/ms-marco-MiniLM-L-6-v2 \
  --output-dir models/discord-reranker \
  --export-onnx
```

## Evaluation

```bash
# Create test queries file
python scripts/evaluate.py --create-sample

# Edit data/test_queries.json with your test cases

# Run evaluation
python scripts/evaluate.py --backend http://localhost:8080
```

### Metrics

- **MRR** (Mean Reciprocal Rank): Position of first relevant result
- **Recall@K**: Fraction of relevant results in top K
- **Precision@K**: Fraction of top K that are relevant
- **NDCG@K**: Normalized Discounted Cumulative Gain

## Project Structure

```
Discord-Search/
├── CMakeLists.txt
├── vcpkg.json
├── requirements.txt
├── src/
│   ├── main.cpp
│   ├── db/
│   │   └── sqlite_store.cpp/hpp
│   ├── embeddings/
│   │   ├── openai_client.cpp/hpp
│   │   ├── onnx_embedder.cpp/hpp
│   │   └── tokenizer.cpp/hpp
│   ├── search/
│   │   ├── faiss_index.cpp/hpp
│   │   ├── bm25_index.cpp/hpp
│   │   ├── rrf_fusion.hpp
│   │   └── query_cache.hpp
│   ├── threads/
│   │   ├── thread_detector.cpp/hpp
│   │   └── thread_embedder.cpp/hpp
│   ├── reranker/
│   │   └── cross_encoder.cpp/hpp
│   ├── query/
│   │   ├── entity_extractor.cpp/hpp
│   │   ├── time_parser.cpp/hpp
│   │   ├── intent_classifier.cpp/hpp
│   │   └── query_router.cpp/hpp
│   └── server/
│       └── handlers.cpp/hpp
├── scripts/
│   ├── extract_training_data.py
│   ├── train_embeddings.py
│   ├── label_reranker_data.py
│   ├── train_reranker.py
│   └── evaluate.py
├── userscript/
│   └── discord-search.user.js
├── models/
│   ├── discord-embedder/
│   └── discord-reranker/
└── data/
    ├── messages.db
    ├── training_pairs.jsonl
    └── test_queries.json
```

## Performance

| Operation | Latency |
|-----------|---------|
| Message embedding (OpenAI) | ~100ms per batch of 100 |
| Message embedding (ONNX local) | ~10ms per batch of 100 |
| FAISS search (100k vectors) | <5ms |
| BM25 search (100k docs) | <10ms |
| RRF fusion | <1ms |
| Reranking (100 candidates) | ~50ms (ONNX) |

## Future Improvements

- [ ] IVF index for FAISS with >100k messages
- [ ] Incremental thread detection on ingest
- [ ] Multi-server search federation
- [ ] Attachment/image search via CLIP
- [ ] Query auto-completion
- [ ] Saved searches and alerts

## License

MIT
