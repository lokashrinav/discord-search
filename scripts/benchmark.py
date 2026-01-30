#!/usr/bin/env python3
"""
Discord Search Benchmarking Suite
Test the system's capabilities for:
1. Keyword search performance (BM25)
2. Vector search performance (semantic)
3. Hybrid search with reranking
4. Latency under load
5. Accuracy metrics
"""

import requests
import time
import statistics
import json
import random
import string
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import List, Dict, Tuple
import sys

BACKEND_URL = "http://localhost:8080"

# Test queries for different scenarios
TEST_QUERIES = [
    # Exact keyword matches
    "chess tournament",
    "USACO schedule",
    "competitive programming",
    "algorithm problem",
    
    # Semantic/conceptual queries  
    "how to get better at coding",
    "tips for improving chess rating",
    "best way to learn algorithms",
    "career advice for programmers",
    
    # Natural language queries (filler words)
    "find me nearby chess tournaments",
    "show me messages about coding interviews",
    "where can I learn competitive programming",
    "what is the best chess opening",
    
    # Short queries
    "chess",
    "code",
    "help",
    
    # Long/complex queries
    "I'm looking for resources to prepare for technical interviews at FAANG companies",
    "anyone have recommendations for chess books that helped them reach 2000 rating",
]


def get_status() -> Dict:
    """Get current index status"""
    try:
        resp = requests.get(f"{BACKEND_URL}/status", timeout=10)
        return resp.json()
    except Exception as e:
        print(f"Error getting status: {e}")
        return {}


def search(query: str, mode: str = "hybrid", top_k: int = 20) -> Tuple[Dict, float]:
    """Execute search and return results with latency"""
    start = time.perf_counter()
    try:
        resp = requests.post(
            f"{BACKEND_URL}/search",
            json={"query": query, "search_mode": mode, "top_k": top_k},
            timeout=30
        )
        latency = (time.perf_counter() - start) * 1000  # ms
        return resp.json(), latency
    except Exception as e:
        latency = (time.perf_counter() - start) * 1000
        return {"error": str(e)}, latency


def benchmark_latency(queries: List[str], mode: str, runs: int = 3) -> Dict:
    """Benchmark latency for a set of queries"""
    latencies = []
    
    for query in queries:
        for _ in range(runs):
            _, latency = search(query, mode)
            latencies.append(latency)
    
    return {
        "mode": mode,
        "queries": len(queries),
        "runs_per_query": runs,
        "total_searches": len(latencies),
        "min_ms": round(min(latencies), 2),
        "max_ms": round(max(latencies), 2),
        "mean_ms": round(statistics.mean(latencies), 2),
        "median_ms": round(statistics.median(latencies), 2),
        "p95_ms": round(sorted(latencies)[int(len(latencies) * 0.95)], 2),
        "p99_ms": round(sorted(latencies)[int(len(latencies) * 0.99)], 2) if len(latencies) >= 100 else "N/A",
    }


def benchmark_throughput(duration_seconds: int = 10, concurrency: int = 10) -> Dict:
    """Measure queries per second under load"""
    queries_completed = 0
    errors = 0
    latencies = []
    
    start_time = time.perf_counter()
    end_time = start_time + duration_seconds
    
    def run_query():
        nonlocal queries_completed, errors
        query = random.choice(TEST_QUERIES)
        try:
            _, latency = search(query)
            return latency, None
        except Exception as e:
            return None, str(e)
    
    with ThreadPoolExecutor(max_workers=concurrency) as executor:
        futures = []
        while time.perf_counter() < end_time:
            if len(futures) < concurrency * 2:
                futures.append(executor.submit(run_query))
            
            # Collect completed futures
            done = [f for f in futures if f.done()]
            for f in done:
                latency, error = f.result()
                if error:
                    errors += 1
                else:
                    queries_completed += 1
                    latencies.append(latency)
                futures.remove(f)
    
    elapsed = time.perf_counter() - start_time
    
    return {
        "duration_seconds": round(elapsed, 2),
        "concurrency": concurrency,
        "queries_completed": queries_completed,
        "errors": errors,
        "qps": round(queries_completed / elapsed, 2),
        "avg_latency_ms": round(statistics.mean(latencies), 2) if latencies else 0,
    }


def benchmark_accuracy(queries: List[Tuple[str, List[str]]]) -> Dict:
    """
    Test accuracy with known relevant results
    queries: list of (query, [expected_keywords_in_results])
    """
    hits = 0
    total = 0
    
    for query, expected_keywords in queries:
        results, _ = search(query)
        if "results" not in results:
            continue
        
        # Check if any result contains expected keywords
        for result in results.get("results", [])[:5]:  # Check top 5
            content = result.get("content", "").lower()
            for keyword in expected_keywords:
                if keyword.lower() in content:
                    hits += 1
                    break
            total += 1
    
    return {
        "queries_tested": len(queries),
        "results_checked": total,
        "hits": hits,
        "accuracy": round(hits / total * 100, 2) if total > 0 else 0,
    }


def benchmark_scale_simulation(target_docs: int = 1_000_000) -> Dict:
    """
    Simulate performance at scale based on current metrics
    Uses O(log n) for vector search, O(n) for BM25 to project
    """
    status = get_status()
    current_docs = status.get("total_messages", 0)
    
    if current_docs == 0:
        return {"error": "No documents indexed"}
    
    # Get current performance
    _, current_latency = search("test query")
    
    # Vector search scales as O(log n) with proper indexing
    # BM25 scales as O(n) but with optimizations can be O(log n)
    scale_factor = target_docs / current_docs if current_docs > 0 else 1
    
    # Projections (conservative estimates)
    projected_vector_ms = current_latency * (1 + 0.1 * (scale_factor ** 0.3))  # Near-constant with HNSW
    projected_bm25_ms = current_latency * (scale_factor ** 0.5)  # Sublinear with inverted index
    
    return {
        "current_docs": current_docs,
        "target_docs": target_docs,
        "scale_factor": round(scale_factor, 2),
        "current_latency_ms": round(current_latency, 2),
        "projected_vector_search_ms": round(projected_vector_ms, 2),
        "projected_bm25_search_ms": round(projected_bm25_ms, 2),
        "note": "Vector search with HNSW scales O(log n), BM25 with inverted index scales O(sqrt n)"
    }


def run_full_benchmark():
    """Run complete benchmark suite"""
    print("=" * 60)
    print("DISCORD SEARCH BENCHMARK SUITE")
    print("=" * 60)
    
    # 1. System Status
    print("\n[*] SYSTEM STATUS")
    print("-" * 40)
    status = get_status()
    total_msgs = status.get('total_messages', 0)
    vec_size = status.get('vector_index_size', 0)
    bm25_size = status.get('bm25_index_size', 0)
    print(f"  Total Messages: {total_msgs:,}")
    print(f"  Vector Index Size: {vec_size:,}")
    print(f"  BM25 Index Size: {bm25_size:,}")
    print(f"  Embedder Available: {status.get('embedder_available', False)}")
    
    # 2. Latency by Search Mode
    print("\n[*] LATENCY BENCHMARKS")
    print("-" * 40)
    
    for mode in ["keyword", "semantic", "hybrid"]:
        print(f"\n  {mode.upper()} Mode:")
        results = benchmark_latency(TEST_QUERIES[:5], mode, runs=3)
        print(f"    Mean: {results['mean_ms']:.1f}ms")
        print(f"    Median: {results['median_ms']:.1f}ms")
        print(f"    P95: {results['p95_ms']:.1f}ms")
        print(f"    Min/Max: {results['min_ms']:.1f}ms / {results['max_ms']:.1f}ms")
    
    # 3. Throughput
    print("\n[*] THROUGHPUT BENCHMARK")
    print("-" * 40)
    print("  Running 10-second stress test...")
    throughput = benchmark_throughput(duration_seconds=10, concurrency=5)
    print(f"  Queries/Second: {throughput['qps']:.1f} QPS")
    print(f"  Avg Latency Under Load: {throughput['avg_latency_ms']:.1f}ms")
    print(f"  Total Queries: {throughput['queries_completed']}")
    print(f"  Errors: {throughput['errors']}")
    
    # 4. Accuracy
    print("\n[*] ACCURACY BENCHMARK")
    print("-" * 40)
    accuracy_tests = [
        ("nearby chess tournaments", ["tournament", "chess", "nearby"]),
        ("coding interview tips", ["interview", "code", "tip"]),
        ("algorithm problems", ["algorithm", "problem", "leetcode"]),
    ]
    accuracy = benchmark_accuracy(accuracy_tests)
    print(f"  Accuracy (keywords in top-5): {accuracy['accuracy']:.1f}%")
    
    # 5. Scale Projections
    print("\n[*] SCALE PROJECTIONS")
    print("-" * 40)
    
    for target in [10_000, 100_000, 1_000_000, 10_000_000, 100_000_000, 1_000_000_000]:
        proj = benchmark_scale_simulation(target)
        if "error" not in proj:
            print(f"  At {target:>13,} docs: ~{proj['projected_vector_search_ms']:.0f}ms (vector)")
    
    # 6. Comparison to Industry
    print("\n[*] COMPARISON TO INDUSTRY STANDARDS")
    print("-" * 40)
    
    current_latency = benchmark_latency(TEST_QUERIES[:3], "hybrid", runs=1)['mean_ms']
    
    print(f"  Your System:")
    print(f"    - Latency: {current_latency:.0f}ms")
    print(f"    - Index Size: {status.get('total_messages', 0):,} documents")
    
    print(f"\n  Google Search (for reference):")
    print(f"    - Latency: ~200-400ms (full page)")
    print(f"    - Index Size: ~100 billion pages")
    
    print(f"\n  Elasticsearch (typical):")
    print(f"    - Latency: 10-100ms")
    print(f"    - Index Size: millions to billions")
    
    print(f"\n  Pinecone (managed vector DB):")
    print(f"    - Latency: 10-50ms")
    print(f"    - Index Size: billions of vectors")
    
    # Calculate efficiency score
    docs = status.get('total_messages', 1)
    efficiency = (1000 / current_latency) * (docs / 1000)  # Arbitrary metric
    print(f"\n  [+] Efficiency Score: {efficiency:.1f}")
    print(f"     (Higher is better: QPS x documents / 1000)")
    
    print("\n" + "=" * 60)
    print("BENCHMARK COMPLETE")
    print("=" * 60)


if __name__ == "__main__":
    run_full_benchmark()

