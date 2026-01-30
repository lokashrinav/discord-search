#!/usr/bin/env python3
"""
Evaluation framework for Discord Search.

Computes:
- MRR (Mean Reciprocal Rank)
- Recall@K
- Precision@K

Compares different search strategies:
- BM25 only
- Vector only
- Hybrid
- Hybrid + Reranker
"""

import json
import argparse
import random
from pathlib import Path
from typing import List, Dict, Set, Tuple
from dataclasses import dataclass

import requests
import numpy as np


@dataclass
class TestQuery:
    query: str
    relevant_ids: Set[str]
    description: str = ""


def load_test_queries(path: str) -> List[TestQuery]:
    """Load test queries with ground truth from JSON file."""
    with open(path, 'r') as f:
        data = json.load(f)
    
    queries = []
    for item in data:
        queries.append(TestQuery(
            query=item['query'],
            relevant_ids=set(item['relevant_ids']),
            description=item.get('description', '')
        ))
    
    return queries


def search(query: str, backend_url: str, level: str = "message", 
           use_reranker: bool = False, top_k: int = 100) -> List[str]:
    """Run a search query and return list of result IDs in order."""
    try:
        response = requests.post(
            f"{backend_url}/search",
            json={
                "query": query,
                "level": level,
                "top_k": top_k,
                "use_reranker": use_reranker
            },
            timeout=30
        )
        response.raise_for_status()
        results = response.json().get("results", [])
        return [r["id"] for r in results]
    except Exception as e:
        print(f"Search error: {e}")
        return []


def reciprocal_rank(result_ids: List[str], relevant_ids: Set[str]) -> float:
    """Calculate reciprocal rank (1/rank of first relevant result)."""
    for i, rid in enumerate(result_ids):
        if rid in relevant_ids:
            return 1.0 / (i + 1)
    return 0.0


def precision_at_k(result_ids: List[str], relevant_ids: Set[str], k: int) -> float:
    """Calculate precision@K."""
    if k == 0:
        return 0.0
    
    top_k = result_ids[:k]
    relevant_in_top_k = sum(1 for rid in top_k if rid in relevant_ids)
    return relevant_in_top_k / k


def recall_at_k(result_ids: List[str], relevant_ids: Set[str], k: int) -> float:
    """Calculate recall@K."""
    if not relevant_ids:
        return 0.0
    
    top_k = result_ids[:k]
    relevant_in_top_k = sum(1 for rid in top_k if rid in relevant_ids)
    return relevant_in_top_k / len(relevant_ids)


def dcg_at_k(result_ids: List[str], relevant_ids: Set[str], k: int) -> float:
    """Calculate DCG@K (Discounted Cumulative Gain)."""
    dcg = 0.0
    for i, rid in enumerate(result_ids[:k]):
        if rid in relevant_ids:
            dcg += 1.0 / np.log2(i + 2)  # +2 because positions are 1-indexed
    return dcg


def ndcg_at_k(result_ids: List[str], relevant_ids: Set[str], k: int) -> float:
    """Calculate NDCG@K (Normalized DCG)."""
    dcg = dcg_at_k(result_ids, relevant_ids, k)
    
    # Ideal DCG: all relevant results at top
    ideal_k = min(len(relevant_ids), k)
    idcg = sum(1.0 / np.log2(i + 2) for i in range(ideal_k))
    
    return dcg / idcg if idcg > 0 else 0.0


def evaluate_search_method(
    test_queries: List[TestQuery],
    backend_url: str,
    method_name: str,
    level: str = "message",
    use_reranker: bool = False,
    ks: List[int] = [5, 10, 20]
) -> Dict:
    """Evaluate a search method on all test queries."""
    
    results = {
        "method": method_name,
        "num_queries": len(test_queries),
        "mrr": 0.0,
        "metrics": {}
    }
    
    for k in ks:
        results["metrics"][f"precision@{k}"] = 0.0
        results["metrics"][f"recall@{k}"] = 0.0
        results["metrics"][f"ndcg@{k}"] = 0.0
    
    for query in test_queries:
        result_ids = search(query.query, backend_url, level, use_reranker)
        
        # MRR
        results["mrr"] += reciprocal_rank(result_ids, query.relevant_ids)
        
        # P@K, R@K, NDCG@K
        for k in ks:
            results["metrics"][f"precision@{k}"] += precision_at_k(result_ids, query.relevant_ids, k)
            results["metrics"][f"recall@{k}"] += recall_at_k(result_ids, query.relevant_ids, k)
            results["metrics"][f"ndcg@{k}"] += ndcg_at_k(result_ids, query.relevant_ids, k)
    
    # Average
    n = len(test_queries)
    results["mrr"] /= n
    for key in results["metrics"]:
        results["metrics"][key] /= n
    
    return results


def create_sample_test_queries(output_path: str):
    """Create a sample test queries file."""
    sample = [
        {
            "query": "how to fix the bug",
            "relevant_ids": ["msg_001", "msg_002"],
            "description": "Looking for bug fix discussions"
        },
        {
            "query": "deployment failed",
            "relevant_ids": ["msg_003"],
            "description": "Deployment issues"
        },
        {
            "query": "meeting notes",
            "relevant_ids": ["msg_004", "msg_005", "msg_006"],
            "description": "Weekly meeting notes"
        }
    ]
    
    with open(output_path, 'w') as f:
        json.dump(sample, f, indent=2)
    
    print(f"Created sample test queries at {output_path}")
    print("Please edit this file to add your actual test queries and relevant message IDs.")


def print_results(results: List[Dict]):
    """Pretty print evaluation results."""
    print("\n" + "="*60)
    print("EVALUATION RESULTS")
    print("="*60)
    
    # Header
    methods = [r["method"] for r in results]
    print(f"\n{'Metric':<20} " + " ".join(f"{m:>15}" for m in methods))
    print("-"*60)
    
    # MRR
    print(f"{'MRR':<20} " + " ".join(f"{r['mrr']:>15.4f}" for r in results))
    
    # Other metrics
    if results:
        for key in sorted(results[0]["metrics"].keys()):
            print(f"{key:<20} " + " ".join(f"{r['metrics'][key]:>15.4f}" for r in results))
    
    print("="*60)
    
    # Best method
    best = max(results, key=lambda r: r["mrr"])
    print(f"\nBest method by MRR: {best['method']} ({best['mrr']:.4f})")


def main():
    parser = argparse.ArgumentParser(description="Evaluate Discord Search")
    parser.add_argument("--backend", default="http://localhost:8080", help="Backend URL")
    parser.add_argument("--test-queries", default="data/test_queries.json", help="Test queries file")
    parser.add_argument("--create-sample", action="store_true", help="Create sample test queries file")
    parser.add_argument("--ks", nargs="+", type=int, default=[5, 10, 20], help="K values for metrics")
    args = parser.parse_args()
    
    if args.create_sample:
        create_sample_test_queries(args.test_queries)
        return
    
    # Load test queries
    test_path = Path(args.test_queries)
    if not test_path.exists():
        print(f"Test queries file not found: {args.test_queries}")
        print("Run with --create-sample to create a sample file.")
        return
    
    test_queries = load_test_queries(args.test_queries)
    print(f"Loaded {len(test_queries)} test queries")
    
    results = []
    
    # Evaluate different methods
    print("\nEvaluating Hybrid Search...")
    results.append(evaluate_search_method(
        test_queries, args.backend, "Hybrid",
        level="message", use_reranker=False, ks=args.ks
    ))
    
    print("Evaluating Hybrid + Reranker...")
    results.append(evaluate_search_method(
        test_queries, args.backend, "Hybrid+Reranker",
        level="message", use_reranker=True, ks=args.ks
    ))
    
    print("Evaluating Thread Search...")
    results.append(evaluate_search_method(
        test_queries, args.backend, "Thread",
        level="thread", use_reranker=False, ks=args.ks
    ))
    
    # Print results
    print_results(results)
    
    # Save results
    output_path = Path("data/evaluation_results.json")
    with open(output_path, 'w') as f:
        json.dump(results, f, indent=2)
    print(f"\nResults saved to {output_path}")


if __name__ == "__main__":
    main()

