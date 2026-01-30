#!/usr/bin/env python3
"""
Generate labeled training data for the reranker using LLM auto-labeling.

This script:
1. Runs search queries against the backend
2. Gets top 100 candidates per query
3. Uses GPT-4 to label relevance (0/1/2)
4. Outputs training data for cross-encoder fine-tuning
"""

import json
import argparse
import random
import time
from pathlib import Path
from typing import List, Dict, Optional

import requests
from openai import OpenAI


def search_backend(query: str, backend_url: str, top_k: int = 100) -> List[Dict]:
    """Run a search query against the backend."""
    try:
        response = requests.post(
            f"{backend_url}/search",
            json={"query": query, "top_k": top_k},
            timeout=30
        )
        response.raise_for_status()
        return response.json().get("results", [])
    except Exception as e:
        print(f"Search error: {e}")
        return []


def label_with_gpt4(client: OpenAI, query: str, document: str, model: str = "gpt-4") -> int:
    """Use GPT-4 to label document relevance to query."""
    prompt = f"""Rate how relevant this Discord message is to the search query.

Query: {query}

Message: {document}

Rate the relevance on a scale of 0-2:
- 0: Not relevant at all
- 1: Somewhat relevant (mentions related topics but doesn't directly answer)
- 2: Highly relevant (directly answers or discusses the query topic)

Respond with ONLY a single number: 0, 1, or 2."""

    try:
        response = client.chat.completions.create(
            model=model,
            messages=[{"role": "user", "content": prompt}],
            max_tokens=5,
            temperature=0
        )
        
        result = response.choices[0].message.content.strip()
        label = int(result)
        return max(0, min(2, label))  # Clamp to 0-2
        
    except Exception as e:
        print(f"GPT-4 labeling error: {e}")
        return 0


def generate_test_queries() -> List[str]:
    """Generate diverse test queries for labeling."""
    return [
        # Technical queries
        "how to fix the bug",
        "deployment failed error",
        "api authentication token",
        "database connection timeout",
        "memory leak issue",
        
        # Conversation queries
        "what was the decision on the feature",
        "who is working on the integration",
        "when is the deadline",
        "meeting notes from last week",
        
        # Specific topic queries
        "react component rendering",
        "docker container setup",
        "kubernetes pod crash",
        "nginx configuration",
        "ssl certificate expired",
        
        # Person-based queries
        "what did alice say about the design",
        "bob's feedback on the proposal",
        
        # Time-based queries
        "discussion from yesterday",
        "last week's updates",
    ]


def main():
    parser = argparse.ArgumentParser(description="Generate labeled reranker training data")
    parser.add_argument("--backend", default="http://localhost:8080", help="Backend URL")
    parser.add_argument("--output", default="data/reranker_training.jsonl", help="Output file")
    parser.add_argument("--queries-file", help="File with custom queries (one per line)")
    parser.add_argument("--candidates-per-query", type=int, default=50, help="Candidates to label per query")
    parser.add_argument("--model", default="gpt-4", help="OpenAI model for labeling")
    parser.add_argument("--max-examples", type=int, default=5000, help="Maximum total examples")
    parser.add_argument("--delay", type=float, default=0.5, help="Delay between API calls")
    args = parser.parse_args()
    
    # Initialize OpenAI client
    client = OpenAI()
    
    # Load or generate queries
    if args.queries_file:
        with open(args.queries_file, 'r') as f:
            queries = [line.strip() for line in f if line.strip()]
    else:
        queries = generate_test_queries()
    
    print(f"Processing {len(queries)} queries...")
    
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    
    examples = []
    
    for i, query in enumerate(queries):
        if len(examples) >= args.max_examples:
            break
            
        print(f"\n[{i+1}/{len(queries)}] Query: {query}")
        
        # Get candidates from backend
        results = search_backend(query, args.backend, top_k=args.candidates_per_query)
        
        if not results:
            print("  No results, skipping...")
            continue
        
        print(f"  Got {len(results)} candidates")
        
        # Label each candidate
        for j, result in enumerate(results[:args.candidates_per_query]):
            if len(examples) >= args.max_examples:
                break
                
            document = result.get("content", "")
            if not document:
                continue
            
            # Label with GPT-4
            label = label_with_gpt4(client, query, document, model=args.model)
            
            examples.append({
                "query": query,
                "document": document[:2000],  # Truncate long documents
                "label": label,
                "message_id": result.get("id"),
                "author": result.get("author_name")
            })
            
            print(f"    [{j+1}] Label: {label}")
            
            time.sleep(args.delay)  # Rate limiting
    
    # Write examples
    with open(output_path, 'w', encoding='utf-8') as f:
        for example in examples:
            f.write(json.dumps(example, ensure_ascii=False) + '\n')
    
    print(f"\nSaved {len(examples)} labeled examples to {args.output}")
    
    # Print label distribution
    label_counts = {0: 0, 1: 0, 2: 0}
    for ex in examples:
        label_counts[ex["label"]] += 1
    
    print("\nLabel distribution:")
    print(f"  0 (not relevant): {label_counts[0]} ({100*label_counts[0]/len(examples):.1f}%)")
    print(f"  1 (somewhat):     {label_counts[1]} ({100*label_counts[1]/len(examples):.1f}%)")
    print(f"  2 (highly):       {label_counts[2]} ({100*label_counts[2]/len(examples):.1f}%)")


if __name__ == "__main__":
    main()

