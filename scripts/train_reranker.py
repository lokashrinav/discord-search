#!/usr/bin/env python3
"""
Train a cross-encoder reranker on labeled Discord data.

Uses sentence-transformers CrossEncoder with fine-tuning.
Exports to ONNX for C++ inference.
"""

import json
import argparse
import random
from pathlib import Path
from typing import List, Dict, Tuple

import torch
import numpy as np
from torch.utils.data import DataLoader
from sentence_transformers import CrossEncoder, InputExample
from sentence_transformers.cross_encoder.evaluation import CECorrelationEvaluator


def load_training_data(path: str) -> List[Dict]:
    """Load labeled training data from JSONL file."""
    examples = []
    with open(path, 'r', encoding='utf-8') as f:
        for line in f:
            examples.append(json.loads(line.strip()))
    return examples


def create_input_examples(data: List[Dict]) -> List[InputExample]:
    """Convert training data to InputExample format."""
    examples = []
    for item in data:
        # Normalize label from 0-2 to 0-1 for cross-encoder
        label = item['label'] / 2.0
        examples.append(InputExample(
            texts=[item['query'], item['document']],
            label=label
        ))
    return examples


def export_to_onnx(model: CrossEncoder, output_path: str, max_length: int = 256):
    """Export cross-encoder to ONNX format."""
    print(f"Exporting model to ONNX: {output_path}")
    
    # Get the underlying model
    transformer = model.model
    tokenizer = model.tokenizer
    
    # Create dummy input (pair of texts)
    dummy_texts = ["Query text", "Document text to score"]
    dummy_input = tokenizer(
        dummy_texts[0],
        dummy_texts[1],
        padding='max_length',
        max_length=max_length,
        truncation=True,
        return_tensors='pt'
    )
    
    # Put model in eval mode
    transformer.eval()
    
    # Export
    torch.onnx.export(
        transformer,
        (dummy_input['input_ids'], dummy_input['attention_mask']),
        output_path,
        input_names=['input_ids', 'attention_mask'],
        output_names=['logits'],
        dynamic_axes={
            'input_ids': {0: 'batch_size', 1: 'sequence_length'},
            'attention_mask': {0: 'batch_size', 1: 'sequence_length'},
            'logits': {0: 'batch_size'}
        },
        opset_version=14
    )
    
    print(f"Model exported to {output_path}")
    
    # Save tokenizer
    tokenizer_path = Path(output_path).parent / "tokenizer"
    tokenizer.save_pretrained(str(tokenizer_path))
    print(f"Tokenizer saved to {tokenizer_path}")


def evaluate_model(model: CrossEncoder, test_data: List[Dict]) -> Dict:
    """Evaluate the model on test data."""
    queries = [d['query'] for d in test_data]
    docs = [d['document'] for d in test_data]
    labels = [d['label'] / 2.0 for d in test_data]  # Normalize to 0-1
    
    # Get predictions
    pairs = list(zip(queries, docs))
    scores = model.predict(pairs)
    
    # Compute metrics
    from scipy.stats import spearmanr, pearsonr
    
    spearman = spearmanr(labels, scores).correlation
    pearson = pearsonr(labels, scores)[0]
    
    # Compute ranking metrics
    # Group by query
    query_groups = {}
    for i, (q, d, l, s) in enumerate(zip(queries, docs, labels, scores)):
        if q not in query_groups:
            query_groups[q] = []
        query_groups[q].append((l, s))
    
    # Compute NDCG@10
    def ndcg_at_k(relevances, scores, k=10):
        # Sort by score
        sorted_by_score = sorted(zip(relevances, scores), key=lambda x: -x[1])[:k]
        
        # DCG
        dcg = sum(r / np.log2(i + 2) for i, (r, s) in enumerate(sorted_by_score))
        
        # Ideal DCG
        ideal = sorted(relevances, reverse=True)[:k]
        idcg = sum(r / np.log2(i + 2) for i, r in enumerate(ideal))
        
        return dcg / idcg if idcg > 0 else 0
    
    ndcg_scores = []
    for q, items in query_groups.items():
        if len(items) > 1:
            labels_q = [x[0] for x in items]
            scores_q = [x[1] for x in items]
            ndcg_scores.append(ndcg_at_k(labels_q, scores_q))
    
    avg_ndcg = np.mean(ndcg_scores) if ndcg_scores else 0
    
    return {
        "spearman": spearman,
        "pearson": pearson,
        "ndcg@10": avg_ndcg
    }


def main():
    parser = argparse.ArgumentParser(description="Train cross-encoder reranker")
    parser.add_argument("--training-data", default="data/reranker_training.jsonl", help="Training data")
    parser.add_argument("--base-model", default="cross-encoder/ms-marco-MiniLM-L-6-v2", help="Base model")
    parser.add_argument("--output-dir", default="models/discord-reranker", help="Output directory")
    parser.add_argument("--epochs", type=int, default=3, help="Training epochs")
    parser.add_argument("--batch-size", type=int, default=16, help="Batch size")
    parser.add_argument("--max-length", type=int, default=256, help="Max sequence length")
    parser.add_argument("--warmup-steps", type=int, default=100, help="Warmup steps")
    parser.add_argument("--eval-split", type=float, default=0.1, help="Evaluation split")
    parser.add_argument("--export-onnx", action="store_true", help="Export to ONNX")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    args = parser.parse_args()
    
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    
    # Load data
    print(f"Loading training data from {args.training_data}...")
    all_data = load_training_data(args.training_data)
    print(f"Loaded {len(all_data)} examples")
    
    # Print label distribution
    label_counts = {0: 0, 1: 0, 2: 0}
    for d in all_data:
        label_counts[d['label']] += 1
    print(f"Label distribution: {label_counts}")
    
    # Split data
    random.shuffle(all_data)
    split_idx = int(len(all_data) * (1 - args.eval_split))
    train_data = all_data[:split_idx]
    eval_data = all_data[split_idx:]
    
    print(f"Train: {len(train_data)}, Eval: {len(eval_data)}")
    
    # Create model
    print(f"Loading base model: {args.base_model}")
    model = CrossEncoder(
        args.base_model,
        num_labels=1,
        max_length=args.max_length
    )
    
    # Create training examples
    train_examples = create_input_examples(train_data)
    
    # Create DataLoader
    train_dataloader = DataLoader(
        train_examples,
        shuffle=True,
        batch_size=args.batch_size
    )
    
    # Create evaluator
    eval_examples = create_input_examples(eval_data)
    evaluator = CECorrelationEvaluator.from_input_examples(
        eval_examples,
        name='discord-reranker-eval'
    )
    
    # Output path
    output_path = Path(args.output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    
    # Train
    print(f"\nTraining for {args.epochs} epochs...")
    model.fit(
        train_dataloader=train_dataloader,
        epochs=args.epochs,
        warmup_steps=args.warmup_steps,
        evaluator=evaluator,
        evaluation_steps=200,
        output_path=str(output_path),
        save_best_model=True,
        show_progress_bar=True
    )
    
    print(f"\nTraining complete. Model saved to {output_path}")
    
    # Final evaluation
    print("\nFinal evaluation:")
    metrics = evaluate_model(model, eval_data)
    print(f"  Spearman: {metrics['spearman']:.4f}")
    print(f"  Pearson: {metrics['pearson']:.4f}")
    print(f"  NDCG@10: {metrics['ndcg@10']:.4f}")
    
    # Export to ONNX
    if args.export_onnx:
        onnx_path = output_path / "model.onnx"
        export_to_onnx(model, str(onnx_path), max_length=args.max_length)
    
    # Test predictions
    print("\nSample predictions:")
    test_pairs = [
        ("how to fix the bug", "I found the issue - it was a null pointer in the handler"),
        ("how to fix the bug", "Anyone want to get lunch?"),
        ("deployment failed", "The CI/CD pipeline is failing on the staging environment"),
    ]
    
    scores = model.predict(test_pairs)
    for (q, d), s in zip(test_pairs, scores):
        print(f"  Query: {q[:50]}")
        print(f"  Doc: {d[:50]}")
        print(f"  Score: {s:.4f}")
        print()


if __name__ == "__main__":
    main()

