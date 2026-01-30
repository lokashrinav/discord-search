#!/usr/bin/env python3
"""
Fine-tune an embedding model on Discord data.

Uses sentence-transformers with Multiple Negatives Ranking Loss.
Exports to ONNX for C++ inference.
"""

import json
import argparse
import random
from pathlib import Path
from typing import List, Dict

import torch
from torch.utils.data import DataLoader
from sentence_transformers import SentenceTransformer, InputExample, losses, evaluation
from sentence_transformers.evaluation import EmbeddingSimilarityEvaluator


def load_training_data(path: str) -> List[Dict]:
    """Load training data from JSONL file."""
    examples = []
    with open(path, 'r', encoding='utf-8') as f:
        for line in f:
            examples.append(json.loads(line.strip()))
    return examples


def create_input_examples(data: List[Dict]) -> List[InputExample]:
    """Convert training data to InputExample format for sentence-transformers."""
    examples = []
    for item in data:
        # For MultipleNegativesRankingLoss, we provide (anchor, positive) pairs
        # Negatives are handled in-batch
        examples.append(InputExample(
            texts=[item['query'], item['positive']]
        ))
    return examples


def create_triplet_examples(data: List[Dict]) -> List[InputExample]:
    """Create triplet examples (anchor, positive, negative)."""
    examples = []
    for item in data:
        examples.append(InputExample(
            texts=[item['query'], item['positive'], item['negative']]
        ))
    return examples


def create_eval_data(data: List[Dict], num_samples: int = 1000) -> List[InputExample]:
    """Create evaluation data."""
    samples = random.sample(data, min(num_samples, len(data)))
    
    # Create pairs with similarity scores
    eval_examples = []
    for item in samples:
        # Positive pair (high similarity)
        eval_examples.append(InputExample(
            texts=[item['query'], item['positive']],
            label=0.9
        ))
        # Negative pair (low similarity)
        eval_examples.append(InputExample(
            texts=[item['query'], item['negative']],
            label=0.1
        ))
    
    return eval_examples


def export_to_onnx(model: SentenceTransformer, output_path: str, opset_version: int = 14):
    """Export model to ONNX format."""
    print(f"Exporting model to ONNX: {output_path}")
    
    # Get the underlying transformer model
    transformer = model[0].auto_model
    tokenizer = model.tokenizer
    
    # Create dummy input
    dummy_text = "This is a sample text for ONNX export."
    dummy_input = tokenizer(
        dummy_text,
        padding='max_length',
        max_length=128,
        truncation=True,
        return_tensors='pt'
    )
    
    # Export
    torch.onnx.export(
        transformer,
        (dummy_input['input_ids'], dummy_input['attention_mask']),
        output_path,
        input_names=['input_ids', 'attention_mask'],
        output_names=['last_hidden_state'],
        dynamic_axes={
            'input_ids': {0: 'batch_size', 1: 'sequence_length'},
            'attention_mask': {0: 'batch_size', 1: 'sequence_length'},
            'last_hidden_state': {0: 'batch_size', 1: 'sequence_length'}
        },
        opset_version=opset_version
    )
    
    print(f"Model exported to {output_path}")
    
    # Also save tokenizer config
    tokenizer_path = Path(output_path).parent / "tokenizer"
    tokenizer.save_pretrained(str(tokenizer_path))
    print(f"Tokenizer saved to {tokenizer_path}")


def main():
    parser = argparse.ArgumentParser(description="Fine-tune embedding model on Discord data")
    parser.add_argument("--training-data", default="data/training_pairs.jsonl", help="Training data JSONL")
    parser.add_argument("--base-model", default="BAAI/bge-small-en-v1.5", help="Base model to fine-tune")
    parser.add_argument("--output-dir", default="models/discord-embedder", help="Output directory")
    parser.add_argument("--epochs", type=int, default=3, help="Training epochs")
    parser.add_argument("--batch-size", type=int, default=32, help="Batch size")
    parser.add_argument("--warmup-steps", type=int, default=100, help="Warmup steps")
    parser.add_argument("--eval-split", type=float, default=0.1, help="Evaluation split ratio")
    parser.add_argument("--export-onnx", action="store_true", help="Export to ONNX after training")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    args = parser.parse_args()
    
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    
    # Load data
    print(f"Loading training data from {args.training_data}...")
    all_data = load_training_data(args.training_data)
    print(f"Loaded {len(all_data)} examples")
    
    if len(all_data) < 100:
        print("Warning: Very few training examples. Results may be poor.")
    
    # Split into train/eval
    random.shuffle(all_data)
    split_idx = int(len(all_data) * (1 - args.eval_split))
    train_data = all_data[:split_idx]
    eval_data = all_data[split_idx:]
    
    print(f"Train examples: {len(train_data)}")
    print(f"Eval examples: {len(eval_data)}")
    
    # Load base model
    print(f"Loading base model: {args.base_model}")
    model = SentenceTransformer(args.base_model)
    
    # Create training examples
    train_examples = create_input_examples(train_data)
    
    # Create DataLoader
    train_dataloader = DataLoader(
        train_examples,
        shuffle=True,
        batch_size=args.batch_size
    )
    
    # Use Multiple Negatives Ranking Loss (in-batch negatives)
    train_loss = losses.MultipleNegativesRankingLoss(model)
    
    # Create evaluator
    eval_examples = create_eval_data(eval_data)
    evaluator = EmbeddingSimilarityEvaluator.from_input_examples(
        eval_examples,
        name='discord-eval'
    )
    
    # Train
    print(f"\nStarting training for {args.epochs} epochs...")
    output_path = Path(args.output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    
    model.fit(
        train_objectives=[(train_dataloader, train_loss)],
        epochs=args.epochs,
        warmup_steps=args.warmup_steps,
        evaluator=evaluator,
        evaluation_steps=500,
        output_path=str(output_path),
        save_best_model=True,
        show_progress_bar=True
    )
    
    print(f"\nTraining complete. Model saved to {output_path}")
    
    # Export to ONNX if requested
    if args.export_onnx:
        onnx_path = output_path / "model.onnx"
        export_to_onnx(model, str(onnx_path))
    
    # Test the model
    print("\nTesting trained model...")
    test_sentences = [
        "How do I fix this bug?",
        "I found a solution to the problem",
        "What's for lunch today?"
    ]
    
    embeddings = model.encode(test_sentences)
    
    # Compute similarities
    from sentence_transformers import util
    similarities = util.cos_sim(embeddings, embeddings)
    
    print("\nSimilarity matrix:")
    print(f"  S1: '{test_sentences[0]}'")
    print(f"  S2: '{test_sentences[1]}'")
    print(f"  S3: '{test_sentences[2]}'")
    print(f"\n  S1-S2 similarity: {similarities[0][1]:.4f}")
    print(f"  S1-S3 similarity: {similarities[0][2]:.4f}")
    print(f"  S2-S3 similarity: {similarities[1][2]:.4f}")


if __name__ == "__main__":
    main()

