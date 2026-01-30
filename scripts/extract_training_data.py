#!/usr/bin/env python3
"""
Extract training data for custom embedding model from Discord messages.

This script connects to the SQLite database and extracts:
- Positive pairs: (message, reply), (message, quoter)
- Negative pairs: random messages from different channels/times

Output: JSONL file with {"query": "...", "positive": "...", "negative": "..."}
"""

import sqlite3
import json
import random
import argparse
from pathlib import Path
from typing import List, Tuple, Dict
from dataclasses import dataclass
from collections import defaultdict


@dataclass
class Message:
    id: str
    content: str
    author_id: str
    author_name: str
    channel_id: str
    server_id: str
    timestamp: int
    reply_to_id: str = None


def load_messages(db_path: str) -> List[Message]:
    """Load all messages from the database."""
    conn = sqlite3.connect(db_path)
    cursor = conn.cursor()
    
    cursor.execute("""
        SELECT id, content, author_id, author_name, channel_id, server_id, timestamp, reply_to_id
        FROM messages
        WHERE content != ''
        ORDER BY timestamp ASC
    """)
    
    messages = []
    for row in cursor.fetchall():
        messages.append(Message(
            id=row[0],
            content=row[1],
            author_id=row[2],
            author_name=row[3],
            channel_id=row[4],
            server_id=row[5],
            timestamp=row[6],
            reply_to_id=row[7]
        ))
    
    conn.close()
    return messages


def build_indices(messages: List[Message]) -> Tuple[Dict, Dict, Dict]:
    """Build lookup indices for messages."""
    id_to_msg = {m.id: m for m in messages}
    channel_to_msgs = defaultdict(list)
    
    for m in messages:
        channel_to_msgs[m.channel_id].append(m)
    
    # Build reply chains
    reply_to_msg = {}  # reply_to_id -> list of messages that replied
    for m in messages:
        if m.reply_to_id:
            if m.reply_to_id not in reply_to_msg:
                reply_to_msg[m.reply_to_id] = []
            reply_to_msg[m.reply_to_id].append(m)
    
    return id_to_msg, channel_to_msgs, reply_to_msg


def extract_positive_pairs(messages: List[Message], id_to_msg: Dict, reply_to_msg: Dict) -> List[Tuple[str, str]]:
    """Extract positive pairs from reply relationships."""
    positive_pairs = []
    
    for msg in messages:
        # If this message is a reply, pair it with the original
        if msg.reply_to_id and msg.reply_to_id in id_to_msg:
            original = id_to_msg[msg.reply_to_id]
            if original.content and msg.content:
                # Original message is the "query", reply is the "positive"
                positive_pairs.append((original.content, msg.content))
                # Also add reverse: reply as query, original as positive
                positive_pairs.append((msg.content, original.content))
        
        # If this message has replies, pair with them
        if msg.id in reply_to_msg:
            for reply in reply_to_msg[msg.id]:
                if msg.content and reply.content:
                    positive_pairs.append((msg.content, reply.content))
    
    return positive_pairs


def extract_negative_samples(messages: List[Message], channel_to_msgs: Dict, num_negatives: int = 5) -> Dict[str, List[str]]:
    """Get negative samples for each message (from different channels/times)."""
    negative_samples = {}
    all_contents = [m.content for m in messages if m.content]
    
    for msg in messages:
        if not msg.content:
            continue
        
        negatives = []
        attempts = 0
        max_attempts = num_negatives * 10
        
        while len(negatives) < num_negatives and attempts < max_attempts:
            attempts += 1
            candidate = random.choice(all_contents)
            
            # Skip if same content or too similar
            if candidate == msg.content:
                continue
            
            # Prefer messages from different channels
            negatives.append(candidate)
        
        negative_samples[msg.id] = negatives
    
    return negative_samples


def create_training_examples(
    positive_pairs: List[Tuple[str, str]], 
    messages: List[Message],
    negative_samples: Dict[str, List[str]],
    max_examples: int = 100000
) -> List[Dict]:
    """Create training examples with query, positive, and negative."""
    examples = []
    id_to_msg = {m.id: m for m in messages}
    
    for query, positive in positive_pairs:
        if len(examples) >= max_examples:
            break
        
        # Find a negative that's different from both query and positive
        negative = None
        for _ in range(10):
            candidate = random.choice([m.content for m in messages if m.content])
            if candidate != query and candidate != positive:
                negative = candidate
                break
        
        if negative:
            examples.append({
                "query": query[:2000],  # Truncate long messages
                "positive": positive[:2000],
                "negative": negative[:2000]
            })
    
    return examples


def main():
    parser = argparse.ArgumentParser(description="Extract training data for custom embeddings")
    parser.add_argument("--db", default="data/messages.db", help="Path to SQLite database")
    parser.add_argument("--output", default="data/training_pairs.jsonl", help="Output JSONL file")
    parser.add_argument("--max-examples", type=int, default=50000, help="Maximum training examples")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    args = parser.parse_args()
    
    random.seed(args.seed)
    
    print(f"Loading messages from {args.db}...")
    messages = load_messages(args.db)
    print(f"Loaded {len(messages)} messages")
    
    if len(messages) < 100:
        print("Warning: Very few messages. Need more data for effective training.")
    
    print("Building indices...")
    id_to_msg, channel_to_msgs, reply_to_msg = build_indices(messages)
    
    print("Extracting positive pairs from reply relationships...")
    positive_pairs = extract_positive_pairs(messages, id_to_msg, reply_to_msg)
    print(f"Found {len(positive_pairs)} positive pairs")
    
    print("Generating negative samples...")
    negative_samples = extract_negative_samples(messages, channel_to_msgs)
    
    print("Creating training examples...")
    examples = create_training_examples(
        positive_pairs, 
        messages, 
        negative_samples,
        max_examples=args.max_examples
    )
    print(f"Created {len(examples)} training examples")
    
    # Write to JSONL
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    
    with open(output_path, 'w', encoding='utf-8') as f:
        for example in examples:
            f.write(json.dumps(example, ensure_ascii=False) + '\n')
    
    print(f"Saved training data to {args.output}")
    
    # Print statistics
    print("\nStatistics:")
    print(f"  Total messages: {len(messages)}")
    print(f"  Messages with replies: {len([m for m in messages if m.reply_to_id])}")
    print(f"  Positive pairs: {len(positive_pairs)}")
    print(f"  Training examples: {len(examples)}")
    
    # Sample examples
    if examples:
        print("\nSample training example:")
        sample = random.choice(examples)
        print(f"  Query: {sample['query'][:100]}...")
        print(f"  Positive: {sample['positive'][:100]}...")
        print(f"  Negative: {sample['negative'][:100]}...")


if __name__ == "__main__":
    main()

