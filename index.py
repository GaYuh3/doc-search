#!/usr/bin/env python3
"""
index.py — Pipeline Steps 1–3
  1. Load text documents from data/sample_docs/
  2. Convert text → embeddings using sentence-transformers
  3. Store vectors to outputs/store/

Run:
    python index.py
    python index.py --data_dir data/sample_docs --store_dir outputs/store
"""

import argparse
import logging
import sys
import os

sys.path.insert(0, os.path.dirname(__file__))

from src.search_engine import SearchEngine

# ── Logging setup ─────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s  %(levelname)-8s  %(message)s',
    datefmt='%H:%M:%S'
)
logger = logging.getLogger(__name__)


def main():
    parser = argparse.ArgumentParser(
        description='Index documents for semantic search'
    )
    parser.add_argument('--data_dir',   default='data/sample_docs',
                        help='Directory containing .txt or .pdf files')
    parser.add_argument('--store_dir',  default='outputs/store',
                        help='Where to save the vector store')
    parser.add_argument('--model',      default='all-MiniLM-L6-v2',
                        help='Sentence-transformer model name')
    parser.add_argument('--chunk_size', type=int, default=300,
                        help='Words per text chunk')
    parser.add_argument('--overlap',    type=int, default=50,
                        help='Overlapping words between chunks')
    args = parser.parse_args()

    print("\n" + "=" * 60)
    print("  LLM-Based Document Search — Indexing Pipeline")
    print("=" * 60)
    print(f"  Data directory : {args.data_dir}")
    print(f"  Store directory: {args.store_dir}")
    print(f"  Model          : {args.model}")
    print(f"  Chunk size     : {args.chunk_size} words")
    print(f"  Overlap        : {args.overlap} words")
    print("=" * 60 + "\n")

    engine = SearchEngine(model_name=args.model)
    stats = engine.index(
        data_dir=args.data_dir,
        store_dir=args.store_dir,
        chunk_size=args.chunk_size,
        overlap=args.overlap,
    )

    print("\n" + "=" * 60)
    print("  ✅  Indexing Complete!")
    print("=" * 60)
    print(f"  Total chunks indexed : {stats['total_chunks']}")
    print(f"  Unique documents     : {stats['unique_documents']}")
    print(f"  Embedding dimension  : {stats['embedding_dim']}")
    print(f"  Documents indexed:")
    for doc in stats['documents']:
        print(f"    - {doc}")
    print(f"\n  Store saved to: {args.store_dir}/")
    print("  Run search.py to query the index.\n")


if __name__ == '__main__':
    main()
