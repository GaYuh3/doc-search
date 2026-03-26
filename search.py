#!/usr/bin/env python3
"""
search.py — Pipeline Step 4
  4. Query → retrieve top matches using cosine similarity

Run:
    python search.py --query "how do neural networks work?"
    python search.py --query "renewable energy solutions" --top_k 3
    python search.py --query "Python data science libraries" --deduplicate
    python search.py  (interactive mode — enter queries in a loop)
"""

import argparse
import logging
import sys
import os

sys.path.insert(0, os.path.dirname(__file__))

from src.search_engine import SearchEngine

logging.basicConfig(
    level=logging.WARNING,   # suppress info logs during search for clean output
    format='%(asctime)s  %(levelname)-8s  %(message)s',
    datefmt='%H:%M:%S'
)

# ── Display helpers ───────────────────────────────────────────────

BAR  = "=" * 65
SEP  = "-" * 65
STAR = "★"


def score_bar(score: float, width: int = 20) -> str:
    """Visual bar for similarity score."""
    filled = int(score * width)
    return f"[{'█' * filled}{'░' * (width - filled)}] {score:.4f}"


def print_results(query: str, results: list):
    """Pretty-print search results."""
    print(f"\n{BAR}")
    print(f"  Query: \"{query}\"")
    print(f"  Results: {len(results)} match(es)")
    print(BAR)

    if not results:
        print("  No results found.")
        return

    for r in results:
        print(f"\n  Rank #{r['rank']}  {STAR * max(1, round(r['score'] * 5))}")
        print(f"  File    : {r['filename']}  (chunk {r['chunk_id']})")
        print(f"  Score   : {score_bar(r['score'])}")
        print(f"  {SEP}")
        # Word-wrap the preview at 60 chars
        preview = r['text_preview']
        words = preview.split()
        lines, line = [], []
        for w in words:
            line.append(w)
            if len(' '.join(line)) > 60:
                lines.append('  ' + ' '.join(line[:-1]))
                line = [w]
        if line:
            lines.append('  ' + ' '.join(line))
        print('\n'.join(lines))

    print(f"\n{BAR}\n")


# ── Main ──────────────────────────────────────────────────────────

def run_search(engine: SearchEngine, query: str, top_k: int,
               deduplicate: bool):
    results = engine.search(query, top_k=top_k, deduplicate=deduplicate)
    print_results(query, results)
    return results


def main():
    parser = argparse.ArgumentParser(
        description='Query the document search index'
    )
    parser.add_argument('--query',       type=str, default=None,
                        help='Search query (omit for interactive mode)')
    parser.add_argument('--store_dir',   default='outputs/store',
                        help='Path to saved vector store')
    parser.add_argument('--model',       default='all-MiniLM-L6-v2')
    parser.add_argument('--top_k',       type=int, default=5)
    parser.add_argument('--deduplicate', action='store_true',
                        help='Return at most 1 result per source document')
    args = parser.parse_args()

    # Load index
    print(f"\nLoading index from {args.store_dir}...")
    engine = SearchEngine(model_name=args.model)
    engine.load_index(args.store_dir)

    stats = engine.stats()
    print(f"Index ready: {stats['total_chunks']} chunks from "
          f"{stats['unique_documents']} document(s)")

    if args.query:
        # Single query mode
        run_search(engine, args.query, args.top_k, args.deduplicate)

    else:
        # Interactive mode
        print("\n" + BAR)
        print("  Interactive Search Mode")
        print("  Type a query and press Enter. Type 'quit' to exit.")
        print(BAR)

        while True:
            try:
                query = input("\n  Search > ").strip()
                if not query:
                    continue
                if query.lower() in ('quit', 'exit', 'q'):
                    print("  Goodbye!\n")
                    break
                run_search(engine, query, args.top_k, args.deduplicate)
            except (KeyboardInterrupt, EOFError):
                print("\n  Goodbye!\n")
                break


if __name__ == '__main__':
    main()
