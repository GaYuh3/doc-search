# src/search_engine.py
"""
Search Engine — ties preprocessor, embedder, and vector store together.
"""

import logging
import numpy as np
from typing import List, Dict, Optional
from .preprocessor import load_documents
from .embedder import EmbeddingEngine
from .vector_store import VectorStore

logger = logging.getLogger(__name__)


class SearchEngine:

    def __init__(self, model_name: str = 'all-MiniLM-L6-v2'):
        self.embedder  = EmbeddingEngine(model_name=model_name)
        self.store     = VectorStore()
        self._store_dir = None

    # ── Index ─────────────────────────────────────────────────────

    def index(self, data_dir: str, store_dir: Optional[str] = None,
              chunk_size: int = 300, overlap: int = 50) -> Dict:
        logger.info("=" * 50)
        logger.info("STEP 1: Loading and preprocessing documents")
        logger.info("=" * 50)
        documents = load_documents(data_dir, chunk_size=chunk_size, overlap=overlap)

        logger.info("=" * 50)
        logger.info("STEP 2: Generating embeddings")
        logger.info("=" * 50)
        embeddings = self.embedder.embed_documents(documents)

        logger.info("=" * 50)
        logger.info("STEP 3: Building vector store")
        logger.info("=" * 50)
        self.store.build(documents, embeddings)

        if store_dir:
            logger.info("=" * 50)
            logger.info("STEP 4: Saving vector store to disk")
            logger.info("=" * 50)
            self.store.save(store_dir)
            # Also save the TF-IDF model if that backend is active
            self.embedder.save_tfidf(store_dir)
            self._store_dir = store_dir

        return self.store.stats()

    # ── Load saved index ──────────────────────────────────────────

    def load_index(self, store_dir: str):
        """Load vector store + TF-IDF model (if used) from disk."""
        self.store.load(store_dir)
        self._store_dir = store_dir
        # Try to load saved TF-IDF model
        loaded = self.embedder.load_tfidf(store_dir)
        if not loaded and self.embedder.backend_name == 'tfidf':
            raise RuntimeError(
                f"TF-IDF model not found in {store_dir}. "
                "Re-run index.py to rebuild the index."
            )
        logger.info(f"Index loaded. Backend: {self.embedder.backend_name}")

    # ── Search ────────────────────────────────────────────────────

    def search(self, query: str, top_k: int = 5,
               deduplicate: bool = False) -> List[Dict]:
        logger.info(f'Query: "{query}"')
        query_vec = self.embedder.embed_query(query)

        k = top_k * 3 if deduplicate else top_k
        raw_results = self.store.search(query_vec, top_k=k)

        if deduplicate:
            seen, deduped = set(), []
            for r in raw_results:
                if r['filename'] not in seen:
                    seen.add(r['filename'])
                    deduped.append(r)
                if len(deduped) >= top_k:
                    break
            results = deduped
            for i, r in enumerate(results, 1):
                r['rank'] = i
        else:
            results = raw_results

        return results

    # ── Evaluate ──────────────────────────────────────────────────

    def evaluate(self, queries_with_labels: List[Dict],
                 top_k: int = 5) -> Dict:
        precision_scores, reciprocal_ranks, per_query = [], [], []

        for item in queries_with_labels:
            query    = item['query']
            relevant = set(item['relevant'])
            results  = self.search(query, top_k=top_k)
            retrieved_files = [r['filename'] for r in results]

            hits      = sum(1 for f in retrieved_files if f in relevant)
            precision = hits / top_k
            precision_scores.append(precision)

            rr = 0.0
            for rank, fname in enumerate(retrieved_files, 1):
                if fname in relevant:
                    rr = 1.0 / rank
                    break
            reciprocal_ranks.append(rr)

            per_query.append({
                'query':       query,
                'relevant':    list(relevant),
                'retrieved':   retrieved_files,
                'precision@k': round(precision, 3),
                'rr':          round(rr, 3),
            })

        return {
            'precision_at_k': round(np.mean(precision_scores), 3),
            'mrr':            round(np.mean(reciprocal_ranks), 3),
            'top_k':          top_k,
            'num_queries':    len(queries_with_labels),
            'per_query':      per_query,
        }

    def stats(self) -> Dict:
        return self.store.stats()
