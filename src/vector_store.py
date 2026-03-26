# src/vector_store.py
"""
Vector Store
Stores document embeddings and metadata in memory.
Supports save/load via numpy (.npz) for persistence.
Uses cosine similarity (dot product on L2-normalized vectors) for retrieval.
"""

import os
import json
import logging
import numpy as np
from typing import List, Dict, Tuple, Optional
from sklearn.metrics.pairwise import cosine_similarity

logger = logging.getLogger(__name__)


class VectorStore:
    """
    In-memory vector store with optional disk persistence.
    
    Internally holds:
        self.vectors   — numpy array (N, dim)
        self.documents — list of metadata dicts (same order as vectors)
    """

    def __init__(self):
        self.vectors: Optional[np.ndarray] = None
        self.documents: List[Dict] = []
        self._is_built = False

    # ── Build ─────────────────────────────────────────────────────

    def build(self, documents: List[Dict], embeddings: np.ndarray):
        """
        Populate the store with documents and their embeddings.

        Args:
            documents:  List of document metadata dicts
            embeddings: numpy array (N, dim) — must match len(documents)
        """
        assert len(documents) == embeddings.shape[0], (
            f"Mismatch: {len(documents)} docs but {embeddings.shape[0]} vectors"
        )
        self.documents = documents
        self.vectors = embeddings
        self._is_built = True
        logger.info(f"Vector store built: {len(documents)} documents, "
                    f"dim={embeddings.shape[1]}")

    # ── Query ─────────────────────────────────────────────────────

    def search(self, query_vector: np.ndarray, top_k: int = 5) -> List[Dict]:
        """
        Return top-k most similar documents to the query vector.

        Args:
            query_vector: 1D array of shape (dim,)
            top_k:        Number of results to return

        Returns:
            List of result dicts sorted by similarity (highest first):
            {
                'rank':       1-based rank,
                'score':      cosine similarity (0–1),
                'doc_id':     document ID,
                'filename':   source filename,
                'chunk_id':   chunk index,
                'text':       chunk text,
                'text_preview': first 200 chars
            }
        """
        if not self._is_built:
            raise RuntimeError("Vector store is empty. Call build() first.")

        # Reshape query to (1, dim) for sklearn
        q = query_vector.reshape(1, -1)

        # Compute cosine similarities — vectors are already L2-normalized
        # so this equals dot product, but we use cosine_similarity for clarity
        scores = cosine_similarity(q, self.vectors)[0]  # shape (N,)

        # Get top-k indices sorted by score descending
        top_indices = np.argsort(scores)[::-1][:top_k]

        results = []
        for rank, idx in enumerate(top_indices, start=1):
            doc = self.documents[idx].copy()
            doc['rank'] = rank
            doc['score'] = float(scores[idx])
            doc['text_preview'] = doc['text'][:200] + ('...' if len(doc['text']) > 200 else '')
            results.append(doc)

        return results

    # ── Persistence ───────────────────────────────────────────────

    def save(self, output_dir: str):
        """
        Save vectors (.npz) and document metadata (.json) to disk.
        """
        if not self._is_built:
            raise RuntimeError("Nothing to save — store is empty.")

        os.makedirs(output_dir, exist_ok=True)
        vec_path  = os.path.join(output_dir, 'vectors.npz')
        meta_path = os.path.join(output_dir, 'documents.json')

        np.savez_compressed(vec_path, vectors=self.vectors)
        with open(meta_path, 'w', encoding='utf-8') as f:
            json.dump(self.documents, f, indent=2, ensure_ascii=False)

        logger.info(f"Vector store saved → {output_dir}")
        logger.info(f"  vectors.npz  : {self.vectors.nbytes / 1024:.1f} KB")
        logger.info(f"  documents.json: {len(self.documents)} entries")

    def load(self, output_dir: str):
        """
        Load vectors and metadata from disk.
        """
        vec_path  = os.path.join(output_dir, 'vectors.npz')
        meta_path = os.path.join(output_dir, 'documents.json')

        if not os.path.exists(vec_path) or not os.path.exists(meta_path):
            raise FileNotFoundError(
                f"Store files not found in {output_dir}. "
                "Run the indexer first to build the store."
            )

        data = np.load(vec_path)
        self.vectors = data['vectors']

        with open(meta_path, 'r', encoding='utf-8') as f:
            self.documents = json.load(f)

        self._is_built = True
        logger.info(f"Vector store loaded from {output_dir}: "
                    f"{len(self.documents)} docs, dim={self.vectors.shape[1]}")

    # ── Stats ─────────────────────────────────────────────────────

    def stats(self) -> Dict:
        """Return summary statistics about the store."""
        if not self._is_built:
            return {'status': 'empty'}

        filenames = list({d['filename'] for d in self.documents})
        return {
            'status':          'ready',
            'total_chunks':    len(self.documents),
            'unique_documents': len(filenames),
            'embedding_dim':   int(self.vectors.shape[1]),
            'documents':       sorted(filenames),
        }
