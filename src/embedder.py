# src/embedder.py
"""
Embedding Engine — dual backend with persistence support.

Backend 1: SentenceTransformer (all-MiniLM-L6-v2)
  - Best semantic quality
  - Downloads model on first run (~90 MB)

Backend 2: TF-IDF + SVD/LSA  (auto-fallback, offline)
  - Works with no internet
  - Saves fitted model to disk so search.py works without re-fitting
"""

import os
import pickle
import logging
import numpy as np
from typing import List, Dict

logger = logging.getLogger(__name__)

DEFAULT_MODEL    = 'all-MiniLM-L6-v2'
TFIDF_COMPONENTS = 128
TFIDF_MODEL_FILE = 'tfidf_model.pkl'   # saved alongside vectors.npz


class EmbeddingEngine:

    def __init__(self, model_name: str = DEFAULT_MODEL, backend: str = 'auto'):
        self.model_name    = model_name
        self._transformer  = None
        self._tfidf        = None
        self._svd          = None
        self._fitted       = False
        self.backend_name  = None
        self.embedding_dim = None

        if backend == 'transformer':
            self._load_transformer()
        elif backend == 'tfidf':
            self._init_tfidf()
        else:
            self._auto_select()

    # ── Backend init ──────────────────────────────────────────────

    def _load_transformer(self):
        from sentence_transformers import SentenceTransformer
        logger.info(f"Loading SentenceTransformer: {self.model_name}")
        self._transformer  = SentenceTransformer(self.model_name)
        self.embedding_dim = self._transformer.get_sentence_embedding_dimension()
        self.backend_name  = 'transformer'
        logger.info(f"Transformer loaded. Dim={self.embedding_dim}")

    def _init_tfidf(self):
        from sklearn.feature_extraction.text import TfidfVectorizer
        from sklearn.decomposition import TruncatedSVD
        logger.info("Initialising TF-IDF + SVD (LSA) embedder.")
        self._tfidf = TfidfVectorizer(
            strip_accents='unicode', analyzer='word',
            ngram_range=(1, 2), min_df=1, sublinear_tf=True
        )
        self._svd          = TruncatedSVD(n_components=TFIDF_COMPONENTS, random_state=42)
        self.embedding_dim = TFIDF_COMPONENTS
        self.backend_name  = 'tfidf'

    def _auto_select(self):
        try:
            self._load_transformer()
        except Exception as e:
            logger.warning(f"Transformer unavailable ({type(e).__name__}: {e}). "
                           "Using TF-IDF + SVD fallback.")
            self._init_tfidf()

    # ── TF-IDF fit / transform ────────────────────────────────────

    def _fit_tfidf(self, texts: List[str]):
        logger.info("Fitting TF-IDF vocabulary on corpus...")
        tfidf_matrix = self._tfidf.fit_transform(texts)
        n = tfidf_matrix.shape[0]
        n_comp = min(TFIDF_COMPONENTS, n - 1)
        self._svd.n_components = n_comp
        self.embedding_dim     = n_comp
        self._svd.fit(tfidf_matrix)
        self._fitted = True
        explained = self._svd.explained_variance_ratio_.sum()
        logger.info(f"TF-IDF fitted: vocab={len(self._tfidf.vocabulary_)}, "
                    f"components={n_comp}, variance explained={explained:.1%}")

    def _embed_tfidf(self, texts: List[str]) -> np.ndarray:
        mat = self._tfidf.transform(texts)
        vecs = self._svd.transform(mat)
        norms = np.linalg.norm(vecs, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        return vecs / norms

    # ── Persistence (TF-IDF only) ─────────────────────────────────

    def save_tfidf(self, store_dir: str):
        """Save fitted TF-IDF + SVD to disk."""
        if self.backend_name != 'tfidf' or not self._fitted:
            return
        path = os.path.join(store_dir, TFIDF_MODEL_FILE)
        with open(path, 'wb') as f:
            pickle.dump({'tfidf': self._tfidf, 'svd': self._svd,
                         'dim': self.embedding_dim}, f)
        logger.info(f"TF-IDF model saved → {path}")

    def load_tfidf(self, store_dir: str) -> bool:
        """Load saved TF-IDF + SVD from disk. Returns True if successful."""
        path = os.path.join(store_dir, TFIDF_MODEL_FILE)
        if not os.path.exists(path):
            return False
        with open(path, 'rb') as f:
            data = pickle.load(f)
        self._tfidf        = data['tfidf']
        self._svd          = data['svd']
        self.embedding_dim = data['dim']
        self._fitted       = True
        self.backend_name  = 'tfidf'
        logger.info(f"TF-IDF model loaded from {path}")
        return True

    # ── Public API ────────────────────────────────────────────────

    def embed_texts(self, texts: List[str], batch_size: int = 32,
                    show_progress: bool = True) -> np.ndarray:
        if self.backend_name == 'transformer':
            embeddings = self._transformer.encode(
                texts, batch_size=batch_size,
                show_progress_bar=show_progress,
                convert_to_numpy=True, normalize_embeddings=True
            )
        else:
            if not self._fitted:
                self._fit_tfidf(texts)
            embeddings = self._embed_tfidf(texts)

        logger.info(f"Embeddings: shape={embeddings.shape}, backend={self.backend_name}")
        return embeddings

    def embed_query(self, query: str) -> np.ndarray:
        if self.backend_name == 'transformer':
            return self._transformer.encode(
                [query], convert_to_numpy=True, normalize_embeddings=True
            )[0]
        else:
            if not self._fitted:
                raise RuntimeError("TF-IDF not fitted. Load index first.")
            return self._embed_tfidf([query])[0]

    def embed_documents(self, documents: List[Dict],
                        batch_size: int = 32) -> np.ndarray:
        texts = [doc['text'] for doc in documents]
        return self.embed_texts(texts, batch_size=batch_size)
