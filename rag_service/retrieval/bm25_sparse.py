"""Memory-efficient BM25 encoding compatible with Pinecone's default model.

Pinecone's ``BM25Encoder.default()`` loads millions of corpus statistics into a
Python dict, which has a large per-entry memory overhead. The image build
converts those exact statistics to compact NumPy arrays; this wrapper retains
the same tokenizer and BM25 formulas while keeping the statistics compact.
"""

import logging
import os
from pathlib import Path
from typing import Any, Dict

import nltk
import numpy as np
from pinecone_text.sparse import BM25Encoder

logger = logging.getLogger(__name__)

_PKG_DIR = Path(__file__).resolve().parents[1]
_DEFAULT_NPZ_PATH = _PKG_DIR / "assets" / "bm25_params.npz"


def _ensure_nltk_assets() -> None:
    """Download required NLTK tokenizers/stopwords if missing in local environments."""
    resources = (
        ("tokenizers/punkt_tab", "punkt_tab"),
        ("corpora/stopwords", "stopwords"),
    )
    for lookup_path, package_name in resources:
        try:
            nltk.data.find(lookup_path)
        except LookupError:
            try:
                nltk.download(package_name, quiet=True)
            except Exception as exc:
                logger.warning("Could not download NLTK resource '%s': %s", package_name, exc)


def _resolve_params_path(params_path: str | None = None) -> Path:
    """Find compact BM25 archive, building it automatically if missing."""
    candidates = []
    if params_path:
        candidates.append(Path(params_path))
    env_path = os.getenv("RAG_BM25_PARAMS", "").strip()
    if env_path:
        candidates.append(Path(env_path))
    candidates.append(_DEFAULT_NPZ_PATH)

    for candidate in candidates:
        if candidate.is_file():
            return candidate

    target = candidates[0] if params_path or env_path else _DEFAULT_NPZ_PATH
    try:
        from ..scripts.prepare_bm25_assets import build_bm25_npz

        logger.info("BM25 asset missing at %s; building compact archive automatically...", target)
        return build_bm25_npz(target)
    except Exception as exc:
        raise RuntimeError(
            "BM25 statistics asset is missing and automatic preparation failed. "
            "Build the RAG service image or run rag_service/scripts/prepare_bm25_assets.py."
        ) from exc


class BM25SparseEncoder:
    """Sparse encoder using Pinecone MS MARCO BM25 statistics."""

    def __init__(self, params_path: str | None = None):
        _ensure_nltk_assets()
        path = _resolve_params_path(params_path)

        # The constructor supplies Pinecone's exact tokenization configuration
        # and English stop words, but avoids downloading/parsing the large model.
        tokenizer_model = BM25Encoder()
        self._tokenizer = tokenizer_model._tokenizer
        with np.load(path, allow_pickle=False) as params:
            self._indices = params["indices"].astype(np.uint32, copy=False)
            self._doc_freq = params["doc_freq"].astype(np.float64, copy=False)
            self.n_docs = int(params["n_docs"][0])
            self.avgdl = float(params["avgdl"][0])
            self.b = float(params["b"][0])
            self.k1 = float(params["k1"][0])

    def _tf(self, text: str) -> tuple[list[int], list[int]]:
        from collections import Counter

        counts = Counter(BM25Encoder._hash_text(token) for token in self._tokenizer(text))
        items = list(counts.items())
        return [idx for idx, _ in items], [value for _, value in items]

    def encode_documents(self, text: str) -> Dict[str, Any]:
        indices, doc_tf = self._tf(text)
        tf = np.asarray(doc_tf, dtype=np.float64)
        tf_sum = tf.sum()
        values = tf / (self.k1 * (1.0 - self.b + self.b * (tf_sum / self.avgdl)) + tf)
        return {"indices": indices, "values": values.tolist()}

    def encode_queries(self, query: str) -> Dict[str, Any]:
        indices, _ = self._tf(query)
        query_indices = np.asarray(indices, dtype=np.uint32)
        positions = np.searchsorted(self._indices, query_indices)
        frequencies = np.ones(len(indices), dtype=np.float64)
        found = positions < len(self._indices)
        found_positions = np.flatnonzero(found)
        exact = self._indices[positions[found]] == query_indices[found]
        matched = found_positions[exact]
        frequencies[matched] = self._doc_freq[positions[matched]]

        idf = np.log((self.n_docs + 1) / (frequencies + 0.5))
        values = idf / idf.sum() if idf.size else idf
        return {"indices": indices, "values": values.tolist()}
