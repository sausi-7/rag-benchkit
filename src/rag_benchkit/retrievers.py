"""Retrieval methods: dense (vector), sparse (BM25), and hybrid."""

import numpy as np


def dense_retrieve(query_embedding, corpus_embeddings, chunks, top_k):
    """Vector similarity search using FAISS.

    Args:
        query_embedding: (D,) numpy array
        corpus_embeddings: (N, D) numpy array
        chunks: list of chunk dicts
        top_k: number of results to return

    Returns:
        list of (chunk_id, doc_id, score) tuples
    """
    import faiss

    d = corpus_embeddings.shape[1]
    index = faiss.IndexFlatIP(d)  # Inner product (embeddings are pre-normalized)
    index.add(corpus_embeddings.astype(np.float32))

    query = query_embedding.reshape(1, -1).astype(np.float32)
    scores, indices = index.search(query, min(top_k, len(chunks)))

    results = []
    for score, idx in zip(scores[0], indices[0]):
        if idx < 0:
            continue
        chunk = chunks[idx]
        results.append({
            "chunk_id": chunk["chunk_id"],
            "doc_id": chunk["doc_id"],
            "score": float(score),
        })

    return results


def sparse_retrieve(query, chunks, top_k):
    """BM25 keyword-based retrieval.

    Args:
        query: query string
        chunks: list of chunk dicts (must have "text" key)
        top_k: number of results

    Returns:
        list of (chunk_id, doc_id, score) tuples
    """
    from rank_bm25 import BM25Okapi

    # Tokenize
    tokenized_corpus = [chunk["text"].lower().split() for chunk in chunks]
    tokenized_query = query.lower().split()

    bm25 = BM25Okapi(tokenized_corpus)
    scores = bm25.get_scores(tokenized_query)

    # Get top-k indices
    top_indices = np.argsort(scores)[::-1][:top_k]

    results = []
    for idx in top_indices:
        if scores[idx] <= 0:
            continue
        chunk = chunks[idx]
        results.append({
            "chunk_id": chunk["chunk_id"],
            "doc_id": chunk["doc_id"],
            "score": float(scores[idx]),
        })

    return results


def hybrid_retrieve(query, query_embedding, corpus_embeddings, chunks, top_k, dense_weight=0.7):
    """Hybrid retrieval combining dense and sparse results using Reciprocal Rank Fusion.

    RRF score = sum(1 / (k + rank)) across both systems, with k=60.
    """
    rrf_k = 60

    # Get results from both systems (fetch more to improve fusion quality)
    fetch_k = min(top_k * 3, len(chunks))
    dense_results = dense_retrieve(query_embedding, corpus_embeddings, chunks, fetch_k)
    sparse_results = sparse_retrieve(query, chunks, fetch_k)

    # Compute RRF scores
    rrf_scores = {}

    for rank, result in enumerate(dense_results):
        cid = result["chunk_id"]
        rrf_scores[cid] = rrf_scores.get(cid, 0) + dense_weight / (rrf_k + rank + 1)

    sparse_weight = 1.0 - dense_weight
    for rank, result in enumerate(sparse_results):
        cid = result["chunk_id"]
        rrf_scores[cid] = rrf_scores.get(cid, 0) + sparse_weight / (rrf_k + rank + 1)

    # Build chunk lookup
    chunk_map = {c["chunk_id"]: c for c in chunks}

    # Sort by RRF score
    sorted_ids = sorted(rrf_scores.keys(), key=lambda x: rrf_scores[x], reverse=True)[:top_k]

    results = []
    for cid in sorted_ids:
        chunk = chunk_map[cid]
        results.append({
            "chunk_id": cid,
            "doc_id": chunk["doc_id"],
            "score": rrf_scores[cid],
        })

    return results


# ── Dispatcher ──────────────────────────────────────────────────────────────

RETRIEVERS = ["Dense", "Sparse", "Hybrid"]


def retrieve(query, query_embedding, corpus_embeddings, chunks, retriever_name, top_k):
    """Run retrieval using the specified method."""
    if retriever_name == "Dense":
        return dense_retrieve(query_embedding, corpus_embeddings, chunks, top_k)
    elif retriever_name == "Sparse":
        return sparse_retrieve(query, chunks, top_k)
    elif retriever_name == "Hybrid":
        return hybrid_retrieve(query, query_embedding, corpus_embeddings, chunks, top_k)
    else:
        raise ValueError(f"Unknown retriever: {retriever_name}")
