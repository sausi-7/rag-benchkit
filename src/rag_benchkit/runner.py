"""Benchmark runner — orchestrates chunking, embedding, retrieval, and evaluation."""

import time
import pandas as pd
import numpy as np

from rag_benchkit.chunkers import chunk_documents
from rag_benchkit.embedders import embed_texts
from rag_benchkit.retrievers import retrieve
from rag_benchkit.metrics import evaluate_query


def run_benchmark(
    documents,
    queries,
    ground_truth,
    chunker_names,
    embedder_names,
    retriever_names,
    top_k,
    api_keys=None,
    progress_callback=None,
):
    """Run the full benchmark across all combinations.

    Args:
        documents: list of {"doc_id": str, "content": str}
        queries: list of {"query_id": str, "query": str}
        ground_truth: dict mapping query_id -> set of relevant doc_ids
        chunker_names: list of chunker names to test
        embedder_names: list of embedder names to test
        retriever_names: list of retriever names to test
        top_k: number of results to retrieve
        api_keys: dict of API keys {"openai": "...", "cohere": "..."}
        progress_callback: fn(percent: int, message: str) for UI updates

    Returns:
        (results_df, per_query_results)
        - results_df: DataFrame with one row per combination
        - per_query_results: dict mapping config_label -> list of per-query dicts
    """
    api_keys = api_keys or {}
    results = []
    per_query_results = {}

    total_combos = len(chunker_names) * len(embedder_names) * len(retriever_names)
    completed = 0

    def report(message):
        if progress_callback:
            pct = int((completed / total_combos) * 100) if total_combos > 0 else 0
            progress_callback(min(pct, 99), message)

    for chunker_name in chunker_names:
        report(f"Chunking with {chunker_name}...")
        chunks = chunk_documents(documents, chunker_name)

        if not chunks:
            continue

        for embedder_name in embedder_names:
            report(f"Embedding {len(chunks)} chunks with {embedder_name}...")
            chunk_texts = [c["text"] for c in chunks]

            try:
                corpus_embeddings = embed_texts(
                    chunk_texts, embedder_name, api_keys, is_query=False
                )
            except Exception as e:
                # Skip this embedder if it fails (e.g. bad API key)
                for ret_name in retriever_names:
                    completed += 1
                    label = f"{chunker_name} + {embedder_name} + {ret_name}"
                    results.append({
                        "chunker": chunker_name,
                        "embedder": embedder_name,
                        "retriever": ret_name,
                        "precision@k": 0.0,
                        "recall@k": 0.0,
                        "mrr": 0.0,
                        "ndcg@k": 0.0,
                        "map@k": 0.0,
                        "hit_rate@k": 0.0,
                        "latency_ms": 0.0,
                        "num_chunks": len(chunks),
                        "avg_chunk_size": np.mean([len(c["text"]) for c in chunks]),
                        "error": str(e),
                    })
                continue

            for retriever_name in retriever_names:
                report(f"Retrieving with {retriever_name} ({chunker_name} + {embedder_name})...")
                label = f"{chunker_name} + {embedder_name} + {retriever_name}"

                query_metrics = []
                query_details = []
                total_latency = 0.0

                for q in queries:
                    query_id = q["query_id"]
                    query_text = q["query"]
                    relevant = ground_truth.get(query_id, set())

                    t0 = time.perf_counter()

                    # Embed the query
                    query_embedding = embed_texts(
                        [query_text], embedder_name, api_keys, is_query=True
                    )[0]

                    # Retrieve
                    retrieved = retrieve(
                        query_text, query_embedding, corpus_embeddings,
                        chunks, retriever_name, top_k,
                    )

                    elapsed_ms = (time.perf_counter() - t0) * 1000
                    total_latency += elapsed_ms

                    # Extract doc_ids (deduplicated, preserving order)
                    seen = set()
                    retrieved_doc_ids = []
                    for r in retrieved:
                        if r["doc_id"] not in seen:
                            seen.add(r["doc_id"])
                            retrieved_doc_ids.append(r["doc_id"])

                    # Evaluate
                    scores = evaluate_query(retrieved_doc_ids, relevant, top_k)
                    query_metrics.append(scores)

                    # Per-query detail
                    query_details.append({
                        "query_id": query_id,
                        "query": query_text,
                        "retrieved_docs": ", ".join(retrieved_doc_ids[:top_k]),
                        "relevant_docs": ", ".join(sorted(relevant)),
                        "hit": bool(set(retrieved_doc_ids[:top_k]) & relevant),
                        "precision": scores["precision@k"],
                        "recall": scores["recall@k"],
                        "mrr": scores["mrr"],
                    })

                # Average metrics across queries
                avg_metrics = {}
                for key in query_metrics[0]:
                    avg_metrics[key] = np.mean([qm[key] for qm in query_metrics])

                results.append({
                    "chunker": chunker_name,
                    "embedder": embedder_name,
                    "retriever": retriever_name,
                    **avg_metrics,
                    "latency_ms": total_latency / len(queries),
                    "num_chunks": len(chunks),
                    "avg_chunk_size": np.mean([len(c["text"]) for c in chunks]),
                })

                per_query_results[label] = query_details
                completed += 1

    report("Done!")

    df = pd.DataFrame(results)
    if not df.empty:
        df = df.sort_values("recall@k", ascending=False).reset_index(drop=True)

    return df, per_query_results
