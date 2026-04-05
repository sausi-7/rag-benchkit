"""Embedding model wrappers. Each function takes a list of texts and returns a numpy array."""

import numpy as np


# ── Cached model instances ──────────────────────────────────────────────────

_models = {}


def _get_st_model(model_name):
    """Lazy-load a sentence-transformers model (cached)."""
    if model_name not in _models:
        from sentence_transformers import SentenceTransformer
        _models[model_name] = SentenceTransformer(model_name)
    return _models[model_name]


# ── Embedding functions ─────────────────────────────────────────────────────


def embed_minilm(texts, is_query=False):
    """all-MiniLM-L6-v2 — fast, 384 dimensions, free and local."""
    model = _get_st_model("all-MiniLM-L6-v2")
    return model.encode(texts, show_progress_bar=False, normalize_embeddings=True)


def embed_bge(texts, is_query=False):
    """BAAI/bge-small-en-v1.5 — accurate, 384 dimensions, free and local."""
    model = _get_st_model("BAAI/bge-small-en-v1.5")
    # BGE models recommend prefixing queries
    if is_query:
        texts = [f"Represent this sentence for searching relevant passages: {t}" for t in texts]
    return model.encode(texts, show_progress_bar=False, normalize_embeddings=True)


def embed_openai(texts, api_key, model="text-embedding-3-small", is_query=False):
    """OpenAI embedding models via API."""
    import openai

    client = openai.OpenAI(api_key=api_key)
    all_embeddings = []

    # Batch in groups of 100 (API limit)
    batch_size = 100
    for i in range(0, len(texts), batch_size):
        batch = texts[i:i + batch_size]
        response = client.embeddings.create(input=batch, model=model)
        batch_embs = [item.embedding for item in response.data]
        all_embeddings.extend(batch_embs)

    arr = np.array(all_embeddings, dtype=np.float32)
    # Normalize
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    norms[norms == 0] = 1
    return arr / norms


def embed_cohere(texts, api_key, is_query=False):
    """Cohere embed-english-v3.0 via API."""
    import cohere

    client = cohere.Client(api_key)
    input_type = "search_query" if is_query else "search_document"

    all_embeddings = []
    batch_size = 96
    for i in range(0, len(texts), batch_size):
        batch = texts[i:i + batch_size]
        response = client.embed(texts=batch, model="embed-english-v3.0", input_type=input_type)
        all_embeddings.extend(response.embeddings)

    arr = np.array(all_embeddings, dtype=np.float32)
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    norms[norms == 0] = 1
    return arr / norms


# ── Dispatcher ──────────────────────────────────────────────────────────────

EMBEDDERS = {
    "MiniLM": {"fn": embed_minilm, "needs_api_key": None},
    "BGE Small": {"fn": embed_bge, "needs_api_key": None},
    "OpenAI Small": {"fn": lambda texts, api_key, is_query=False: embed_openai(texts, api_key, "text-embedding-3-small", is_query), "needs_api_key": "openai"},
    "OpenAI Large": {"fn": lambda texts, api_key, is_query=False: embed_openai(texts, api_key, "text-embedding-3-large", is_query), "needs_api_key": "openai"},
    "Cohere": {"fn": embed_cohere, "needs_api_key": "cohere"},
}


def embed_texts(texts, embedder_name, api_keys=None, is_query=False):
    """Embed texts using the specified model. Returns numpy array (N, D)."""
    api_keys = api_keys or {}
    info = EMBEDDERS[embedder_name]
    fn = info["fn"]
    key_name = info["needs_api_key"]

    if key_name:
        api_key = api_keys.get(key_name, "")
        return fn(texts, api_key=api_key, is_query=is_query)
    else:
        return fn(texts, is_query=is_query)
