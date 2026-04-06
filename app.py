"""RAG BenchKit — Compare RAG pipeline strategies with a beautiful dashboard."""

import streamlit as st
import json
from pathlib import Path

st.set_page_config(
    page_title="RAG BenchKit",
    page_icon="🔬",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Clean Light Theme CSS ───────────────────────────────────────────────────
st.markdown("""
<style>
    /* ── Global ─────────────────────────────────────── */
    .block-container {
        padding-top: 2rem;
        padding-bottom: 2rem;
    }

    /* ── Sidebar ────────────────────────────────────── */
    section[data-testid="stSidebar"] {
        background-color: #F7F8FC;
        border-right: 1px solid #E5E7EB;
    }
    section[data-testid="stSidebar"] .stMarkdown h2 {
        color: #1A1A2E;
        font-size: 1.25rem;
        font-weight: 700;
        letter-spacing: -0.02em;
        margin-bottom: 0.25rem;
    }
    section[data-testid="stSidebar"] .stMarkdown h3 {
        color: #1A1A2E;
        font-size: 0.95rem;
        font-weight: 600;
        margin-bottom: 0.15rem;
        margin-top: 0.5rem;
    }
    section[data-testid="stSidebar"] .stMarkdown p,
    section[data-testid="stSidebar"] .stMarkdown span,
    section[data-testid="stSidebar"] .stMarkdown label,
    section[data-testid="stSidebar"] label {
        color: #374151 !important;
        font-size: 0.9rem;
    }
    section[data-testid="stSidebar"] hr {
        border-color: #E5E7EB;
        margin: 0.75rem 0;
    }
    /* Sidebar section cards */
    .sidebar-section {
        background: #FFFFFF;
        border: 1px solid #E5E7EB;
        border-radius: 10px;
        padding: 0.85rem 1rem;
        margin-bottom: 0.75rem;
    }
    .sidebar-section-title {
        font-size: 0.8rem;
        font-weight: 700;
        color: #5B6ABF;
        text-transform: uppercase;
        letter-spacing: 0.06em;
        margin-bottom: 0.5rem;
    }

    /* Combo count pill */
    .combo-pill {
        background: linear-gradient(135deg, #5B6ABF, #7C3AED);
        color: white;
        border-radius: 20px;
        padding: 0.6rem 1rem;
        text-align: center;
        font-weight: 700;
        font-size: 1rem;
        margin-top: 0.5rem;
    }

    /* ── Header ─────────────────────────────────────── */
    .app-header {
        text-align: center;
        padding: 1.5rem 0 1rem 0;
    }
    .app-header h1 {
        font-size: 2.2rem;
        font-weight: 800;
        color: #1A1A2E;
        margin-bottom: 0.3rem;
        letter-spacing: -0.03em;
    }
    .app-header .accent {
        background: linear-gradient(135deg, #5B6ABF, #7C3AED);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
    }
    .app-header p {
        font-size: 1.05rem;
        color: #6B7280;
        max-width: 600px;
        margin: 0 auto;
        line-height: 1.5;
    }

    /* ── Stat cards ─────────────────────────────────── */
    .stat-card {
        background: #FFFFFF;
        border: 1px solid #E5E7EB;
        border-radius: 12px;
        padding: 1.25rem 1rem;
        text-align: center;
        transition: box-shadow 0.2s;
    }
    .stat-card:hover {
        box-shadow: 0 4px 12px rgba(0,0,0,0.06);
    }
    .stat-card .stat-value {
        font-size: 2rem;
        font-weight: 800;
        color: #1A1A2E;
        line-height: 1.1;
    }
    .stat-card .stat-label {
        font-size: 0.8rem;
        color: #9CA3AF;
        font-weight: 500;
        text-transform: uppercase;
        letter-spacing: 0.05em;
        margin-top: 0.3rem;
    }

    /* ── Winner banner ──────────────────────────────── */
    .winner-banner {
        background: linear-gradient(135deg, #ECFDF5, #D1FAE5);
        border: 1px solid #A7F3D0;
        border-radius: 12px;
        padding: 1rem 1.5rem;
        display: flex;
        align-items: center;
        gap: 0.75rem;
    }
    .winner-banner .trophy { font-size: 1.8rem; }
    .winner-banner .winner-text h3 {
        margin: 0;
        font-size: 1rem;
        font-weight: 700;
        color: #065F46;
    }
    .winner-banner .winner-text p {
        margin: 0.15rem 0 0 0;
        font-size: 0.85rem;
        color: #047857;
    }

    /* ── Step headers ───────────────────────────────── */
    .step-header {
        display: flex;
        align-items: center;
        gap: 0.6rem;
        margin-bottom: 0.75rem;
    }
    .step-number {
        background: linear-gradient(135deg, #5B6ABF, #7C3AED);
        color: white;
        width: 32px;
        height: 32px;
        border-radius: 50%;
        display: flex;
        align-items: center;
        justify-content: center;
        font-weight: 700;
        font-size: 0.9rem;
        flex-shrink: 0;
    }
    .step-title {
        font-size: 1.2rem;
        font-weight: 700;
        color: #1A1A2E;
    }

    /* ── Data option cards ──────────────────────────── */
    .data-card {
        background: #FFFFFF;
        border: 1.5px solid #E5E7EB;
        border-radius: 14px;
        padding: 1.5rem;
        height: 100%;
        transition: border-color 0.2s, box-shadow 0.2s;
    }
    .data-card:hover {
        border-color: #5B6ABF;
        box-shadow: 0 4px 16px rgba(91,106,191,0.1);
    }
    .data-card h4 {
        color: #1A1A2E;
        font-size: 1.05rem;
        font-weight: 700;
        margin-bottom: 0.4rem;
    }
    .data-card p {
        color: #6B7280;
        font-size: 0.9rem;
        line-height: 1.5;
    }

    /* ── Buttons ────────────────────────────────────── */
    .stButton > button[kind="primary"] {
        background: linear-gradient(135deg, #5B6ABF 0%, #7C3AED 100%);
        color: white !important;
        border: none;
        border-radius: 10px;
        padding: 0.7rem 1.5rem;
        font-size: 1rem;
        font-weight: 600;
        letter-spacing: -0.01em;
        transition: opacity 0.2s;
    }
    .stButton > button[kind="primary"]:hover {
        opacity: 0.9;
    }
    .stButton > button[kind="secondary"] {
        border-radius: 10px;
        border: 1.5px solid #D1D5DB;
        color: #374151;
        font-weight: 500;
    }

    /* ── Tabs ───────────────────────────────────────── */
    .stTabs [data-baseweb="tab-list"] {
        gap: 0.25rem;
        background: #F3F4F6;
        border-radius: 10px;
        padding: 0.25rem;
    }
    .stTabs [data-baseweb="tab"] {
        border-radius: 8px;
        font-weight: 600;
        font-size: 0.85rem;
        color: #6B7280;
        padding: 0.5rem 1rem;
    }
    .stTabs [aria-selected="true"] {
        background: #FFFFFF !important;
        color: #1A1A2E !important;
        box-shadow: 0 1px 3px rgba(0,0,0,0.08);
    }

    /* ── Misc ───────────────────────────────────────── */
    footer { visibility: hidden; }
    .stDeployButton { display: none; }

    /* Divider */
    .soft-divider {
        border: none;
        height: 1px;
        background: #E5E7EB;
        margin: 1.5rem 0;
    }
</style>
""", unsafe_allow_html=True)

# ── Sample data path ────────────────────────────────────────────────────────
SAMPLE_DATA_DIR = Path(__file__).parent / "src" / "rag_benchkit" / "sample_data"


def load_sample_data():
    """Load the built-in sample documents and queries."""
    corpus_dir = SAMPLE_DATA_DIR / "corpus"
    documents = []
    for f in sorted(corpus_dir.glob("*.txt")):
        doc_id = f.stem
        documents.append({"doc_id": doc_id, "content": f.read_text(), "source": f.name})

    with open(SAMPLE_DATA_DIR / "queries.json") as f:
        queries_data = json.load(f)

    queries = [{"query_id": q["query_id"], "query": q["query"]} for q in queries_data]
    ground_truth = {q["query_id"]: set(q["relevant_doc_ids"]) for q in queries_data}

    return documents, queries, ground_truth


def load_uploaded_data(doc_files, queries_file):
    """Load user-uploaded documents and queries."""
    documents = []
    for f in doc_files:
        doc_id = Path(f.name).stem
        content = f.read().decode("utf-8", errors="replace")
        documents.append({"doc_id": doc_id, "content": content, "source": f.name})

    queries_data = json.loads(queries_file.read().decode("utf-8"))
    queries = [{"query_id": q["query_id"], "query": q["query"]} for q in queries_data]
    ground_truth = {q["query_id"]: set(q["relevant_doc_ids"]) for q in queries_data}

    return documents, queries, ground_truth


# ── Session state init ──────────────────────────────────────────────────────
for key, default in [
    ("data_loaded", False),
    ("documents", []),
    ("queries", []),
    ("ground_truth", {}),
    ("results_df", None),
    ("per_query_results", None),
]:
    if key not in st.session_state:
        st.session_state[key] = default


# ══════════════════════════════════════════════════════════════════════════════
#  SIDEBAR
# ══════════════════════════════════════════════════════════════════════════════
with st.sidebar:
    st.markdown("## RAG BenchKit")
    st.caption("Configure your benchmark below")

    # ── Chunking ────────────────────────────────────────────────────────────
    st.markdown('<div class="sidebar-section"><div class="sidebar-section-title">Chunking Strategies</div>', unsafe_allow_html=True)
    chunker_fixed = st.checkbox("Fixed Size", value=True, help="Simple character-count splits with overlap")
    chunker_recursive = st.checkbox("Recursive", value=True, help="Smart splits by paragraphs, then sentences")
    chunker_semantic = st.checkbox("Semantic", value=False, help="Groups sentences by meaning similarity")
    chunker_docaware = st.checkbox("Document-Aware", value=False, help="Respects markdown headings and code blocks")
    st.markdown('</div>', unsafe_allow_html=True)

    # ── Embeddings ──────────────────────────────────────────────────────────
    st.markdown('<div class="sidebar-section"><div class="sidebar-section-title">Embedding Models</div>', unsafe_allow_html=True)
    embed_minilm = st.checkbox("MiniLM", value=True, help="Fast, 384-dim, runs locally for free")
    embed_bge = st.checkbox("BGE Small", value=False, help="More accurate, 384-dim, runs locally for free")
    embed_openai_small = st.checkbox("OpenAI Small", value=False, help="text-embedding-3-small (API key required)")
    embed_openai_large = st.checkbox("OpenAI Large", value=False, help="text-embedding-3-large (API key required)")
    embed_cohere = st.checkbox("Cohere", value=False, help="embed-english-v3.0 (API key required)")
    st.markdown('</div>', unsafe_allow_html=True)

    # API key inputs (shown only when needed)
    api_keys = {}
    if embed_openai_small or embed_openai_large:
        api_keys["openai"] = st.text_input("OpenAI API Key", type="password", placeholder="sk-...")
    if embed_cohere:
        api_keys["cohere"] = st.text_input("Cohere API Key", type="password", placeholder="...")

    # ── Retrieval ───────────────────────────────────────────────────────────
    st.markdown('<div class="sidebar-section"><div class="sidebar-section-title">Retrieval Methods</div>', unsafe_allow_html=True)
    ret_dense = st.checkbox("Vector Search", value=True, help="Dense cosine similarity via FAISS")
    ret_sparse = st.checkbox("Keyword Search (BM25)", value=True, help="Classic term-frequency ranking")
    ret_hybrid = st.checkbox("Hybrid", value=False, help="Combines vector + keyword with rank fusion")
    st.markdown('</div>', unsafe_allow_html=True)

    # ── Top-K ───────────────────────────────────────────────────────────────
    st.markdown('<div class="sidebar-section"><div class="sidebar-section-title">Settings</div>', unsafe_allow_html=True)
    top_k = st.slider("Top-K results to retrieve", min_value=1, max_value=20, value=5)
    st.markdown('</div>', unsafe_allow_html=True)

    # ── Build selections ────────────────────────────────────────────────────
    chunker_names = []
    if chunker_fixed:
        chunker_names.append("Fixed Size")
    if chunker_recursive:
        chunker_names.append("Recursive")
    if chunker_semantic:
        chunker_names.append("Semantic")
    if chunker_docaware:
        chunker_names.append("Document-Aware")

    embedder_names = []
    if embed_minilm:
        embedder_names.append("MiniLM")
    if embed_bge:
        embedder_names.append("BGE Small")
    if embed_openai_small:
        embedder_names.append("OpenAI Small")
    if embed_openai_large:
        embedder_names.append("OpenAI Large")
    if embed_cohere:
        embedder_names.append("Cohere")

    retriever_names = []
    if ret_dense:
        retriever_names.append("Dense")
    if ret_sparse:
        retriever_names.append("Sparse")
    if ret_hybrid:
        retriever_names.append("Hybrid")

    n_combos = len(chunker_names) * len(embedder_names) * len(retriever_names)

    st.markdown(f'<div class="combo-pill">{n_combos} combination{"s" if n_combos != 1 else ""} to test</div>', unsafe_allow_html=True)


# ══════════════════════════════════════════════════════════════════════════════
#  MAIN CONTENT
# ══════════════════════════════════════════════════════════════════════════════

# ── Header ──────────────────────────────────────────────────────────────────
st.markdown("""
<div class="app-header">
    <h1>🔬 <span class="accent">RAG BenchKit</span></h1>
    <p>Find the best chunking, embedding, and retrieval combo for your documents. Upload data, pick strategies, click run.</p>
</div>
""", unsafe_allow_html=True)

st.markdown('<hr class="soft-divider">', unsafe_allow_html=True)

# ══════════════════════════════════════════════════════════════════════════════
#  STEP 1: DATA
# ══════════════════════════════════════════════════════════════════════════════
if not st.session_state.data_loaded:
    st.markdown("""
    <div class="step-header">
        <div class="step-number">1</div>
        <div class="step-title">Load your data</div>
    </div>
    """, unsafe_allow_html=True)

    col1, col2 = st.columns(2, gap="large")

    with col1:
        st.markdown("""<div class="data-card">
            <h4>Try with sample data</h4>
            <p>10 Python tutorial documents and 15 test queries. Great for a quick demo — no setup needed.</p>
        </div>""", unsafe_allow_html=True)
        st.markdown("")
        if st.button("Load Sample Data", type="primary", use_container_width=True):
            with st.spinner("Loading sample data…"):
                documents, queries, ground_truth = load_sample_data()
            st.session_state.documents = documents
            st.session_state.queries = queries
            st.session_state.ground_truth = ground_truth
            st.session_state.data_loaded = True
            st.rerun()

    with col2:
        st.markdown("""<div class="data-card">
            <h4>Upload your own</h4>
            <p>Upload .txt or .md documents and a queries.json file with ground-truth relevance labels.</p>
        </div>""", unsafe_allow_html=True)
        st.markdown("")
        doc_files = st.file_uploader(
            "Documents (.txt, .md)",
            accept_multiple_files=True,
            type=["txt", "md"],
            label_visibility="collapsed",
        )
        queries_file = st.file_uploader(
            "Queries (.json)",
            type=["json"],
            label_visibility="collapsed",
        )

        if doc_files and queries_file:
            if st.button("Load Uploaded Data", use_container_width=True):
                with st.spinner("Processing uploaded files…"):
                    documents, queries, ground_truth = load_uploaded_data(doc_files, queries_file)
                st.session_state.documents = documents
                st.session_state.queries = queries
                st.session_state.ground_truth = ground_truth
                st.session_state.data_loaded = True
                st.rerun()

        with st.expander("Expected queries.json format"):
            st.code("""[
  {
    "query_id": "q01",
    "query": "Your question here",
    "relevant_doc_ids": ["doc_filename_without_extension"]
  }
]""", language="json")

else:
    # ══════════════════════════════════════════════════════════════════════════
    #  DATA LOADED — SUMMARY
    # ══════════════════════════════════════════════════════════════════════════
    docs = st.session_state.documents
    queries = st.session_state.queries
    total_chars = sum(len(d["content"]) for d in docs)

    col1, col2, col3, col4 = st.columns([1, 1, 1, 0.6])
    with col1:
        st.markdown(f"""<div class="stat-card">
            <div class="stat-value">{len(docs)}</div>
            <div class="stat-label">Documents</div>
        </div>""", unsafe_allow_html=True)
    with col2:
        st.markdown(f"""<div class="stat-card">
            <div class="stat-value">{len(queries)}</div>
            <div class="stat-label">Test Queries</div>
        </div>""", unsafe_allow_html=True)
    with col3:
        st.markdown(f"""<div class="stat-card">
            <div class="stat-value">{total_chars:,}</div>
            <div class="stat-label">Total Characters</div>
        </div>""", unsafe_allow_html=True)
    with col4:
        st.markdown("<div style='height:0.5rem'></div>", unsafe_allow_html=True)
        if st.button("Change data", type="secondary", use_container_width=True):
            st.session_state.data_loaded = False
            st.session_state.results_df = None
            st.session_state.per_query_results = None
            st.rerun()

    with st.expander("Preview loaded data", expanded=False):
        tab_docs, tab_queries = st.tabs(["Documents", "Queries"])
        with tab_docs:
            for doc in docs[:3]:
                st.markdown(f"**{doc['doc_id']}**")
                st.text(doc["content"][:300] + "...")
                st.markdown("---")
        with tab_queries:
            for q in queries[:5]:
                relevant = st.session_state.ground_truth.get(q["query_id"], set())
                st.markdown(f"**{q['query_id']}**: {q['query']}")
                st.caption(f"Relevant: {', '.join(relevant)}")

    # ══════════════════════════════════════════════════════════════════════════
    #  STEP 2: RUN
    # ══════════════════════════════════════════════════════════════════════════
    st.markdown('<hr class="soft-divider">', unsafe_allow_html=True)

    st.markdown("""
    <div class="step-header">
        <div class="step-number">2</div>
        <div class="step-title">Run benchmark</div>
    </div>
    """, unsafe_allow_html=True)

    # Validation
    can_run = True
    warnings = []
    if not chunker_names:
        warnings.append("Select at least one **chunking strategy** in the sidebar.")
        can_run = False
    if not embedder_names:
        warnings.append("Select at least one **embedding model** in the sidebar.")
        can_run = False
    if not retriever_names:
        warnings.append("Select at least one **retrieval method** in the sidebar.")
        can_run = False
    if (embed_openai_small or embed_openai_large) and not api_keys.get("openai"):
        warnings.append("Enter your **OpenAI API key** in the sidebar.")
        can_run = False
    if embed_cohere and not api_keys.get("cohere"):
        warnings.append("Enter your **Cohere API key** in the sidebar.")
        can_run = False

    for w in warnings:
        st.warning(w)

    if ret_hybrid and not ret_dense:
        st.info("Hybrid retrieval needs Vector Search — it will be enabled automatically.")

    if can_run:
        st.markdown(
            f"Ready to test **{n_combos}** combinations: "
            f"**{len(chunker_names)}** chunker(s) x **{len(embedder_names)}** embedder(s) x **{len(retriever_names)}** retriever(s)"
        )

        if st.button(
            f"Run Benchmark ({n_combos} combination{'s' if n_combos != 1 else ''})",
            type="primary",
            use_container_width=True,
        ):
            from rag_benchkit.runner import run_benchmark

            with st.status("Running benchmark…", expanded=True) as status_box:
                progress_bar = st.progress(0)
                status_text = st.empty()

                def on_progress(pct, message):
                    progress_bar.progress(pct)
                    status_text.markdown(f"**{message}**")

                results_df, per_query = run_benchmark(
                    documents=st.session_state.documents,
                    queries=st.session_state.queries,
                    ground_truth=st.session_state.ground_truth,
                    chunker_names=chunker_names,
                    embedder_names=embedder_names,
                    retriever_names=retriever_names,
                    top_k=top_k,
                    api_keys=api_keys,
                    progress_callback=on_progress,
                )

                st.session_state.results_df = results_df
                st.session_state.per_query_results = per_query
                progress_bar.progress(100)
                status_box.update(label="Benchmark complete!", state="complete", expanded=False)

            st.rerun()

    # ══════════════════════════════════════════════════════════════════════════
    #  STEP 3: RESULTS
    # ══════════════════════════════════════════════════════════════════════════
    if st.session_state.results_df is not None:
        import plotly.express as px
        import plotly.graph_objects as go
        import pandas as pd

        st.markdown('<hr class="soft-divider">', unsafe_allow_html=True)

        st.markdown("""
        <div class="step-header">
            <div class="step-number">3</div>
            <div class="step-title">Results</div>
        </div>
        """, unsafe_allow_html=True)

        df = st.session_state.results_df
        per_query = st.session_state.per_query_results

        # ── Winner banner ───────────────────────────────────────────────────
        best_row = df.loc[df["recall@k"].idxmax()]
        st.markdown(f"""
        <div class="winner-banner">
            <div class="trophy">🏆</div>
            <div class="winner-text">
                <h3>Best: {best_row['chunker']}  +  {best_row['embedder']}  +  {best_row['retriever']}</h3>
                <p>Recall@{top_k} {best_row['recall@k']:.3f} &nbsp;&bull;&nbsp; Precision@{top_k} {best_row['precision@k']:.3f} &nbsp;&bull;&nbsp; MRR {best_row['mrr']:.3f} &nbsp;&bull;&nbsp; NDCG {best_row['ndcg@k']:.3f}</p>
            </div>
        </div>
        """, unsafe_allow_html=True)

        st.markdown("")

        # ── Tabs ────────────────────────────────────────────────────────────
        tab_leader, tab_heat, tab_charts, tab_details = st.tabs([
            "Leaderboard", "Heatmaps", "Charts", "Per-Query Details"
        ])

        # ── Leaderboard ─────────────────────────────────────────────────────
        with tab_leader:
            with st.spinner("Building leaderboard…"):
                display_df = df.copy().sort_values("recall@k", ascending=False).reset_index(drop=True)
                display_df.insert(0, "Rank", range(1, len(display_df) + 1))

                metric_cols = [c for c in display_df.columns if c not in [
                    "Rank", "chunker", "embedder", "retriever", "num_chunks", "avg_chunk_size", "error"
                ]]

                styled = (
                    display_df.style
                    .format({col: "{:.3f}" for col in metric_cols})
                    .background_gradient(subset=["recall@k"], cmap="Greens", vmin=0, vmax=1)
                    .background_gradient(subset=["precision@k"], cmap="Greens", vmin=0, vmax=1)
                    .background_gradient(subset=["mrr"], cmap="Blues", vmin=0, vmax=1)
                    .background_gradient(subset=["ndcg@k"], cmap="Blues", vmin=0, vmax=1)
                )

            st.dataframe(styled, use_container_width=True, hide_index=True, height=400)

            col_csv, col_json, _ = st.columns([1, 1, 3])
            with col_csv:
                st.download_button(
                    "Download CSV",
                    display_df.to_csv(index=False),
                    "rag_benchkit_results.csv",
                    "text/csv",
                    use_container_width=True,
                )
            with col_json:
                st.download_button(
                    "Download JSON",
                    display_df.to_json(orient="records", indent=2),
                    "rag_benchkit_results.json",
                    "application/json",
                    use_container_width=True,
                )

        # ── Heatmaps ────────────────────────────────────────────────────────
        with tab_heat:
            hm_col1, hm_col2 = st.columns([1, 3])
            with hm_col1:
                metric_choice = st.selectbox(
                    "Metric",
                    ["recall@k", "precision@k", "mrr", "ndcg@k", "map@k", "hit_rate@k"],
                    index=0,
                )

            with st.spinner(f"Rendering heatmaps for {metric_choice}…"):
                retriever_types = df["retriever"].unique()
                for ret_type in retriever_types:
                    subset = df[df["retriever"] == ret_type]
                    if len(subset) == 0:
                        continue

                    st.markdown(f"**{ret_type} Retrieval**")

                    pivot = subset.pivot_table(
                        index="chunker",
                        columns="embedder",
                        values=metric_choice,
                        aggfunc="first",
                    )

                    fig = px.imshow(
                        pivot,
                        text_auto=".3f",
                        color_continuous_scale="Greens",
                        aspect="auto",
                        labels={"x": "Embedding Model", "y": "Chunking Strategy", "color": metric_choice},
                    )
                    fig.update_layout(
                        height=max(280, len(pivot) * 90 + 60),
                        margin=dict(l=10, r=10, t=30, b=10),
                        paper_bgcolor="rgba(0,0,0,0)",
                        plot_bgcolor="rgba(0,0,0,0)",
                        font=dict(color="#1A1A2E"),
                        coloraxis_colorbar=dict(
                            thickness=15,
                            len=0.8,
                        ),
                    )
                    fig.update_xaxes(side="bottom")
                    st.plotly_chart(fig, use_container_width=True, key=f"heatmap_{ret_type}_{metric_choice}")

        # ── Charts ──────────────────────────────────────────────────────────
        with tab_charts:
            chart_metric = st.selectbox(
                "Metric to chart",
                ["recall@k", "precision@k", "mrr", "ndcg@k", "map@k", "hit_rate@k"],
                index=0,
                key="chart_metric_select",
            )

            with st.spinner("Rendering charts…"):
                # Ranked horizontal bar — all configurations
                st.markdown(f"**All Configurations Ranked by {chart_metric}**")
                ranked = df.copy().sort_values(chart_metric, ascending=True)
                ranked["config"] = ranked["chunker"] + " · " + ranked["embedder"] + " · " + ranked["retriever"]

                fig_rank = px.bar(
                    ranked,
                    x=chart_metric,
                    y="config",
                    orientation="h",
                    color=chart_metric,
                    color_continuous_scale="Blues",
                    range_color=[0, 1],
                    labels={chart_metric: chart_metric, "config": ""},
                    text=ranked[chart_metric].map("{:.3f}".format),
                )
                fig_rank.update_layout(
                    height=max(300, len(ranked) * 44 + 60),
                    margin=dict(l=10, r=10, t=10, b=10),
                    paper_bgcolor="rgba(0,0,0,0)",
                    plot_bgcolor="rgba(0,0,0,0)",
                    font=dict(color="#1A1A2E"),
                    coloraxis_showscale=False,
                    yaxis=dict(tickfont=dict(size=12)),
                )
                fig_rank.update_traces(textposition="outside")
                fig_rank.update_xaxes(range=[0, 1.1], gridcolor="#F3F4F6")
                st.plotly_chart(fig_rank, use_container_width=True, key="chart_ranked")

                # Multi-metric grouped bar — compare configs across all metrics
                st.markdown("**Multi-Metric Comparison (all configurations)**")
                metric_cols_all = ["recall@k", "precision@k", "mrr", "ndcg@k"]
                available_metrics_all = [m for m in metric_cols_all if m in df.columns]
                df_melt = df.copy()
                df_melt["config"] = df_melt["chunker"] + " · " + df_melt["embedder"] + " · " + df_melt["retriever"]
                df_melt = df_melt[["config"] + available_metrics_all].melt(
                    id_vars="config", var_name="Metric", value_name="Score"
                )
                fig_multi = px.bar(
                    df_melt,
                    x="config",
                    y="Score",
                    color="Metric",
                    barmode="group",
                    color_discrete_sequence=["#5B6ABF", "#7C3AED", "#10B981", "#F59E0B"],
                    labels={"config": "Configuration", "Score": "Score"},
                )
                fig_multi.update_layout(
                    height=420,
                    margin=dict(l=10, r=10, t=10, b=120),
                    paper_bgcolor="rgba(0,0,0,0)",
                    plot_bgcolor="rgba(0,0,0,0)",
                    font=dict(color="#1A1A2E"),
                    xaxis=dict(tickangle=-30, tickfont=dict(size=11)),
                    yaxis=dict(gridcolor="#F3F4F6", range=[0, 1.05]),
                    legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0),
                )
                st.plotly_chart(fig_multi, use_container_width=True, key="chart_multi_metric")

                # Radar chart — best configuration profile
                st.markdown("**Best Configuration — Metric Profile**")
                radar_metrics = ["precision@k", "recall@k", "mrr", "ndcg@k", "map@k", "hit_rate@k"]
                available_metrics = [m for m in radar_metrics if m in best_row.index]
                values = [best_row[m] for m in available_metrics]
                values.append(values[0])
                labels = available_metrics + [available_metrics[0]]

                fig_radar = go.Figure(data=go.Scatterpolar(
                    r=values,
                    theta=labels,
                    fill="toself",
                    fillcolor="rgba(91, 106, 191, 0.15)",
                    line=dict(color="#5B6ABF", width=2.5),
                    marker=dict(size=6, color="#5B6ABF"),
                    name=f"{best_row['chunker']} · {best_row['embedder']} · {best_row['retriever']}",
                ))
                fig_radar.update_layout(
                    polar=dict(
                        radialaxis=dict(visible=True, range=[0, 1], gridcolor="#E5E7EB", linecolor="#E5E7EB"),
                        angularaxis=dict(gridcolor="#E5E7EB", linecolor="#E5E7EB"),
                        bgcolor="rgba(0,0,0,0)",
                    ),
                    height=420,
                    margin=dict(l=80, r=80, t=30, b=30),
                    paper_bgcolor="rgba(0,0,0,0)",
                    font=dict(color="#1A1A2E"),
                    showlegend=True,
                    legend=dict(orientation="h", yanchor="top", y=-0.05, xanchor="center", x=0.5),
                )
                st.plotly_chart(fig_radar, use_container_width=True, key="chart_radar")

        # ── Per-Query Details ───────────────────────────────────────────────
        with tab_details:
            if per_query:
                config_options = list(per_query.keys())
                selected_config = st.selectbox("Configuration", config_options)

                if selected_config:
                    with st.spinner("Loading per-query breakdown…"):
                        pq_data = per_query[selected_config]
                        pq_df = pd.DataFrame(pq_data)

                    show_misses = st.toggle("Show only misses", value=False)
                    if show_misses and "hit" in pq_df.columns:
                        pq_df = pq_df[~pq_df["hit"]]

                    st.dataframe(pq_df, use_container_width=True, hide_index=True)
            else:
                st.info("Run a benchmark to see per-query details.")
