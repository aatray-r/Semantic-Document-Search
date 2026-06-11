# ui/app.py
# Streamlit UI — the only file a user interacts with.
# Run with: streamlit run ui/app.py
#
# Layout:
#   Sidebar  → indexing controls (folder, db path, chunk size, index button)
#   Main     → search box + results

import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import streamlit as st
from core.pipeline import index_folder, search_query
from config import DEFAULT_CHUNK_SIZE, DEFAULT_DB_PATH, DEFAULT_TOP_K

# ── Page config ───────────────────────────────────────────────────────────────
st.set_page_config(page_title="Semantic Search", page_icon="🔍", layout="wide")
st.title("🔍 Semantic Document Search")
st.caption("Search PDFs, DOCX, TXT, and PPTX files using natural language.")

# ── Sidebar: Indexing ─────────────────────────────────────────────────────────
with st.sidebar:
    st.header("📁 Index Documents")

    folder_path = st.text_input(
        "Document folder path",
        placeholder="e.g. Desktop/papers",
        help="Folder containing your PDF/DOCX/TXT/PPTX files.",
    )

    db_path = st.text_input(
        "Vector DB save location",
        value=DEFAULT_DB_PATH,
        help="Where ChromaDB will store the indexed data on disk.",
    )

    chunk_size = st.slider(
        "Chunk size (characters)",
        min_value=100,
        max_value=1500,
        value=DEFAULT_CHUNK_SIZE,
        step=50,
        help="Smaller chunks = more precise results. Larger = more context per result.",
    )

    st.divider()

    index_btn = st.button("⚡ Start Indexing", use_container_width=True, type="primary")

    # Run indexing when button is clicked
    if index_btn:
        if not folder_path:
            st.error("Please enter a folder path.")
        elif not os.path.isdir(folder_path):
            st.error("That folder doesn't exist.")
        else:
            with st.spinner("Indexing... this may take a minute."):
                summary = index_folder(folder_path, db_path, chunk_size)
            st.success(summary)

# ── Main: Search ──────────────────────────────────────────────────────────────
st.header("Search")

query = st.text_input(
    "Enter your query"
)

top_k = st.slider("Number of results", min_value=1, max_value=15, value=DEFAULT_TOP_K)

search_btn = st.button("🔍 Search", type="primary")

# Run search when button clicked OR when user presses Enter in the text box
if search_btn and query.strip():
    if not os.path.exists(db_path):
        st.warning("No index found at that DB path. Index some documents first.")
    else:
        with st.spinner("Searching..."):
            results = search_query(query, db_path, top_k)

        if not results:
            st.info("No results found.")
        else:
            st.markdown(f"**{len(results)} results for:** *{query}*")
            st.divider()

            for i, r in enumerate(results, 1):
                # Score as a progress bar (score is 0–1, higher = better)
                with st.container():
                    col1, col2 = st.columns([5, 1])
                    with col1:
                        st.markdown(f"**Result {i}** — `{r['source']}`")
                    with col2:
                        st.metric("Score", r["score"])

                    st.progress(r["score"], text="")
                    st.write(r["text"])
                    st.divider()
