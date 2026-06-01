import streamlit as st
from backend import run_financial_system
import time



st.markdown(
"""
<style>

.main {
    padding-top: 1rem;
}

.stButton>button {
    width: 100%;
}

</style>
""",
unsafe_allow_html=True
)

st.set_page_config(
    page_title="Financial Intelligence RAG",
    page_icon="📈",
    layout="wide"
)
st.markdown(
"""
# 📈 Financial Intelligence RAG

### Hybrid Search + Reranking + Financial Analysis
"""
)


st.markdown(
"""
Analyze earnings calls, SEC filings, and AI strategy using:

- Hybrid Search (FAISS + BM25)
- Cross Encoder Reranking
- Context Compression
- Grounded Financial Analysis
"""
)


col1, col2, col3 = st.columns(3)

with col1:
    st.metric("Companies", "4")

with col2:
    st.metric("Documents", "SEC + Earnings")

with col3:
    st.metric("Model", "Mistral")

st.divider()

with st.sidebar:

    st.header("Project Overview")

    st.write("""
    Features:

    • Hybrid Search (FAISS + BM25)

    • Cross Encoder Reranking

    • Context Compression

    • Grounded Financial Analysis

    • Company Comparison Engine
    """)

    st.divider()

    with st.expander("Tech Stack"):

        st.write("""
        - FAISS
        - BM25
        - Sentence Transformers
        - Cross Encoder
        - Mistral
        - Streamlit
        """)


query = st.text_area(
    "Ask a Financial Question",
    placeholder="""
Compare Amazon and Microsoft AI strategy

What are Amazon's AI investments and risks?

How optimistic is Nvidia about AI growth?
""",
    height=120
)


col1, col2, col3 = st.columns(3)

with col1:
    if st.button("Amazon AI Risks"):
        query = "What are Amazon's AI investments and risks?"

with col2:
    if st.button("Amazon vs Microsoft"):
        query = "Compare Amazon and Microsoft AI strategy"

with col3:
    if st.button("Nvidia AI Growth"):
        query = "How optimistic is Nvidia about AI growth?"

if st.button("Analyze"):

    start = time.time()

    with st.spinner(
        "Running Hybrid Search + Reranking..."
    ):

        answer, sources, docs = run_financial_system(query)

    end = time.time()

    st.metric(
        "Response Time",
        f"{end-start:.2f}s"
    )

    st.subheader("📊 Financial Analysis")

    st.markdown(answer)

    st.divider()

    st.subheader("📄 Sources Used")

    for source in sources:
        st.write(f"• {source}")
