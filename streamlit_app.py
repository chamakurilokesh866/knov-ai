"""Optional Streamlit demo UI.

The core project needs no third-party packages. This file is only a
thin demo shell: install the optional extra and run it with

    pip install -r requirements-optional.txt
    streamlit run streamlit_app.py
"""

from pathlib import Path

try:
    import streamlit as st
except ImportError:  # pragma: no cover - exercised only without the extra
    raise SystemExit(
        "Streamlit is not installed. Run: pip install -r requirements-optional.txt"
    )

from rag import HybridRetriever, answer_question, ingest_many

ROOT = Path(__file__).resolve().parent


@st.cache_resource
def load_retriever() -> HybridRetriever:
    return HybridRetriever(ingest_many([
        (ROOT / "data" / "corpus", "corpus"),
        (ROOT / "data" / "datasets", "dataset"),
    ]))


def main() -> None:
    st.set_page_config(page_title="WiseNtry AI", page_icon="🎓")
    st.title("WiseNtry AI")
    st.caption(
        "Hybrid BM25 + TF-IDF retrieval · citations · abstention · EN/DE. "
        "Answers come only from the corpus documents and datasets."
    )
    question = st.text_input(
        "Ask in English or German",
        placeholder="Wie viele Stunden pro Woche darf ein Werkstudent arbeiten?",
    )
    top_k = st.slider("Chunks to retrieve (top-k)", 1, 10, 5)
    retriever = load_retriever()
    sources = ["All sources"] + sorted({c.source for c in retriever.chunks})
    source = st.selectbox("Source filter", sources)
    if st.button("Ask") and question.strip():
        answer = answer_question(
            retriever, question, top_k=top_k,
            source=None if source == "All sources" else source,
        )
        st.write(answer.text)
        st.caption(
            f"confidence {answer.confidence:.2f} · mode {answer.mode} · "
            f"abstained {answer.abstained}"
        )
        with st.expander("Retrieved chunks"):
            for result in answer.results:
                st.markdown(
                    f"**{result.chunk.source} — {result.chunk.heading}** "
                    f"(score {result.score:.4f}, BM25 {result.bm25_score:.2f}, "
                    f"TF-IDF {result.tfidf_score:.3f})"
                )
                st.write(result.chunk.text)


if __name__ == "__main__":
    main()
