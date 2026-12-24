import streamlit as st
from rag import load_chunks, embed, retrieve, answer

st.title("Ask your PDF")
pdf = st.file_uploader("Upload a PDF", type="pdf")

if pdf:
    if st.session_state.get("file_id") != pdf.file_id:
        chunks = load_chunks(pdf)
        if not chunks:
            st.error("No text found. Scanned PDFs are not supported.")
            st.stop()
        st.session_state.chunks = chunks
        st.session_state.vectors = embed([c["text"] for c in chunks])
        st.session_state.file_id = pdf.file_id

    question = st.text_input("Your question")
    if question:
        found = retrieve(question, st.session_state.chunks, st.session_state.vectors)
        try:
            st.write(answer(question, found))
        except Exception as e:
            st.error(f"LLM call failed: {e}")
        with st.expander("Retrieved chunks"):
            for c in found:
                st.markdown(f"**Page {c['page']}**")
                st.write(c["text"])
