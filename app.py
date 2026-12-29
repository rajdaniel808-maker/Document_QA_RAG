from modules.pdf_processor import extract_text_from_pdf
from modules.text_chunker import split_text_into_chunks
from modules.embeddings import generate_embeddings
from modules.vector_store import create_vector_store, search_vector_store
import streamlit as st

st.set_page_config(
    page_title="Document Q&A Assistant",
    page_icon="📄",
    layout="centered"
)

# Application title
st.title("📄 Document Q&A Assistant")

st.write("Upload a PDF document and ask questions about its content.")


# PDF upload section
st.subheader("Upload Document")
