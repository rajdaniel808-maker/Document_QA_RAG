from sentence_transformers import SentenceTransformer
import streamlit as st


@st.cache_resource
def load_embedding_model():
    model = SentenceTransformer("all-MiniLm-L6-v2")

    return model

model = load_embedding_model()

def generate_embeddings(text_chunks):
    embeddings = model.encode(text_chunks)

    return embeddings