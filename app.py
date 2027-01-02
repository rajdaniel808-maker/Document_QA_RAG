import streamlit as st
import os
import hashlib

from modules.pdf_processor import extract_text_from_pdf
from modules.text_chunker import split_text_into_chunks
from modules.embeddings import generate_embeddings
from modules.vector_store import create_vector_store
from modules.rag_pipeline import answer_question


# --------------------------------------------------
# PAGE CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="Document Q&A Assistant",
    page_icon="📄",
    layout="wide"
)


# --------------------------------------------------
# SESSION STATE
# --------------------------------------------------

if "chat_history" not in st.session_state:
    st.session_state.chat_history = []

if "document_key" not in st.session_state:
    st.session_state.document_key = None


# --------------------------------------------------
# CUSTOM CSS
# --------------------------------------------------

st.markdown("""
<style>

/* Main application background */

.stApp {
    background-color: #f4f7fc;
}

/* Main content spacing */

.block-container {
    padding-top: 1rem !important;
    padding-bottom: 1rem !important;
    max-width: 100% !important;
}

/* Header */

header[data-testid="stHeader"] {
    height: 2rem;
    background: transparent;
}


/* ------------------------------------------
   SIDEBAR
------------------------------------------ */

/* Sidebar background */

[data-testid="stSidebar"],
[data-testid="stSidebar"] > div,
[data-testid="stSidebarContent"] {
    background-color: #102d55 !important;
}

/* Sidebar headings and normal text */

[data-testid="stSidebar"] h1,
[data-testid="stSidebar"] h2,
[data-testid="stSidebar"] h3,
[data-testid="stSidebar"] p,
[data-testid="stSidebar"] label {
    color: #ffffff !important;
}

/* Sidebar dividers */

[data-testid="stSidebar"] hr {
    border-color: #426080;
}


/* ------------------------------------------
   PDF UPLOADER
------------------------------------------ */

/* Uploader container */

[data-testid="stSidebar"] [data-testid="stFileUploader"] {
    background-color: #1c4775 !important;
    border: 1px dashed #8bb9e8 !important;
    border-radius: 12px;
    padding: 10px;
}

/* Uploader dropzone */

[data-testid="stSidebar"] [data-testid="stFileUploaderDropzone"] {
    background-color: #1c4775 !important;
    border: none !important;
}

/* Dropzone text */

[data-testid="stSidebar"] [data-testid="stFileUploaderDropzone"] * {
    color: #ffffff !important;
    -webkit-text-fill-color: #ffffff !important;
}

/* Browse button */

[data-testid="stSidebar"] [data-testid="stFileUploader"] button {
    background-color: #147eea !important;
    color: #ffffff !important;
    -webkit-text-fill-color: #ffffff !important;
    border: none !important;
}

/* Original uploaded PDF preview */

[data-testid="stSidebar"] [data-testid="stFileUploaderFile"] {
    background-color: #ffffff !important;
}

/* FIX: Filename beside the black file icon */

[data-testid="stSidebar"] [data-testid="stFileUploaderFile"] span,
[data-testid="stSidebar"] [data-testid="stFileUploaderFile"] p,
[data-testid="stSidebar"] [data-testid="stFileUploaderFile"] div {
    color: #1f2937 !important;
    -webkit-text-fill-color: #1f2937 !important;
}

/* Keep the original uploader preview text dark */

[data-testid="stSidebar"] [data-testid="stFileUploaderFile"] * {
    color: #1f2937 !important;
    -webkit-text-fill-color: #1f2937 !important;
}


/* ------------------------------------------
   CHAT MESSAGES
------------------------------------------ */

[data-testid="stChatMessage"] {
    border-radius: 14px;
    border: 1px solid #e2e8f0;
    background-color: #ffffff;
}


/* ------------------------------------------
   CHAT INPUT
------------------------------------------ */

[data-testid="stChatInput"] {
    border-radius: 14px;
}

</style>
""", unsafe_allow_html=True)


# --------------------------------------------------
# DOCUMENT PROCESSING
# --------------------------------------------------

@st.cache_resource
def process_document(pdf_path, file_bytes):

    # Extract PDF text

    extracted_text = extract_text_from_pdf(pdf_path)

    # Split text into chunks

    chunks = split_text_into_chunks(extracted_text)

    # Generate embeddings

    embeddings = generate_embeddings(chunks)

    # Create FAISS vector store

    vector_store = create_vector_store(embeddings)

    return extracted_text, chunks, vector_store


# --------------------------------------------------
# SIDEBAR
# --------------------------------------------------

with st.sidebar:

    st.markdown("## 📄 DocuAI")

    st.markdown("---")

    st.subheader("Upload Document")

    # Original Streamlit PDF uploader

    uploaded_file = st.file_uploader(
        "Choose a PDF file",
        type=["pdf"]
    )

    # Initialize document variables

    extracted_text = None
    chunks = None
    vector_store = None

    if uploaded_file is not None:

        os.makedirs(
            "data/uploaded_documents",
            exist_ok=True
        )

        pdf_path = os.path.join(
            "data/uploaded_documents",
            uploaded_file.name
        )

        file_bytes = uploaded_file.getvalue()

        # Save uploaded PDF

        with open(pdf_path, "wb") as file:
            file.write(file_bytes)

        # Identify uploaded document

        document_hash = hashlib.sha256(
            file_bytes
        ).hexdigest()

        # Reset conversation for a new document

        if st.session_state.document_key != document_hash:

            st.session_state.chat_history = []

            st.session_state.document_key = document_hash

        # Process document

        with st.spinner("Processing document..."):

            extracted_text, chunks, vector_store = process_document(
                pdf_path,
                file_bytes
            )

        st.markdown(
            "🟢 **Document loaded successfully!**"
        )

        st.markdown("---")

        st.subheader("Document Details")

        # Display document filename

        st.markdown(
            f"📄 **{uploaded_file.name}**"
        )

        st.caption(
            f"File size: {uploaded_file.size / (1024 * 1024):.2f} MB"
        )

        st.caption(
            f"Total chunks: {len(chunks)}"
        )

        # Document information

        st.markdown("### ℹ️ Document Information")

        st.caption(
            f"Total characters: {len(extracted_text)}"
        )

        st.caption(
            f"Total chunks: {len(chunks)}"
        )

        st.caption(
            f"File size: {uploaded_file.size / 1024:.2f} KB"
        )

    else:

        st.markdown(
            "Upload a PDF to get started."
        )

    st.markdown("---")

    st.caption("RAG Powered • Streamlit • Ollama")


# --------------------------------------------------
# MAIN HEADER
# --------------------------------------------------

col1, col2 = st.columns([4, 1])

with col1:

    st.title("🤖 Document Q&A Assistant")

    st.caption("Ask anything about your PDF using RAG")

with col2:

    st.success("● Powered by Ollama")

st.divider()


# --------------------------------------------------
# MAIN CHAT WORKSPACE
# --------------------------------------------------

st.subheader("💬 Chat with Your Document")

if uploaded_file is None:

    st.info(
        "📄 Upload a PDF from the sidebar to start asking questions."
    )

else:

    if not st.session_state.chat_history:

        st.markdown(
            "Your document is ready! Ask me anything about its content."
        )

    # Display conversation

    for chat in st.session_state.chat_history:

        with st.chat_message("user"):

            st.write(chat["question"])

        with st.chat_message("assistant", avatar="🤖"):

            st.write(chat["answer"])


# --------------------------------------------------
# QUESTION INPUT
# --------------------------------------------------

question = st.chat_input(
    "Ask a question about your document...",
    disabled=(uploaded_file is None)
)


if question:

    with st.spinner("Finding the answer..."):

        answer_stream, _ = answer_question(
            question,
            vector_store,
            chunks,
            st.session_state.chat_history
        )

    # Display answer gradually
    with st.chat_message("assistant"):
        answer = st.write_stream(answer_stream)

    # Save conversation
    st.session_state.chat_history.append({
        "question": question,
        "answer": answer
    })

    # Refresh application
    st.rerun()