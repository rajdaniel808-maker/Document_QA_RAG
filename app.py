from modules.pdf_processor import extract_text_from_pdf
from modules.text_chunker import split_text_into_chunks
from modules.embeddings import generate_embeddings
from modules.vector_store import create_vector_store, search_vector_store
import streamlit as st
import os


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


uploaded_file = st.file_uploader("Choose a PDF File",type=["pdf"])

if uploaded_file is not None:
    st.success(f"Uploaded successfully:{uploaded_file.name}")
    os.makedirs("data/uploaded_documents",exist_ok=True)
    pdf_path = os.path.join("data/uploaded_documents",uploaded_file.name)

    with open(pdf_path,"wb") as file:
        file.write(uploaded_file.getbuffer())

    #Extract text from PDF
    extracted_text = extract_text_from_pdf(pdf_path)

    # Split extracted text into chunks
    chunks = split_text_into_chunks(extracted_text)
    # Generate embeddings
    embeddings = generate_embeddings(chunks)

    # Create FAISS vector database
    vector_store = create_vector_store(embeddings)

    st.success("FAISS vector database created successfully!")

    st.write("Total vectors stored:", vector_store.ntotal)

    st.success("Embeddings generated successfully!")

    st.write("Total embeddings:", len(embeddings))

    st.write("Embedding dimensions:", embeddings.shape)

    st.success("Text chunking completed successfully!")

    st.write("Total chunks created:", len(chunks))

    # Display chunks
    with st.expander("View Text Chunks"):

        for i, chunk in enumerate(chunks):

            st.write(f"Chunk {i + 1}")

            st.write(chunk)

            st.divider()

    st.success("PDF text extracted successfully!")

    #Display extracted text 
    with st.expander("View Extracted PDF"):
        st.write(extracted_text)



#Question Section

st.subheader("Ask a Question")

question = st.text_input("Ask a Question")


if st.button("Ask Question"):

    if uploaded_file is None:
        st.warning("Please upload a PDF first.")

    elif not question.strip():
        st.warning("Please enter a question.")

    else:

       # Generate embedding for the user's question
       query_embedding = generate_embeddings([question])

       # Retrieve the 3 most relevant chunks
       retrieved_chunks = search_vector_store(
            query_embedding,
            vector_store,
            chunks,
            k=3
            )

       st.success("Relevant information retrieved successfully!")

       # Display retrieved chunks
       st.subheader("Retrieved Context")

       for i, chunk in enumerate(retrieved_chunks):

           st.write(f"Result {i + 1}")

           st.write(chunk)

           st.divider()
# Answer section
st.subheader("Answer")

st.write("Your answer will appear here.")

