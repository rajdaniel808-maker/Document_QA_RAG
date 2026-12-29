import faiss
import numpy as np

def create_vector_store(embeddings):
    embeddings = np.array(embeddings).astype("float32")

    #Get the number of dimensions
    dimension = embeddings.shape[1]
    # Create FAISS index
    index = faiss.IndexFlatL2(dimension)

    index.add(embeddings)

    return index
def search_vector_store(query_embedding,index,text_chunks,k=3):

    #Convert embedding into a numpy array(floattype)
    query_embedding = np.array(query_embedding).astype("float32")

    distances,indices = index.search(query_embedding,k)

    retrieved_chunks = []

    for i in indices[0]:
        retrieved_chunks.append(text_chunks[i])
    return retrieved_chunks
print("...")

