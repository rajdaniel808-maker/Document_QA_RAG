import time

from modules.embeddings import generate_embeddings
from modules.vector_store import search_vector_store
from modules.llm import generate_answer


def answer_question(question, vector_store, text_chunks, chat_history):

    # 1. Question Embedding
    start = time.time()

    question_embedding = generate_embeddings([question])

    print("Embedding Time:", round(time.time() - start, 2), "seconds")


    # 2. FAISS Search
    start = time.time()

    retrieved_chunks = search_vector_store(
        question_embedding,
        vector_store,
        text_chunks,
        k=5
    )

    print("FAISS Search Time:", round(time.time() - start, 2), "seconds")


    # 3. Context Preparation
    context = "\n\n".join(retrieved_chunks)


    # 4. LLM Generation
    start = time.time()

    answer = generate_answer(context, question, chat_history)

    print("Total LLM Time:", round(time.time() - start, 2), "seconds")


    return answer, retrieved_chunks