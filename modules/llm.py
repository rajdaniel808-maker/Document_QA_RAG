from langchain_ollama import OllamaLLM

import time

llm = OllamaLLM(model="llama3.2:3b",num_predict=256,temperature=0)


def generate_answer(context,question,chat_history):

    start_time = time.time()

    prompt = f"""
            You are a helpful document question-answering assistant.

            Use only the information available in the provided document context.

            Previous Conversation:
            {chat_history}

            Context:
            {context}

            Current Question:
            {question}

            Instructions:
            1. Understand the current question using the previous conversation.
            2. If the question contains references such as "it", "its", "that" or "the second one", use the conversation history to understand them.
            3. Answer using only information supported by the document context.
            4. Include all relevant information available in the context.
            5. If the answer is unavailable in the context, say:
            "The information is not available in the document."
            Answer:
             """
    print("Prompt Length",len(prompt))
    response = llm.invoke(prompt)

    for chunk in llm.stream(prompt):
        yield chunk
    print("Response Time",len(response))
    end_time= time.time()
    print("Time is:",round(end_time-start_time,2),"seconds")

    