import numpy as np
from pathlib import Path
from langchain_ollama import OllamaLLM, OllamaEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

# 1. Load Document
text =Path("read.txt").read_text(encoding="utf-8")
# 2. Split Text
splitter = RecursiveCharacterTextSplitter(
    chunk_size=500,
    chunk_overlap=80
)

chunks = splitter.split_text(text)

# 3. Create Embeddings
embeddings = OllamaEmbeddings(
    model="nomic-embed-text"
)

vectors = embeddings.embed_documents(chunks)

# 4. Load LLM
llm = OllamaLLM(model="llama3.2")

print("RAG Application Ready!")

# 5. Ask Questions
while True:
    question = input("\nAsk your question: ")

    if question.lower() == "exit":
        break

    # 6. Retrieve Relevant Chunks
    query_vector = embeddings.embed_query(question)

    scores = []

    for vector in vectors:
        similarity = np.dot(query_vector, vector) / (
            np.linalg.norm(query_vector) *
            np.linalg.norm(vector)
        )
        scores.append(similarity)

    top_indices = np.argsort(scores)[-3:][::-1]

    context = "\n".join(
        chunks[i] for i in top_indices
    )

    # 7. Generate Answer
    prompt = f"""
    Answer only using the given context.

    Context:
    {context}

    Question:
    {question}
    """

    answer = llm.invoke(prompt)

    print("\nAnswer:", answer)