
import os
import faiss
import numpy as np
from sentence_transformers import SentenceTransformer
import ollama

embedding_model = SentenceTransformer("all-MiniLM-L6-v2")

def load_documents(folder_path: str):
    documents = []

    for filename in os.listdir(folder_path):
        if filename.endswith(".txt"):
            file_path = os.path.join(folder_path, filename)

            with open(file_path, "r", encoding="utf-8") as f:
                documents.append(f.read())

    return documents

def chunk_text(text: str, chunk_size=300, overlap=50):
    chunks = []
    pointer = 0

    while pointer < len(text):
        chunk = text[pointer : pointer + chunk_size]
        chunks.append(chunk)

        pointer += (chunk_size - overlap)

    return chunks

def build_faiss_index(chunks):
    embeddings = embedding_model.encode(chunks)

    dim = embeddings.shape[1]
    index = faiss.IndexFlatL2(dim)

    index.add(np.array(embeddings))

    return index

def retrieve_top_k(query, index, chunks, k=3):
    query_embedding = embedding_model.encode([query])

    distances, indices = index.search(np.array(query_embedding), k)

    return [chunks[i] for i in indices[0]]

def generate_answer(query, context_chunks, model="llama3"):
    context = "\n\n".join(context_chunks)

    prompt = f"""
You are a strict question-answering system.

Rules:
- Only use the given context
- Do not assume or hallucinate
- If answer is missing, say: "Not found in document"

Context:
{context}

Question:
{query}

Answer:
"""

    response = ollama.chat(
        model=model,
        messages=[{"role": "user", "content": prompt}]
    )

    return response["message"]["content"]

def run_rag_pipeline(folder_path, query):
    documents = load_documents(folder_path)

    all_chunks = []
    for doc in documents:
        all_chunks.extend(chunk_text(doc))

    index = build_faiss_index(all_chunks)

    relevant_chunks = retrieve_top_k(query, index, all_chunks)

    answer = generate_answer(query, relevant_chunks)

    return answer, relevant_chunks

if __name__ == "__main__":
    data_folder = "data"

    user_query = input("Enter your question: ")

    answer, context = run_rag_pipeline(data_folder, user_query)

    print("\n--- Retrieved Context ---")
    for i, chunk in enumerate(context, start=1):
        print(f"\nChunk {i}:\n{chunk[:200]}...")

    print("\n--- Answer ---")
    print(answer)

