import os
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma
from langchain_groq import ChatGroq
from dotenv import load_dotenv

load_dotenv()

DB_DIR = "chroma_db"
CONFIDENCE_THRESHOLD = 0.5  # lower distance = more similar; tune later if needed

def load_vector_store():
    embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
    vectordb = Chroma(persist_directory=DB_DIR, embedding_function=embeddings)
    return vectordb

def retrieve_chunks(vectordb, query, k=4):
    results = vectordb.similarity_search_with_score(query, k=k)
    return results

def generate_answer(query, results):
    if not results:
        return "I don't have enough information in the documents to answer this.", []

    # Build context from retrieved chunks
    context_parts = []
    sources = []
    for doc, score in results:
        source = doc.metadata.get("source", "unknown")
        page = doc.metadata.get("page", "?")
        context_parts.append(doc.page_content)
        sources.append(f"{os.path.basename(source)} (page {page})")

    context = "\n\n---\n\n".join(context_parts)

    llm = ChatGroq(model="llama-3.3-70b-versatile", temperature=0)

    prompt = f"""Answer the question using ONLY the context below. If the context doesn't contain enough information, say so clearly.

Context:
{context}

Question: {query}

Answer:"""

    response = llm.invoke(prompt)
    return response.content, sources

if __name__ == "__main__":
    vectordb = load_vector_store()
    print("Ready. Type your question (or 'quit' to exit).\n")

    while True:
        query = input("Q: ")
        if query.lower() == "quit":
            break

        results = retrieve_chunks(vectordb, query)
        answer, sources = generate_answer(query, results)

        print(f"\nA: {answer}")
        print(f"\nSources: {', '.join(set(sources))}\n")