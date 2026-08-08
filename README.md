# rag-citation-agent
# RAG Citation Agent

Ask questions about a set of PDFs and get answers that are actually grounded in the documents — not the model just making stuff up. Every answer comes with the source file and page number it was pulled from.

## Why I built this

Most "chat with your docs" demos don't show where the answer came from, so you can't actually trust them. I wanted to build one that cites its sources properly and says "I don't know" when the documents don't have the answer, instead of hallucinating.

## How it works

1. Load a bunch of PDFs (I used my own semester notes — OS, DBMS, cloud computing)
2. Split them into chunks and embed them using a local model (no API needed for this part)
3. When you ask a question, it finds the most relevant chunks and hands them to an LLM
4. The LLM answers using only that context, and I track which chunk/page each part came from

## Stack

- LangChain for the pipeline
- ChromaDB for the vector store
- sentence-transformers (`all-MiniLM-L6-v2`) for free local embeddings
- Groq (Llama 3.3 70B) for generation
- PyPDF for reading the PDFs

## Running it

```bash
pip install -r requirements.txt
python src/ingest.py      # builds the vector store from your PDFs
python src/generate.py    # ask it questions
```

## Where it's at

Core pipeline works — tested it across multiple docs, retrieval correctly pulls from the right source even when I ask cross-topic questions. Next up: flagging low-confidence answers when retrieval quality is poor.