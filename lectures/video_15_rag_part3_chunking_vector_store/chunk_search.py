"""
===============================================================================
Video 15: Chunking & Local Vector Store — RAG Part 3 (Fixing Naive RAG)
===============================================================================

Key Points:
- Fixes Video 14's naive whole-document RAG by splitting each file into small, focused chunks.
- A chunk = "a small piece of a document focused enough to match a query and complete enough to be understood on its own."
- Splitting strategy here: 1 section = 1 chunk (split on "\\n\\n", strip whitespace, skip empties).
- Each chunk stores: {"source": filename, "chunk_id": id, "text": chunk_text, "vector": [...]}.
- Saves/loads chunks to vector_store.json (via json.dump / json.load) so we don't re-embed on every restart!
- Remaining limitations: stale vector_store.json when docs change, embedding model/dimension mismatch (e.g. 768 vs 1024), and 1-by-1 API calls instead of batching.

Overview:
    Upgrades doc_search.py (Video 14) into chunk_search.py (Video 15). Instead
    of embedding whole files and recomputing on every restart, we split each
    policy file into focused sections, embed every chunk, persist them in
    vector_store.json, and search the top_k most relevant chunks across ALL files.

What You Learn in This Video:
    1. Why Chunking Beats Whole-Document Search:
       - Multi-part queries ("hospitalization leave days + costs covered?") need
         small chunks from BOTH leave_policy.txt and medical_policy.txt without
         stuffing entire files into the LLM context window.
    2. Building Chunks (chunk_document & create_chunks):
       - Split document["text"] on "\\n\\n", strip spaces, assign chunk_id (0, 1, 2...).
       - Use chunks.extend(...) (not append!) to merge each file's list into one flat list.
    3. Local Persistence (save_vector_store & load_vector_store):
       - Check os.path.exists(VECTOR_STORE_FILE): load instantly if present;
         otherwise create -> embed -> save with json.dump(chunks, f, indent=4).
    4. Next-Level Improvements (Limitations Noted in Video 15):
       - Stale cache if knowledge_base/ files are edited.
       - Embedding model mismatch (nomic-embed-text=768 vs mxbai-embed-large=1024).
       - Batch embedding calls (e.g. 10 chunks per call instead of 1 per call).
===============================================================================
"""

import os
import json
import math
from openai import OpenAI
from dotenv import load_dotenv

load_dotenv()  # by default looks for .env file

client = OpenAI(
    base_url=os.getenv("BASE_URL", "http://127.0.0.1:11434/v1"),
    api_key=os.getenv("API_KEY") or os.getenv("OLLAMA_API_KEY", "ollama"),
)

EMBED_MODEL = os.getenv("EMBED_MODEL", "nomic-embed-text")

# Reuse the 7 .txt files from Video 14 and save vector_store.json inside Video 15
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
KB_FOLDER = os.getenv("KB_FOLDER") or os.path.join(
    os.path.dirname(SCRIPT_DIR), "video_14_rag_part2_doc_search", "knowledge_base"
)
VECTOR_STORE_FILE = os.getenv("VECTOR_STORE_FILE") or os.path.join(
    SCRIPT_DIR, "vector_store.json"
)


# Get the embedding of a text from Embedding model
def get_embedding(text):
    response = client.embeddings.create(
        model=EMBED_MODEL,
        input=text,
    )
    return response.data[0].embedding


# Get the cosine similarity between two vectors (-1 to 1; closer to 1 = more similar)
# NumPy equivalent: numpy.dot(A, B) / (numpy.linalg.norm(A) * numpy.linalg.norm(B))
def cosine_similarity(A, B):
    dot_prod = sum(a * b for a, b in zip(A, B))
    norm_a = math.sqrt(sum(a * a for a in A))
    norm_b = math.sqrt(sum(b * b for b in B))
    if norm_a == 0 or norm_b == 0:
        return 0.0
    return dot_prod / (norm_a * norm_b)


# Load all .txt documents from KB_FOLDER
def load_documents(folder=KB_FOLDER):
    documents = []

    # os.listdir(folder) returns a list of filenames inside 'folder'
    # sorted() puts those filenames in clean alphabetical order
    for filename in sorted(os.listdir(folder)):
        if not filename.endswith(".txt"):
            continue

        path = os.path.join(folder, filename)
        with open(path, "r", encoding="utf-8") as f:
            documents.append(
                {
                    "source": filename,
                    "text": f.read(),
                }
            )

    return documents


# Add embeddings in the chunks
def add_embeddings(chunks):
    for chunk in chunks:
        vector = get_embedding(chunk["text"])
        chunk["vector"] = vector

    return chunks


# Search method to search the top_k chunks for a user_query
def search(query, chunks, top_k=3):
    query_vector = get_embedding(query)

    results = []
    for chunk in chunks:
        score = cosine_similarity(query_vector, chunk["vector"])
        results.append(
            {
                "score": float(score),
                "source": chunk["source"],
                "chunk_id": chunk["chunk_id"],
                "text": chunk["text"],
                "size": len(chunk["text"]),
            }
        )

    # Sort descending by score so the best matching chunks come first
    results.sort(key=lambda rec: rec["score"], reverse=True)
    return results[:top_k]


# Takes one file and creates multiple chunks from it. One Section = One Chunk
def chunk_document(document):
    chunks = []
    chunk_id = 0

    for part in document["text"].split("\n\n"):
        part = part.strip()  # remove extra spaces/newlines around the chunk
        if part:
            chunks.append(
                {
                    "source": document["source"],
                    "chunk_id": chunk_id,
                    "text": part,
                }
            )
            chunk_id += 1

    return chunks


# Loads the knowledge base and creates chunks from each document
def create_chunks():
    documents = load_documents()
    chunks = []

    for document in documents:
        # extend() adds every chunk directly into 'chunks' (flat list, not nested)
        chunks.extend(chunk_document(document))

    return chunks


# Testing method
def test(user_query, chunks, top_k=3):
    print(f"\nUser Query: {user_query}\n")

    results = search(user_query, chunks, top_k)

    for r in results:
        print(f" {r['score']:.2f} - {r['source']} (chunk {r['chunk_id']}) - {r['size']} characters.")
        print(f"   {r['text']}\n")


# Save chunks (with vectors) to vector_store.json
def save_vector_store(chunks):
    with open(VECTOR_STORE_FILE, "w", encoding="utf-8") as f:
        json.dump(chunks, f, indent=4)


# Load saved chunks (with vectors) from vector_store.json
def load_vector_store():
    with open(VECTOR_STORE_FILE, "r", encoding="utf-8") as f:
        return json.load(f)  # returns the chunks


# Let's start testing
chunks = []

if os.path.exists(VECTOR_STORE_FILE):
    chunks = load_vector_store()
    print(f"Loaded {len(chunks)} chunks from the vector store file {VECTOR_STORE_FILE}")
else:
    chunks = create_chunks()
    chunks = add_embeddings(chunks)
    save_vector_store(chunks)
    print(f"Created and embedded {len(chunks)} chunks and saved to the vector store file {VECTOR_STORE_FILE}")

print(f"We have embedded {len(chunks)} chunks from our Knowledge Base")

user_query = "What are the benefits of Maternity Leave ?"
test(user_query, chunks, 3)
