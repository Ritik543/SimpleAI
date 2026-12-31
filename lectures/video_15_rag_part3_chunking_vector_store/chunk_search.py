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

from openai import OpenAI
from dotenv import load_dotenv
import json
import math
import os

load_dotenv()  # by default looks for .env file

client = OpenAI(
    base_url=os.getenv("BASE_URL", "http://127.0.0.1:11434/v1"),
    api_key=os.getenv("API_KEY") or os.getenv("OLLAMA_API_KEY", "ollama"),
)

# Embedding model (must match the model used for both stored chunks and user queries!)
EMBED_MODEL = os.getenv("EMBED_MODEL", "nomic-embed-text")

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))

# Reuse the 7 .txt files from Video 14 (without copying/modifying Video 14!)
DEFAULT_KB_FOLDER = os.path.join(
    os.path.dirname(SCRIPT_DIR), "video_14_rag_part2_doc_search", "knowledge_base"
)
KB_FOLDER = os.getenv("KB_FOLDER") or DEFAULT_KB_FOLDER

# Save vector_store.json inside Video 15's folder (can override with VECTOR_STORE_FILE in .env)
VECTOR_STORE_FILE = os.getenv("VECTOR_STORE_FILE") or os.path.join(
    SCRIPT_DIR, "vector_store.json"
)


def get_embedding(text):
    """Get the embedding vector (list of floats) for a piece of text."""
    response = client.embeddings.create(
        model=EMBED_MODEL,
        input=text,
    )
    return response.data[0].embedding


def cosine_similarity(vec_a, vec_b):
    """Get cosine similarity between two vectors (-1 to 1; closer to 1 = more similar).

    NumPy equivalent (if numpy is installed via pip install numpy):
        return float(np.dot(vec_a, vec_b) / (np.linalg.norm(vec_a) * np.linalg.norm(vec_b)))
    """
    dot_product = sum(a * b for a, b in zip(vec_a, vec_b))
    norm_a = math.sqrt(sum(a * a for a in vec_a))
    norm_b = math.sqrt(sum(b * b for b in vec_b))

    if norm_a == 0 or norm_b == 0:
        return 0.0

    return dot_product / (norm_a * norm_b)


def load_documents(folder=KB_FOLDER):
    """Load all .txt files from folder into a list of dicts: {source, text}."""
    documents = []

    for name in sorted(os.listdir(folder)):
        if not name.endswith(".txt"):
            continue

        path = os.path.join(folder, name)
        with open(path, "r", encoding="utf-8") as f:
            documents.append({
                "source": name,
                "text": f.read(),
            })

    return documents


def chunk_document(document):
    """Split one document dict into smaller section chunks (1 section = 1 chunk)."""
    chunks = []
    chunk_id = 0

    # Split wherever there is a blank line ("\n\n") between sections
    for part in document["text"].split("\n\n"):
        cleaned = part.strip()  # remove leading/trailing spaces & newlines

        # Skip empty chunks (e.g. extra blank lines at end of file)
        if cleaned:
            chunks.append({
                "source": document["source"],
                "chunk_id": chunk_id,
                "text": cleaned,
            })
            chunk_id += 1

    return chunks


def create_chunks(folder=KB_FOLDER):
    """Load all documents and split every document into one flat list of chunks."""
    documents = load_documents(folder)
    chunks = []

    for doc in documents:
        # extend() adds every chunk from this file directly into 'chunks' (flat list)
        # Note: append() would create a nested list of lists — we do NOT want that!
        chunks.extend(chunk_document(doc))

    return chunks


def add_embeddings(chunks):
    """Generate and attach an embedding vector to every chunk dict."""
    for chunk in chunks:
        chunk["vector"] = get_embedding(chunk["text"])
    return chunks


def save_vector_store(chunks, file_path=VECTOR_STORE_FILE):
    """Save chunks (with their embedding vectors) to a local JSON file."""
    # "w" = write mode (creates file or overwrites it)
    # indent=4 formats the JSON nicely so humans can read it easily
    with open(file_path, "w", encoding="utf-8") as f:
        json.dump(chunks, f, indent=4)


def load_vector_store(file_path=VECTOR_STORE_FILE):
    """Load previously saved chunks (with vectors) from a local JSON file."""
    with open(file_path, "r", encoding="utf-8") as f:
        return json.load(f)


def search(user_query, chunks, top_k=3):
    """Search for the top_k most relevant chunks across ALL documents."""
    query_vector = get_embedding(user_query)
    results = []

    for chunk in chunks:
        score = cosine_similarity(query_vector, chunk["vector"])
        results.append({
            "score": score,
            "source": chunk["source"],
            "chunk_id": chunk["chunk_id"],
            "text": chunk["text"],
            "size": len(chunk["text"]),
        })

    # Sort descending so highest similarity chunk comes first
    results.sort(key=lambda record: record["score"], reverse=True)
    return results[:top_k]


def test(user_query, chunks, top_k=3):
    """Run a chunk search and print the top_k matching chunks with their text."""
    print(f"\nUser Query = {user_query}")
    results = search(user_query, chunks, top_k=top_k)

    for record in results:
        print(
            f"  [{record['score']:.2f}] {record['source']} "
            f"(chunk {record['chunk_id']}, {record['size']} chars)"
        )
        print(f"    -> {record['text']}")


if __name__ == "__main__":
    try:
        # Check if vector_store.json already exists so we don't re-embed every restart!
        if os.path.exists(VECTOR_STORE_FILE):
            chunks = load_vector_store()
            print(f"Loaded {len(chunks)} chunks from vector store: {VECTOR_STORE_FILE}")
        else:
            chunks = create_chunks()
            chunks = add_embeddings(chunks)
            save_vector_store(chunks)
            print(
                f"Created and embedded {len(chunks)} chunks and saved to: {VECTOR_STORE_FILE}"
            )

        # Multi-topic query: answer spans BOTH leave_policy.txt and medical_policy.txt!
        test("What are the benefits of maternity leaves?", chunks, top_k=3)

    except Exception as e:
        print("Error running chunk search:", e)
        print("Tip: Run 'ollama serve' and 'ollama pull nomic-embed-text' first.")
