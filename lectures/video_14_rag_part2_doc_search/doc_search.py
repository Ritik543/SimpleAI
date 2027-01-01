"""
===============================================================================
Video 14: Make Your AI Agent Search Documents — RAG Part 2 (Doc Search Without Chunking)
===============================================================================

Key Points:
- Build a local knowledge base (KB) folder with 7 company .txt files.
- Load every .txt file into a list of dicts: {"source": filename, "text": content}.
- Use encoding="utf-8" and "with open(...)" so symbols like ₹ work on all OSes and files auto-close.
- Add an embedding vector ("vector") to each document using get_embedding().
- Search by embedding the user query, computing cosine similarity against all docs, sorting descending, and returning top_k.
- Intentionally skips chunking first so you clearly see the 4 BIG limitations that motivate chunking, caching, and score thresholds!

Overview:
    Second step in building RAG from scratch. Instead of hardcoding sentences
    inside Python, we load real document files from a knowledge_base/ folder,
    generate one embedding per file, and rank the top_k most relevant documents
    for any user question.

What You Learn in This Video:
    1. Loading Documents (load_documents):
       - Use sorted(os.listdir(folder)) and os.path.join(folder, name).
       - Skip non-.txt files as a safety check.
       - Read safely with open(path, "r", encoding="utf-8").
    2. Embedding the Knowledge Base (add_embeddings):
       - Loop through each doc dict and store doc["vector"] = get_embedding(doc["text"]).
    3. Semantic Document Search (search):
       - Embed user_query -> compute cosine_similarity(query_vector, doc["vector"]).
       - Store {"score", "source", "text", "size"} for every doc.
       - Sort descending with key=lambda r: r["score"], reverse=True and return [:top_k].
    4. The 4 Limitations (Why Video 15 Adds Chunking, Caching & Thresholds):
       - 1 file = 1 embedding -> blurry/inaccurate vectors for large multi-topic files.
       - Re-loading & re-embedding on every restart -> slow & expensive.
       - Sending whole file as context -> fills context window, slows & distracts small LLMs.
       - Irrelevant queries still return top_k low-score docs -> need a similarity threshold!
===============================================================================
"""

from openai import OpenAI
from dotenv import load_dotenv
import math
import os

load_dotenv()  # by default looks for .env file

client = OpenAI(
    base_url=os.getenv("BASE_URL", "http://127.0.0.1:11434/v1"),
    api_key=os.getenv("API_KEY") or os.getenv("OLLAMA_API_KEY", "ollama"),
)

# Embedding model (must match the model used for both KB docs and user queries!)
EMBED_MODEL = os.getenv("EMBED_MODEL", "nomic-embed-text")

# Default KB folder next to this script (can also be overridden via KB_FOLDER in .env)
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
KB_FOLDER = os.getenv("KB_FOLDER") or os.path.join(SCRIPT_DIR, "knowledge_base")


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

    # os.listdir(folder) returns a list of all file & folder names inside 'folder' (names only, not full paths)
    # sorted() puts those filenames in clean alphabetical order
    for name in sorted(os.listdir(folder)):
        # Safety check: only load .txt files for now
        if not name.endswith(".txt"):
            continue

        # os.path.join builds a valid full path on Windows, Mac, and Linux
        path = os.path.join(folder, name)

        # "r" = read mode; encoding="utf-8" = standard rulebook for all symbols (e.g. ₹, emojis)
        # "with" automatically closes the file when the block finishes
        with open(path, "r", encoding="utf-8") as f:
            documents.append({
                "source": name,
                "text": f.read(),
            })

    return documents


def add_embeddings(documents):
    """Generate and attach an embedding vector to every document dict."""
    for doc in documents:
        vector = get_embedding(doc["text"])
        doc["vector"] = vector  # now each doc has: source, text, vector
    return documents


def search(user_query, documents, top_k=3):
    """Search for the top_k most relevant documents for user_query."""
    # Convert user question into a vector using the SAME embedding model
    query_vector = get_embedding(user_query)
    results = []

    # Compare query vector against every document vector (7 docs total in knowledge_base/)
    for doc in documents:
        score = cosine_similarity(query_vector, doc["vector"])
        results.append({
            "score": score,
            "source": doc["source"],
            "text": doc["text"],
            "size": len(doc["text"]),  # number of characters in this file
        })

    # Custom sort by "score" field; reverse=True puts highest score first
    results.sort(key=lambda record: record["score"], reverse=True)

    # Slice [0:top_k] to return only the top_k matches
    return results[:top_k]


def test(user_query, documents, top_k=3):
    """Run a search and print the top_k matching files cleanly."""
    print(f"\nUser Query = {user_query}")
    results = search(user_query, documents, top_k=top_k)

    for record in results:
        print(f"  [{record['score']:.2f}] {record['source']} ({record['size']} chars)")


if __name__ == "__main__":
    try:
        documents = load_documents()
        documents = add_embeddings(documents)
        print(f"Embedded {len(documents)} documents.")

        # Try relevant query from Video 14
        test("How many days will I get for maternity leave?", documents, top_k=3)

        # Try an irrelevant query to see Limitation #4 in action!
        test("Who is my best friend in my office?", documents, top_k=3)

    except Exception as e:
        print("Error running doc search:", e)
        print("Tip: Run 'ollama serve' and 'ollama pull nomic-embed-text' first.")
