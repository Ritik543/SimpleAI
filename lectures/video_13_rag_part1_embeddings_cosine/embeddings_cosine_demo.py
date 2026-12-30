"""
===============================================================================
Video 13: Give Your AI Agent a Knowledge Base — RAG Part 1 (Embeddings & Cosine Similarity)
===============================================================================

Key Points:
- Keyword search fails when words differ ("vacation" vs "annual leave"); semantic search compares meaning.
- Embeddings convert text into a list of numbers (a vector) using a model like nomic-embed-text via Ollama.
- Similar meanings land close together in vector space (vectors & dimensions, produced via pooling).
- Cosine similarity measures the angle between two vectors (-1 to 1; closer to 1 = more similar meaning).

Overview:
    First step toward giving an AI agent a private knowledge base (RAG —
    Retrieval-Augmented Generation). Instead of retraining an LLM on private
    docs, we turn documents and user queries into numeric vectors (embeddings)
    and find the most relevant ones using cosine similarity.

What You Learn in This Video:
    1. Why RAG Is Needed:
       - Base LLMs only know what they were trained on (no company policies,
         private notes, or recent updates).
    2. Keyword Search vs. Semantic Search:
       - Keyword search checks exact word overlap (misses synonyms).
       - Semantic search compares meaning using embeddings.
    3. Generating Embeddings Locally with Ollama:
       - Run once in terminal: ollama pull nomic-embed-text
       - Call client.embeddings.create(model="nomic-embed-text", input=text).
    4. Vectors, Dimensions & Pooling:
       - Each text becomes a fixed-length vector (e.g. 768 floats for nomic-embed-text).
       - Pooling combines token-level vectors into one single sentence/chunk vector.
    5. Cosine Similarity:
       - Measures direction (angle) between two vectors: (A · B) / (||A|| * ||B||).
       - 1 = identical meaning, 0 = unrelated, -1 = opposite meaning.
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

# Embedding model (make sure to run: ollama pull nomic-embed-text)
EMBED_MODEL = os.getenv("EMBED_MODEL", "nomic-embed-text")


def get_embedding(text):
    """Convert a string of text into a vector (list of floats)."""
    response = client.embeddings.create(
        model=EMBED_MODEL,
        input=text,
    )
    return response.data[0].embedding


def cosine_similarity(vec_a, vec_b):
    """Compute cosine similarity between two vectors (-1 to 1).

    NumPy equivalent:
        np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b))
    """
    dot_product = sum(a * b for a, b in zip(vec_a, vec_b))
    norm_a = math.sqrt(sum(a * a for a in vec_a))
    norm_b = math.sqrt(sum(b * b for b in vec_b))

    if norm_a == 0 or norm_b == 0:
        return 0.0

    return dot_product / (norm_a * norm_b)


if __name__ == "__main__":
    # Sample knowledge base documents (no exact keyword overlap with "vacation"!)
    documents = [
        "Employees receive 20 days of paid annual leave per calendar year.",
        "Lunch is served in the office cafeteria between 12:30 PM and 2:00 PM.",
        "To reset your company laptop password, visit the IT self-service portal.",
        "Remote work is allowed up to two days per week with manager approval.",
    ]

    query = "How many vacation days do I get?"
    print(f"Query: {query}\n")

    try:
        query_vec = get_embedding(query)
        print(f"Embedding dimensions: {len(query_vec)}\n")

        # Score every document against the query (4 docs total):
        # 1. Paid annual leave (20 days)   2. Lunch timings
        # 3. Password reset portal         4. Remote work policy
        # Each 'doc' is one full sentence/line string from the 'documents' list (not a single word).
        # In real RAG apps, each 'doc' is typically a sentence or paragraph chunk from a file/PDF.
        scored = []
        for doc in documents:
            doc_vec = get_embedding(doc)  # 1 vector represents the whole sentence (via pooling)
            score = cosine_similarity(query_vec, doc_vec)
            scored.append((score, doc))

        # Sort highest similarity first
        # Each item in 'scored' is a tuple: (score, doc)
        # key=lambda x: x[0] tells sort() to compare by 'score' (index 0)
        # reverse=True puts the highest score (most relevant doc) at the top
        scored.sort(key=lambda x: x[0], reverse=True)

        print("Ranked results (highest cosine similarity first):")
        # Unpack each (score, doc) tuple; :.4f formats score to 4 decimal places (e.g. 0.8421)
        for score, doc in scored:
            print(f"  [{score:.4f}] {doc}")

    except Exception as e:
        print("Error generating embeddings:", e)
        print("Tip: Run 'ollama pull nomic-embed-text' and ensure Ollama is running.")
