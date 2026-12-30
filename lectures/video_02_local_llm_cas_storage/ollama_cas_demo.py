"""Video 02: Local LLM Setup (Ollama) & Content-Addressable Storage (CAS).

Demonstrates the key concepts from Video 2:
- Parsing Ollama model tags (family:size, e.g. qwen3:4b).
- Checking the local Ollama REST server (http://localhost:11434).
- How Ollama stores model files by SHA-256 digest in ~/.ollama/models/blobs
  so identical layers are deduplicated across models (CAS, like Docker/Git).
"""

import hashlib
import json
import urllib.error
import urllib.request


OLLAMA_DEFAULT_URL = "http://127.0.0.1:11434"


def parse_model_tag(tag: str) -> tuple[str, str]:
    """Split an Ollama model tag like 'qwen3:4b' into (family, size)."""
    if ":" not in tag:
        return tag.strip(), "latest"
    family, size = tag.split(":", 1)
    return family.strip(), size.strip() or "latest"


def sha256_digest(data: bytes) -> str:
    """Return an Ollama-style content digest string."""
    return f"sha256:{hashlib.sha256(data).hexdigest()}"


class ContentAddressableStore:
    """Minimal in-memory model of ~/.ollama/models/{blobs, manifests}."""

    def __init__(self) -> None:
        self.blobs: dict[str, bytes] = {}
        self.manifests: dict[str, list[str]] = {}

    def put_model(self, tag: str, layers: list[bytes]) -> list[str]:
        digests: list[str] = []
        for layer in layers:
            digest = sha256_digest(layer)
            # CAS deduplication: identical bytes share the exact same blob digest.
            if digest not in self.blobs:
                self.blobs[digest] = layer
            digests.append(digest)
        self.manifests[tag] = digests
        return digests

    def blob_count(self) -> int:
        return len(self.blobs)


def check_ollama_server(base_url: str = OLLAMA_DEFAULT_URL, timeout: int = 3) -> dict:
    """Inspect local Ollama version and installed models (non-failing helper)."""
    try:
        with urllib.request.urlopen(f"{base_url}/api/version", timeout=timeout) as res:
            version = json.loads(res.read().decode("utf-8")).get("version")
        with urllib.request.urlopen(f"{base_url}/api/tags", timeout=timeout) as res:
            models = [m["name"] for m in json.loads(res.read().decode("utf-8")).get("models", [])]
        return {"running": True, "version": version, "models": models}
    except (urllib.error.URLError, TimeoutError, json.JSONDecodeError) as exc:
        return {"running": False, "error": str(exc)}


if __name__ == "__main__":
    print("Parsed tag:", parse_model_tag("qwen3:4b"))

    store = ContentAddressableStore()
    shared_template = b"<|im_start|>system\nYou are helpful.<|im_end|>"
    store.put_model("qwen3:4b", [shared_template, b"weights-4b"])
    store.put_model("qwen3:1.7b", [shared_template, b"weights-1.7b"])
    print(f"Models stored: {len(store.manifests)}, unique blobs stored: {store.blob_count()}")
    print("Local Ollama:", check_ollama_server())
