"""
===============================================================================
Video 02: Complete Setup — Local LLMs with Ollama & CAS Storage
===============================================================================

Key Points:
- Install and run local LLMs completely offline using Ollama (e.g. qwen3:4b-instruct).
- Ollama exposes an OpenAI-compatible local API at http://127.0.0.1:11434/v1.
- Models are stored using Content-Addressable Storage (CAS) via SHA-256 blobs so shared layers are not duplicated.

Overview:
    Sets up a 100% free, offline local AI development environment using Python,
    VS Code, and Ollama so you can run models like qwen3:4b-instruct locally.

What You Learn in This Video:
    1. Why Local LLMs (Ollama):
       - No API costs, works offline, and keeps your data private on your machine.
    2. OpenAI-Compatible Local Server:
       - Ollama runs a local server at http://127.0.0.1:11434/v1 that mimics
         the OpenAI API format, so switching to cloud models later is one URL change.
    3. Content-Addressable Storage (CAS):
       - Ollama stores model weights as SHA-256 hashed blobs. If two models share
         base layers, Ollama reuses the same blob instead of duplicating disk space.
    4. Verifying Setup:
       - Querying http://127.0.0.1:11434/api/tags lists all downloaded models.
===============================================================================
"""

import urllib.request
import json

# Check locally installed Ollama models via its REST API
OLLAMA_TAGS_URL = "http://127.0.0.1:11434/api/tags"

try:
    with urllib.request.urlopen(OLLAMA_TAGS_URL, timeout=5) as res:
        data = json.loads(res.read().decode("utf-8"))
    models = [m["name"] for m in data.get("models", [])]
    print("Installed local Ollama models:", models)
except Exception as e:
    print("Make sure Ollama is running locally:", e)
