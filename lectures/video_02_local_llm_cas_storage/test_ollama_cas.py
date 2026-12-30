import unittest

from ollama_cas_demo import (
    ContentAddressableStore,
    parse_model_tag,
    sha256_digest,
)


class TestOllamaCas(unittest.TestCase):
    def test_parse_model_tag_with_size(self):
        self.assertEqual(parse_model_tag("qwen3:4b"), ("qwen3", "4b"))

    def test_parse_model_tag_defaults_to_latest(self):
        self.assertEqual(parse_model_tag("qwen3"), ("qwen3", "latest"))

    def test_sha256_digest_is_deterministic(self):
        self.assertEqual(sha256_digest(b"hello"), sha256_digest(b"hello"))
        self.assertNotEqual(sha256_digest(b"hello"), sha256_digest(b"world"))
        self.assertTrue(sha256_digest(b"hello").startswith("sha256:"))

    def test_cas_deduplicates_shared_layers(self):
        store = ContentAddressableStore()
        shared = b"shared-chat-template"
        store.put_model("qwen3:4b", [shared, b"weights-4b"])
        store.put_model("qwen3:1.7b", [shared, b"weights-1.7b"])
        self.assertEqual(len(store.manifests), 2)
        self.assertEqual(store.blob_count(), 3)


if __name__ == "__main__":
    unittest.main()
