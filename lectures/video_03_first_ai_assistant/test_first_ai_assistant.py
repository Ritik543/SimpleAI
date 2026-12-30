import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock

from first_ai_assistant import ask_once


class TestFirstAiAssistant(unittest.TestCase):
    def test_ask_once_sends_openai_chat_payload(self):
        mock_client = MagicMock()
        mock_client.chat.completions.create.return_value = SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content="Hello!"))]
        )

        reply = ask_once(mock_client, "Hello LLM!", model="qwen3:4b")

        self.assertEqual(reply, "Hello!")
        mock_client.chat.completions.create.assert_called_once_with(
            model="qwen3:4b",
            messages=[{"role": "user", "content": "Hello LLM!"}],
        )


if __name__ == "__main__":
    unittest.main()
