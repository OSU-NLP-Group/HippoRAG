import os
import tempfile
import unittest
from unittest.mock import MagicMock, patch

import httpx
from openai import BadRequestError, RateLimitError

from hipporag.embedding_model.OpenAI import OpenAIEmbeddingModel
from hipporag.llm.gateway_llm import OpenAICompatibleGatewayLLM
from hipporag.utils.config_utils import BaseConfig
from hipporag.utils.key_rotation import KeyRotator, parse_api_keys

from test_gateway_llm import fake_response


def api_error(cls, status):
    request = httpx.Request("POST", "https://example.invalid/v1/chat/completions")
    return cls("limited", response=httpx.Response(status, request=request), body=None)


def client(name):
    c = MagicMock(name=name)
    c.name = name
    return c


class KeyRotatorTest(unittest.TestCase):
    def test_parse_api_keys(self):
        self.assertEqual(parse_api_keys(" k1, k2,,k3 "), ["k1", "k2", "k3"])
        self.assertEqual(parse_api_keys("only"), ["only"])

    def test_round_robin_across_calls(self):
        rotator = KeyRotator([client("a"), client("b"), client("c")], max_rounds=1)
        self.assertEqual([rotator.call(lambda c: c.name) for _ in range(4)], ["a", "b", "c", "a"])

    def test_rate_limit_moves_to_next_key(self):
        def fn(c):
            if c.name == "a":
                raise api_error(RateLimitError, 429)
            return c.name
        self.assertEqual(KeyRotator([client("a"), client("b")], max_rounds=1).call(fn), "b")

    @patch("hipporag.utils.key_rotation.time.sleep")
    def test_all_keys_limited_sleeps_then_raises(self, sleep):
        def fn(c):
            raise api_error(RateLimitError, 429)
        with self.assertRaises(RateLimitError):
            KeyRotator([client("a"), client("b")], max_rounds=3).call(fn)
        self.assertEqual(sleep.call_count, 2)

    def test_non_retryable_error_is_raised_at_once(self):
        calls = []
        def fn(c):
            calls.append(c.name)
            raise api_error(BadRequestError, 400)
        with self.assertRaises(BadRequestError):
            KeyRotator([client("a"), client("b")], max_rounds=3).call(fn)
        self.assertEqual(calls, ["a"])


class KeyRotationWiringTest(unittest.TestCase):
    def test_gateway_llm_builds_one_client_per_key_and_rotates(self):
        with tempfile.TemporaryDirectory() as save_dir, \
                patch.dict(os.environ, {"GOOGLE_API_KEY": "k1,k2"}, clear=True), \
                patch("hipporag.llm.gateway_llm.OpenAI") as openai:
            first, second = MagicMock(), MagicMock()
            openai.side_effect = [first, second]
            first.chat.completions.create.side_effect = api_error(RateLimitError, 429)
            second.chat.completions.create.return_value = fake_response()
            llm = OpenAICompatibleGatewayLLM(BaseConfig(llm_name="google/gemini-x", save_dir=save_dir))
            self.assertEqual([c.kwargs["api_key"] for c in openai.call_args_list], ["k1", "k2"])
            self.assertEqual({c.kwargs["max_retries"] for c in openai.call_args_list}, {0})
            message, _, _ = llm.infer([{"role": "user", "content": "Test"}])
            self.assertEqual(message, "HippoRAG gateway test passed")

    def test_embedding_builds_one_client_per_key(self):
        with patch.dict(os.environ, {"EMBED_KEYS": "e1,e2,e3"}, clear=True), \
                patch("hipporag.embedding_model.OpenAI.OpenAI") as openai:
            model = OpenAIEmbeddingModel(BaseConfig(
                embedding_model_name="gemini-embedding-001",
                embedding_base_url="https://generativelanguage.googleapis.com/v1beta/openai",
                embedding_api_key_env="EMBED_KEYS",
            ))
            self.assertEqual([c.kwargs["api_key"] for c in openai.call_args_list], ["e1", "e2", "e3"])
            self.assertEqual(len(model.key_rotator.clients), 3)

    def test_single_embedding_key_has_no_rotator(self):
        with patch.dict(os.environ, {"EMBED_KEY": "e1"}, clear=True), patch("hipporag.embedding_model.OpenAI.OpenAI"):
            model = OpenAIEmbeddingModel(BaseConfig(embedding_model_name="text-embedding-3-small", embedding_api_key_env="EMBED_KEY"))
            self.assertIsNone(model.key_rotator)


if __name__ == "__main__":
    unittest.main()
