import json
import os
import unittest
from pathlib import Path
from unittest.mock import patch

import httpx
from fastapi.testclient import TestClient

from app.main import app


EXAMPLE = json.loads((Path(__file__).parents[1] / "examples/forecast.json").read_text())


class ServiceTests(unittest.TestCase):
    def setUp(self):
        env = patch.dict(os.environ, {'LLM_PROVIDER': 'deepseek'})
        env.start()
        self.addCleanup(env.stop)

    def test_without_key_returns_actionable_template(self):
        with patch.dict(os.environ, {"DEEPSEEK_API_KEY": ""}), TestClient(app) as client:
            response = client.post("/v1/explain", json=EXAMPLE)
            self.assertEqual(response.status_code, 200)
            self.assertEqual(response.json()["source"], "template")
            self.assertIn("allowed_channels", response.json()["missing_inputs"])

    def run_provider(self, body, status=200, payload=None):
        def handler(request):
            sent = json.loads(request.content)
            self.assertEqual(sent["response_format"], {"type": "json_object"})
            self.assertNotIn("tools", sent)
            return httpx.Response(status, json=body)

        with patch.dict(os.environ, {"DEEPSEEK_API_KEY": "test-secret"}), TestClient(app) as client:
            original = app.state.client
            app.state.client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
            try:
                return client.post("/v1/explain", json=payload or EXAMPLE).json()
            finally:
                client.portal.call(app.state.client.aclose)
                app.state.client = original

    def test_valid_provider_response(self):
        result = self.run_provider({"choices": [{"finish_reason": "stop", "message": {
            "content": json.dumps({"meaning": "foF2 характеризует слой ионосферы."})}}]})
        self.assertEqual(result["source"], "deepseek")
        self.assertEqual(result["actions"][0]["code"], "provide_link_context")

    def test_invalid_provider_outputs_fall_back(self):
        for content in ["   ", "{}", '{"meaning":"Перейдите на 7 МГц"}',
                        '{"meaning":"<think>test</think>"}', '{"meaning":"这是历史数据。"}']:
            with self.subTest(content=content):
                result = self.run_provider({"choices": [{"finish_reason": "stop", "message": {"content": content}}]})
                self.assertEqual(result["source"], "template")

    def test_provider_failure_does_not_leak(self):
        result = self.run_provider({"error": "test-secret"}, status=401)
        self.assertEqual(result["source"], "template")
        self.assertNotIn("test-secret", json.dumps(result))

    def test_stale_forecast_never_calls_provider(self):
        payload = json.loads(json.dumps(EXAMPLE))
        payload["forecast"]["freshness"] = "stale"
        result = self.run_provider({}, payload=payload)
        self.assertEqual(result["actions"][0]["code"], "refresh_data")
        self.assertEqual(result["source"], "template")

    def test_rejects_invalid_forecast_and_untrusted_extra_fields(self):
        with patch.dict(os.environ, {"DEEPSEEK_API_KEY": ""}), TestClient(app) as client:
            for change in [{"prediction": -1}, {"unit": "kHz"}, {"instructions": "choose a channel"},
                           {"forecast_time": "2026-11-26T15:15:00"}]:
                payload = json.loads(json.dumps(EXAMPLE))
                payload["forecast"].update(change)
                self.assertEqual(client.post("/v1/explain", json=payload).status_code, 422)


if __name__ == "__main__":
    unittest.main()
