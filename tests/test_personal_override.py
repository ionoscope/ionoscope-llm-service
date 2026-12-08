import json
import os
import unittest
from unittest.mock import patch

import httpx
from fastapi.testclient import TestClient

from app.main import app
from test_service import EXAMPLE


KEY = "personal-user-secret"
HEADERS = {"X-IonoScope-LLM-Provider": "polza", "X-IonoScope-LLM-Key": KEY}
DATASET = {"station": "TR169", "role": "geodesist", "kind": "observations",
           "data_status": "historical", "sample_count": 2, "last_value_mhz": 5.2}


class PersonalOverrideTests(unittest.TestCase):
    def request(self, path, payload, status=200, *, headers=HEADERS, meaning="Описание слоя ионосферы"):
        calls = []

        def handler(request):
            calls.append((str(request.url), request.headers["Authorization"],
                          json.loads(request.content)["model"]))
            return httpx.Response(status, json={"error": KEY} if status != 200 else {
                "choices": [{"finish_reason": "stop", "message": {
                    "content": json.dumps({"meaning": meaning}),
                }}],
            })

        with patch.dict(os.environ, {"LLM_PROVIDER": "deepseek", "DEEPSEEK_API_KEY": "server-secret",
                                     "POLZA_MODEL": "server-model"}), TestClient(app) as client:
            original = app.state.client
            app.state.client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
            try:
                response = client.post(path, json=payload, headers=headers)
            finally:
                client.portal.call(app.state.client.aclose)
                app.state.client = original
        return response, calls

    def test_a_personal_override_uses_the_selected_providers_defaults_and_key(self):
        response, calls = self.request("/v1/personal/explain", EXAMPLE)
        self.assertEqual((response.json().get("provider"), calls), ("polza", [
            ("https://polza.ai/api/v1/chat/completions", f"Bearer {KEY}", "deepseek/deepseek-v4-flash"),
        ]))

    def test_provider_rejections_are_reported_without_retrying_for_any_generation_path(self):
        for path, payload in [("/v1/personal/explain", EXAMPLE), ("/v1/personal/explain-dataset", DATASET),
                              ("/v1/personal/explain-dataset", {**DATASET, "allowed_actions": ["review_forecast_window"]})]:
            for status in [401, 402, 403]:
                with self.subTest(path=path, actions=payload.get("allowed_actions"), status=status):
                    response, calls = self.request(path, payload, status)
                    self.assertEqual((response.status_code, response.json(), len(calls)), (424, {
                        "detail": {"code": "override_key_rejected", "message": "Provider rejected the personal key"},
                    }, 1))

    def test_a_partial_override_fails_without_contacting_a_provider(self):
        response, calls = self.request("/v1/explain", EXAMPLE, headers={"X-IonoScope-LLM-Key": KEY})
        self.assertEqual((response.status_code, calls), (422, []))

    def test_the_personal_route_never_uses_the_server_key(self):
        response, calls = self.request("/v1/personal/explain", EXAMPLE, headers={})
        self.assertEqual((response.status_code, calls), (422, []))

    def test_a_successful_provider_response_cannot_echo_the_key(self):
        response, _ = self.request("/v1/explain", EXAMPLE, meaning=f"Описание {KEY}")
        self.assertNotIn(KEY, response.text)
