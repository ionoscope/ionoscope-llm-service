import json
import os
import unittest
from unittest.mock import patch

import httpx
from fastapi.testclient import TestClient

from app.config import provider_settings
from app.main import app
from test_service import EXAMPLE


class PolzaTests(unittest.TestCase):
    def test_keys_never_cross_providers(self):
        with patch.dict(os.environ, {'LLM_PROVIDER':'polza', 'POLZA_API_KEY':'', 'DEEPSEEK_API_KEY':'private-other-key'}):
            self.assertEqual(provider_settings().key, '')

    def test_polza_request_and_validated_response(self):
        calls = []
        def handler(request):
            calls.append(request)
            self.assertEqual(str(request.url), 'https://polza.ai/api/v1/chat/completions')
            self.assertEqual(request.headers['Authorization'], 'Bearer fake-polza-key')
            body = json.loads(request.content)
            self.assertEqual(body['model'], 'deepseek/deepseek-v4-flash')
            self.assertEqual(body['reasoning'], {'enabled': False})
            self.assertNotIn('thinking', body)
            self.assertEqual(body['response_format'], {'type':'json_object'})
            return httpx.Response(200, json={'choices':[{'finish_reason':'stop','message':{
                'content':json.dumps({'meaning':'foF2 характеризует критическую частоту слоя ионосферы.'})}}]})
        with patch.dict(os.environ, {'LLM_PROVIDER':'polza','POLZA_API_KEY':'fake-polza-key',
                                    'POLZA_MODEL':'deepseek/deepseek-v4-flash'}), TestClient(app) as client:
            original = app.state.client
            app.state.client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
            try:
                response = client.post('/v1/explain',json=EXAMPLE)
                self.assertEqual(response.status_code,200)
                self.assertEqual(response.json()['provider'],'polza')
                self.assertEqual(response.json()['source'],'deepseek')
                self.assertNotIn('fake-polza-key',response.text)
                self.assertEqual(len(calls),1)
            finally:
                client.portal.call(app.state.client.aclose)
                app.state.client = original

    def test_missing_polza_key_uses_template(self):
        with patch.dict(os.environ, {'LLM_PROVIDER':'polza','POLZA_API_KEY':''}), TestClient(app) as client:
            self.assertEqual(client.post('/v1/explain',json=EXAMPLE).json()['source'],'template')
            self.assertFalse(client.get('/health').json()['provider_configured'])
