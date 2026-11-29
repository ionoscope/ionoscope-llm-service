import json
import os
import unittest
from unittest.mock import patch
import httpx
from fastapi.testclient import TestClient
from app.main import app


class DatasetTests(unittest.TestCase):
    def test_historical_and_stale_data_can_receive_llm_explanation(self):
        for kind,status in [('observations','historical'),('weekly','stale'),('archive','historical')]:
            with self.subTest(kind=kind), patch.dict(os.environ,{'LLM_PROVIDER':'polza','POLZA_API_KEY':'test'}), TestClient(app) as client:
                def handler(request):
                    body=json.loads(request.content)
                    self.assertIn(status,body['messages'][1]['content'])
                    return httpx.Response(200,json={'choices':[{'finish_reason':'stop','message':{
                        'content':json.dumps({'meaning':'Эти данные описывают прошлый период, а не текущие условия.'})}}]})
                original=app.state.client
                app.state.client=httpx.AsyncClient(transport=httpx.MockTransport(handler))
                try:
                    result=client.post('/v1/explain-dataset',json={'station':'TR169','role':'geodesist',
                        'kind':kind,'data_status':status,'sample_count':2,'last_value_mhz':5.2})
                    self.assertEqual(result.json()['source'],'deepseek')
                finally:
                    client.portal.call(app.state.client.aclose)
                    app.state.client=original

    def test_empty_data_returns_explicit_template(self):
        with patch.dict(os.environ,{'LLM_PROVIDER':'polza','POLZA_API_KEY':'test'}), TestClient(app) as client:
            result=client.post('/v1/explain-dataset',json={'station':'TR169','role':'geodesist',
                'kind':'weekly','data_status':'unavailable','sample_count':0})
            self.assertEqual(result.status_code,200)
            self.assertEqual(result.json()['source'],'template')
