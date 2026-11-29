"""Read local station data and exercise the real forecast -> LLM -> SSE path.

If a provider key is configured, an explanation request can be billable.
"""
import json
from urllib.request import Request, urlopen
from urllib.error import HTTPError

BASE = 'http://127.0.0.1:8000'


def request(path, body=None):
    data = json.dumps(body).encode() if body is not None else None
    req = Request(BASE+path, data=data, headers={'Content-Type':'application/json'})
    with urlopen(req, timeout=60) as response:
        return response.read().decode()


def main():
    stations = json.loads(request('/api/v1/forecast/stations'))['stations']
    print('Stations:', len(stations))
    for station in stations:
        if not station.get('forecast_available'):
            continue
        try:
            forecast = json.loads(request('/api/v1/forecast', {'station':station['code'], 'role':'geodesist'}))
        except HTTPError:
            continue
        facts = json.loads(request('/api/v1/observations/'+station['code']))
        stream = request('/api/v1/explain', {'forecast_id':forecast['forecast_id'], 'role':'geodesist'})
        done = [frame for frame in stream.split('\n\n') if frame.startswith('event: done')]
        if not done:
            raise RuntimeError('No completed explanation event: '+stream[:300])
        result = json.loads(done[0].split('data: ',1)[1])
        print(json.dumps({'station':station['code'],
            'observations':sum(p['value'] is not None for p in facts['observed']),
            'forecast_time':forecast['forecast_timestamp'],
            'explanation_source':result.get('source','cached'), 'model':result['model'],
            'text':result['text']},ensure_ascii=False,indent=2))
        return 0
    print('No currently usable forecast; observations remain independently accessible.')
    return 2


if __name__ == '__main__':
    raise SystemExit(main())
