"""Four potentially billable role checks through the running local API."""
import json
from pathlib import Path
from urllib.request import Request, urlopen

profiles = {
    'geodesist': dict(location='Москва',gnss_mode='RTK',solution='FLOAT',
        base_length_km=18,required_accuracy_m=0.02,receiver_frequencies=2),
    'drone_pilot': dict(location='Москва',gnss_mode='RTK',solution='FIX',
        satellites=19,receiver_frequencies=2),
    'hf_operator': dict(location='Москва',communication_mode='nvis',allowed_channels_mhz=[3.5,7.1]),
    'aviation_emergency': dict(route='Москва — Казань'),
}
results=[]
for role,profile in profiles.items():
    request=Request('http://127.0.0.1:8000/api/v1/explain/dataset',
        data=json.dumps(dict(station='TR169',role=role,kind='observations',profile=profile)).encode(),
        headers={'Content-Type':'application/json'})
    with urlopen(request,timeout=60) as response:
        result=json.load(response)
    results.append(result)
    print(json.dumps(dict(role=role,source=result['source'],advice=result.get('advice'),
        fallback=result.get('fallback_reason')),ensure_ascii=False),flush=True)
destination=Path(__file__).resolve().parents[1]/'output/role-advice-check.json'
destination.parent.mkdir(parents=True,exist_ok=True)
destination.write_text(json.dumps(results,ensure_ascii=False,indent=2),encoding='utf-8')
assert all(r['source']=='deepseek' and r.get('advice') for r in results), 'Some model answers failed validation'
