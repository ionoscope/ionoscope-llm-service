"""Three potentially billable real-data explanation checks through the local API."""
import json
from pathlib import Path
from urllib.request import Request, urlopen


results=[]
for kind in ('observations','archive','weekly'):
    request=Request('http://127.0.0.1:8000/api/v1/explain/dataset',
        data=json.dumps({'station':'TR169','role':'drone_pilot','kind':kind}).encode(),
        headers={'Content-Type':'application/json'})
    with urlopen(request,timeout=60) as response:
        result=json.load(response)
    results.append(result)
    print(json.dumps({'kind':kind,'source':result['source'],'model':result['model'],
        'status':result['context']['data_status'],'samples':result['context']['sample_count'],
        'fallback_reason':result.get('fallback_reason')},ensure_ascii=True))
destination=Path(__file__).resolve().parents[1]/'output/dataset-explanations.json'
destination.parent.mkdir(parents=True,exist_ok=True)
destination.write_text(json.dumps(results,ensure_ascii=False,indent=2),encoding='utf-8')
print('Validated outputs saved:',destination)
