"""Explicit live provider check: four roles by four synthetic dataset kinds."""
import argparse
import asyncio
import json
from pathlib import Path
import sys

import httpx
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from app.config import provider_settings
from app.provider import InvalidProviderResponse
from app.role_advice import generate
from app.schemas import DatasetRequest


async def main(destination, retry_report=None):
    load_dotenv(ROOT / '.env')
    config = provider_settings()
    if not config.key:
        raise SystemExit('Provider key is not configured')
    slots = asyncio.Semaphore(2)
    previous=json.loads(retry_report.read_text(encoding='utf-8'))['results'] if retry_report else []
    passed={(row['role'],row['kind']):row for row in previous if row['status']=='passed'}
    async with httpx.AsyncClient() as client:
        async def check(role, kind):
            if (role,kind) in passed:
                return passed[role,kind]
            future = kind in ('forecast', 'weekly')
            context = DatasetRequest(station='TR169', role=role, kind=kind,
                data_status='current' if future else 'historical', sample_count=25,
                minimum_mhz=4, maximum_mhz=6, last_value_mhz=5.4,
                reference_median_mhz=4, reference_samples=25, deviation_percent=35,
                profile={'location':'Москва','gnss_mode':'RTK','solution':'FLOAT',
                    'satellites':19,'communication_mode':'nvis',
                    'allowed_channels_mhz':[3.5,7.1],'route':'Москва — Казань'},
                allowed_actions=['review_forecast_window' if future else 'obtain_fresh_data'],
                forecast_outlook={'selection':'next_interval','predicted_mhz':5.4,
                    'observed_interval_mhz':5.1,'forecast_minus_observed_mhz':0.3,
                    'minutes_before_target_end':1440} if future else None,
                space_weather={'timing_relation':'current_monitoring_only_not_historical_reconstruction_or_weekly_prediction',
                    'metrics':{'kp':{'status':'current','value':2},
                               'tec':{'status':'stale','value':12},
                               'roti':{'status':'no_coverage'}}})
            row={'role':role,'kind':kind,'synthetic':True,'input':context.model_dump(mode='json')}
            traces=[]
            class TracedClient:
                async def post(self,*args,**kwargs):
                    response=await client.post(*args,**kwargs)
                    if response.is_success:
                        payload=response.json()
                        traces.append({'choices':payload.get('choices'), 'usage':payload.get('usage')})
                    return response
            async with slots:
                try:
                    advice=await generate(TracedClient(),context,config.key,config.model,30,
                                          config.provider,config.endpoint)
                    row.update(status='passed',advice=advice.model_dump())
                except (httpx.HTTPError, TimeoutError, ValueError) as exc:
                    row.update(status='failed',error=type(exc).__name__)
                    row['provider_responses']=traces
                    if isinstance(exc, InvalidProviderResponse):
                        row['fallback_reason']='invalid_output'
                        row['validation_error']=str(exc)
                    elif isinstance(exc, TimeoutError):
                        row['fallback_reason']='busy'
                    else:
                        row['fallback_reason']='provider_error'
                print(json.dumps({key:row[key] for key in
                    ('role','kind','status','fallback_reason','error','validation_error') if key in row}),flush=True)
            return row
        results=await asyncio.gather(*(check(role,kind)
            for role in ('hf_operator','geodesist','drone_pilot','aviation_emergency')
            for kind in ('observations','archive','forecast','weekly')))
    destination.parent.mkdir(parents=True,exist_ok=True)
    destination.write_text(json.dumps({'provider':config.provider,'model':config.model,
        'limitation':'Synthetic provider check; not a live-data UI or factual correctness certification.',
        'results':results},ensure_ascii=False,indent=2),encoding='utf-8')
    print(f'Report: {destination}')
    return int(any(row['status']!='passed' for row in results))


if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--live',action='store_true',required=True,
                        help='Send up to 32 potentially billable provider requests including retries')
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--retry-report',type=Path,help='Reuse passed cases and retry failed ones from this report')
    args=parser.parse_args()
    raise SystemExit(asyncio.run(main(args.output,args.retry_report)))
