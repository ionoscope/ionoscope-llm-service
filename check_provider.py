"""One explicitly requested, potentially billable provider test using synthetic input."""
import asyncio
import json
import os
from pathlib import Path

import httpx
from dotenv import load_dotenv

from app.config import provider_settings
from app.provider import explain, InvalidProviderResponse
from app.schemas import ExplainRequest


async def main():
    root = Path(__file__).resolve().parent
    load_dotenv(root / '.env', override=False)
    config = provider_settings()
    if not config.key:
        print('API key is not configured. Fill POLZA_API_KEY in .env. No request sent.')
        return 1
    request = ExplainRequest.model_validate_json((root/'examples/nvis-context.json').read_text(encoding='utf-8'))
    try:
        async with httpx.AsyncClient() as client:
            wording = await explain(client, request, config.key, config.model,
                float(os.getenv('DEEPSEEK_TIMEOUT_SECONDS', '30')),
                provider=config.provider, endpoint=config.endpoint)
    except httpx.HTTPStatusError as exc:
        # Do not print provider response bodies, headers or the API key.
        print(f'Provider returned HTTP {exc.response.status_code}. Check balance, key and model access.')
        return 1
    except (httpx.HTTPError, InvalidProviderResponse):
        print('Provider connection or output validation failed. No validated explanation obtained.')
        return 1
    print(json.dumps({'provider':config.provider, 'model':config.model, 'meaning':wording}, ensure_ascii=False, indent=2))
    return 0


if __name__ == '__main__':
    raise SystemExit(asyncio.run(main()))
