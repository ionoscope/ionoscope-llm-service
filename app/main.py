import asyncio
import os
from contextlib import asynccontextmanager

import httpx
from fastapi import FastAPI, Request

from .policy import baseline
from .config import provider_settings
from .provider import InvalidProviderResponse, explain
from .schemas import ExplainRequest, ExplainResponse, DatasetRequest, DatasetExplanation
from .role_advice import generate


@asynccontextmanager
async def lifespan(app: FastAPI):
    config = provider_settings()
    app.state.key = config.key
    app.state.model = config.model
    app.state.provider = config.provider
    app.state.endpoint = config.endpoint
    app.state.timeout = float(os.getenv("DEEPSEEK_TIMEOUT_SECONDS", "30"))
    concurrency = int(os.getenv("LLM_MAX_CONCURRENT", "2"))
    if concurrency < 1 or not 0 < app.state.timeout <= 120:
        raise ValueError("Invalid concurrency or timeout configuration")
    app.state.slots = asyncio.Semaphore(concurrency)
    async with httpx.AsyncClient() as client:
        app.state.client = client
        yield


app = FastAPI(title="IonoScope explanation service", lifespan=lifespan)


@app.post('/v1/explain-dataset', response_model=DatasetExplanation)
async def explain_dataset(payload: DatasetRequest, request: Request):
    state = request.app.state
    templates = {
        'observations': 'Это доступные фактические измерения слоя ионосферы. Они описывают указанный период, а не гарантируют текущие условия.',
        'archive': 'Это сохранённые расчёты модели и результаты их проверки по факту, если он доступен. Архивные значения не являются действующим прогнозом.',
        'weekly': 'Это экспериментальный недельный расчёт. Его применимость зависит от времени выпуска, свежести входных данных и проверки качества.',
        'forecast': 'Это краткосрочный расчёт модели для указанного интервала. Он не определяет точность GNSS или безопасность полёта.',
    }
    result = DatasetExplanation(meaning=templates[payload.kind], source='template')
    if not payload.sample_count or payload.data_status == 'unavailable':
        result.meaning = 'Данных для этого раздела пока нет. Дождитесь поступления измерений или расчёта; отсутствие данных не означает спокойные условия.'
        result.fallback_reason = 'no_data'
        if not payload.allowed_actions:
            return result
    if not state.key:
        result.fallback_reason = 'not_configured'
        return result
    acquired = False
    try:
        await asyncio.wait_for(state.slots.acquire(), timeout=5)
        acquired = True
        if payload.allowed_actions:
            result.advice = await generate(state.client,payload,state.key,state.model,state.timeout,state.provider,state.endpoint)
            result.meaning = result.advice.meaning
        else:
          try:
            result.meaning = await explain(state.client, payload, state.key, state.model, min(state.timeout,15),
                provider=state.provider, endpoint=state.endpoint)
          except InvalidProviderResponse:
            result.meaning = await explain(state.client, payload, state.key, state.model, min(state.timeout,15),
                provider=state.provider, endpoint=state.endpoint, format_correction=True)
        result.source, result.provider, result.model = 'deepseek', state.provider, state.model
        result.fallback_reason = None
    except httpx.HTTPError:
        result.fallback_reason = 'provider_error'
    except InvalidProviderResponse:
        result.fallback_reason = 'invalid_output'
    except TimeoutError:
        result.fallback_reason = 'busy'
    finally:
        if acquired:
            state.slots.release()
    return result


@app.get("/health")
async def health(request: Request):
    # Configuration status only; does not make a billable provider call.
    return {"status": "ok", "provider_configured": bool(request.app.state.key),
            "provider": request.app.state.provider, "model": request.app.state.model}


@app.post("/v1/explain", response_model=ExplainResponse)
async def explain_forecast(payload: ExplainRequest, request: Request):
    result = baseline(payload)
    state = request.app.state
    if not state.key or payload.forecast.freshness != "fresh":
        return result
    acquired = False
    try:
        await asyncio.wait_for(state.slots.acquire(), timeout=0.1)
        acquired = True
        result.meaning = await explain(state.client, payload, state.key, state.model, state.timeout,
                                       provider=state.provider, endpoint=state.endpoint)
        result.source = "deepseek"
        result.model = state.model
        result.provider = state.provider
    except (httpx.HTTPError, InvalidProviderResponse, TimeoutError):
        # Keep the deterministic response; never expose provider errors or secrets.
        pass
    finally:
        if acquired:
            state.slots.release()
    return result
