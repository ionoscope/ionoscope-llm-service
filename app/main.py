import asyncio
import os
import re
from contextlib import asynccontextmanager

import httpx
from fastapi import FastAPI, HTTPException, Request

from .policy import baseline
from .config import PROVIDER_DEFAULTS, ProviderSettings, provider_settings
from .provider import InvalidProviderResponse, OverrideKeyRejected, explain
from .schemas import ExplainRequest, ExplainResponse, DatasetRequest, DatasetExplanation
from .role_advice import generate


@asynccontextmanager
async def lifespan(app: FastAPI):
    config = provider_settings()
    app.state.provider_config = config
    app.state.timeout = float(os.getenv("DEEPSEEK_TIMEOUT_SECONDS", "30"))
    concurrency = int(os.getenv("LLM_MAX_CONCURRENT", "2"))
    if concurrency < 1 or not 0 < app.state.timeout <= 120:
        raise ValueError("Invalid concurrency or timeout configuration")
    app.state.slots = asyncio.Semaphore(concurrency)
    async with httpx.AsyncClient() as client:
        app.state.client = client
        yield


app = FastAPI(title="IonoScope explanation service", lifespan=lifespan)


def request_settings(request: Request) -> tuple[ProviderSettings, bool]:
    provider = request.headers.get("X-IonoScope-LLM-Provider")
    key = request.headers.get("X-IonoScope-LLM-Key")
    if provider is None and key is None and not request.url.path.startswith("/v1/personal/"):
        return request.app.state.provider_config, False
    if provider not in PROVIDER_DEFAULTS or key is None or not re.fullmatch(r"[!-~]{5,512}", key):
        raise HTTPException(422, detail={
            "code": "invalid_override", "message": "A valid personal provider and key are required",
        })
    endpoint, model = PROVIDER_DEFAULTS[provider]
    return ProviderSettings(provider, endpoint, model, key), True


def rejected_key() -> HTTPException:
    return HTTPException(424, detail={
        "code": "override_key_rejected", "message": "Provider rejected the personal key",
    })


@app.post('/v1/personal/explain-dataset', response_model=DatasetExplanation)
@app.post('/v1/explain-dataset', response_model=DatasetExplanation)
async def explain_dataset(payload: DatasetRequest, request: Request):
    state = request.app.state
    config, personal = request_settings(request)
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
    if not config.key:
        result.fallback_reason = 'not_configured'
        return result
    acquired = False
    try:
        await asyncio.wait_for(state.slots.acquire(), timeout=5)
        acquired = True
        if payload.allowed_actions:
            result.advice = await generate(state.client, payload, config.key, config.model, state.timeout,
                                           config.provider, config.endpoint, personal=personal)
            result.meaning = result.advice.meaning
        else:
            try:
                result.meaning = await explain(state.client, payload, config.key, config.model, min(state.timeout, 15),
                    provider=config.provider, endpoint=config.endpoint, personal=personal)
            except InvalidProviderResponse:
                result.meaning = await explain(state.client, payload, config.key, config.model, min(state.timeout, 15),
                    provider=config.provider, endpoint=config.endpoint, format_correction=True, personal=personal)
        result.source, result.provider, result.model = 'deepseek', config.provider, config.model
        result.fallback_reason = None
    except OverrideKeyRejected:
        raise rejected_key() from None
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
    config = request.app.state.provider_config
    return {"status": "ok", "provider_configured": bool(config.key),
            "provider": config.provider, "model": config.model}


@app.post("/v1/personal/explain", response_model=ExplainResponse)
@app.post("/v1/explain", response_model=ExplainResponse)
async def explain_forecast(payload: ExplainRequest, request: Request):
    result = baseline(payload)
    state = request.app.state
    config, personal = request_settings(request)
    if not config.key or payload.forecast.freshness != "fresh":
        return result
    acquired = False
    try:
        await asyncio.wait_for(state.slots.acquire(), timeout=0.1)
        acquired = True
        result.meaning = await explain(state.client, payload, config.key, config.model, state.timeout,
                                       provider=config.provider, endpoint=config.endpoint, personal=personal)
        result.source = "deepseek"
        result.model = config.model
        result.provider = config.provider
    except OverrideKeyRejected:
        raise rejected_key() from None
    except (httpx.HTTPError, InvalidProviderResponse, TimeoutError):
        # Keep the deterministic response; never expose provider errors or secrets.
        pass
    finally:
        if acquired:
            state.slots.release()
    return result
