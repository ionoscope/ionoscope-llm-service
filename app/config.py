import os
from dataclasses import dataclass, field


@dataclass(frozen=True)
class ProviderSettings:
    provider: str
    endpoint: str
    model: str
    key: str = field(repr=False)


PROVIDER_DEFAULTS = {
    "polza": ("https://polza.ai/api/v1/chat/completions", "deepseek/deepseek-v4-flash"),
    "deepseek": ("https://api.deepseek.com/chat/completions", "deepseek-flash"),
}


def provider_settings() -> ProviderSettings:
    provider = os.getenv("LLM_PROVIDER", "polza").strip().lower()
    if provider not in PROVIDER_DEFAULTS:
        raise ValueError("LLM_PROVIDER must be polza or deepseek")
    endpoint, default_model = PROVIDER_DEFAULTS[provider]
    prefix = provider.upper()
    return ProviderSettings(provider, endpoint, os.getenv(f"{prefix}_MODEL", default_model),
                            os.getenv(f"{prefix}_API_KEY", "").strip())
