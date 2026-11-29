import os
from dataclasses import dataclass, field


@dataclass(frozen=True)
class ProviderSettings:
    provider: str
    endpoint: str
    model: str
    key: str = field(repr=False)


def provider_settings() -> ProviderSettings:
    provider = os.getenv('LLM_PROVIDER', 'polza').strip().lower()
    if provider == 'polza':
        return ProviderSettings(provider, 'https://polza.ai/api/v1/chat/completions',
            os.getenv('POLZA_MODEL', 'deepseek/deepseek-v4-flash'),
            os.getenv('POLZA_API_KEY', '').strip())
    if provider == 'deepseek':
        return ProviderSettings(provider, 'https://api.deepseek.com/chat/completions',
            os.getenv('DEEPSEEK_MODEL', 'deepseek-flash'),
            os.getenv('DEEPSEEK_API_KEY', '').strip())
    raise ValueError('LLM_PROVIDER must be polza or deepseek')
