"""Provider registry — manages LLM provider instances."""

from __future__ import annotations

from .protocol import Provider


def parse_model_string(model_string: str) -> tuple[str, str] | None:
    """Parse 'openai:gpt-4o' -> ('openai', 'gpt-4o')."""
    idx = model_string.find(":")
    if idx == -1:
        return None
    return model_string[:idx], model_string[idx + 1 :]


class ProviderRegistry:
    """Registry of LLM provider instances, keyed by name."""

    def __init__(self) -> None:
        self._providers: dict[str, Provider] = {}

    def register(self, provider: Provider) -> None:
        self._providers[provider.name] = provider

    def get(self, name: str) -> Provider | None:
        return self._providers.get(name)

    def list(self) -> list[str]:
        return list(self._providers.keys())

    def resolve(self, model_string: str) -> tuple[Provider, str] | None:
        """Resolve model string to (provider_instance, model_name)."""
        parsed = parse_model_string(model_string)
        if not parsed:
            return None
        provider_name, model = parsed
        provider = self._providers.get(provider_name)
        if not provider:
            return None
        return provider, model
