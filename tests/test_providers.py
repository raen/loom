"""Tests for provider registry."""

from loom.providers.registry import ProviderRegistry, parse_model_string


class FakeProvider:
    def __init__(self, name: str):
        self.name = name

    async def generate(self, request):
        ...

    def stream(self, request):
        ...


# ─── parse_model_string ─────────────────────────────────────────────────────


def test_parse_model_string():
    assert parse_model_string("openai:gpt-4o") == ("openai", "gpt-4o")
    assert parse_model_string("gemini:gemini-2.0-flash") == ("gemini", "gemini-2.0-flash")


def test_parse_model_string_no_colon():
    assert parse_model_string("no-colon") is None


def test_parse_model_string_empty():
    assert parse_model_string("") is None


def test_parse_model_string_colon_at_start():
    result = parse_model_string(":model")
    assert result == ("", "model")


# ─── ProviderRegistry ───────────────────────────────────────────────────────


def test_register_and_get():
    reg = ProviderRegistry()
    prov = FakeProvider("openai")
    reg.register(prov)
    assert reg.get("openai") is prov
    assert reg.get("unknown") is None


def test_list_providers():
    reg = ProviderRegistry()
    reg.register(FakeProvider("openai"))
    reg.register(FakeProvider("gemini"))
    names = reg.list()
    assert "openai" in names
    assert "gemini" in names


def test_resolve():
    reg = ProviderRegistry()
    prov = FakeProvider("openai")
    reg.register(prov)

    result = reg.resolve("openai:gpt-4o")
    assert result is not None
    provider, model = result
    assert provider is prov
    assert model == "gpt-4o"


def test_resolve_unknown_provider():
    reg = ProviderRegistry()
    assert reg.resolve("unknown:model") is None


def test_resolve_invalid_string():
    reg = ProviderRegistry()
    assert reg.resolve("no-colon") is None


def test_register_overwrites():
    reg = ProviderRegistry()
    prov1 = FakeProvider("openai")
    prov2 = FakeProvider("openai")
    reg.register(prov1)
    reg.register(prov2)
    assert reg.get("openai") is prov2
