"""Tests for the ``claude-subscription`` provider.

The subscription provider runs the agent workflow on a Claude Pro/Max
subscription by authenticating the normal Anthropic Messages API with a
Claude Code OAuth token (``CLAUDE_CODE_OAUTH_TOKEN``) instead of a
pay-per-token ``ANTHROPIC_API_KEY``. The whole LangChain ``ChatAnthropic``
stack is reused so tools / debates / structured output keep working.

These tests construct the real ``SubscriptionChatAnthropic`` (no network
calls) and introspect the underlying ``anthropic`` client and request
payload to prove that:

* only ``Authorization: Bearer`` is sent (never ``x-api-key``),
* the ``anthropic-beta: oauth-2025-04-20`` contract header is attached,
* the Claude Code identity system block is injected, and
* token resolution / effort-gating behave as expected.
"""

import pytest

from tradingagents.llm_clients import claude_subscription_client as mod
from tradingagents.llm_clients.claude_subscription_client import (
    CLAUDE_CODE_IDENTITY,
    ClaudeSubscriptionClient,
    OAUTH_BETA_HEADER,
    SubscriptionChatAnthropic,
    resolve_subscription_token,
)
from tradingagents.llm_clients.factory import create_llm_client
from tradingagents.llm_clients.api_key_env import get_api_key_env
from tradingagents.llm_clients.model_catalog import get_model_options


PROVIDER = "claude-subscription"
# Deliberately does NOT use the real ``sk-ant-oat01-`` OAuth-token prefix so
# secret scanners / push protection never flag this fixture as a live token.
TOKEN = "oauth-test-token-UNITTEST"


@pytest.fixture(autouse=True)
def _clear_auth_env(monkeypatch):
    """Each test starts with a clean auth environment."""
    for var in ("CLAUDE_CODE_OAUTH_TOKEN", "ANTHROPIC_AUTH_TOKEN", "ANTHROPIC_API_KEY"):
        monkeypatch.delenv(var, raising=False)


def _build_llm(monkeypatch, model="claude-sonnet-4-6", token=TOKEN, **kwargs):
    if token is not None:
        monkeypatch.setenv("CLAUDE_CODE_OAUTH_TOKEN", token)
    return ClaudeSubscriptionClient(model, **kwargs).get_llm()


@pytest.mark.unit
class TestFactoryRouting:
    def test_factory_routes_to_subscription_client(self):
        client = create_llm_client(PROVIDER, "claude-sonnet-4-6")
        assert isinstance(client, ClaudeSubscriptionClient)

    def test_factory_routing_is_case_insensitive(self):
        client = create_llm_client("Claude-Subscription", "claude-opus-4-8")
        assert isinstance(client, ClaudeSubscriptionClient)


@pytest.mark.unit
class TestBearerAuth:
    def test_uses_auth_token_not_api_key(self, monkeypatch):
        llm = _build_llm(monkeypatch)
        underlying = llm._client
        assert underlying.auth_token == TOKEN
        assert underlying.api_key is None
        assert underlying.auth_headers == {"Authorization": f"Bearer {TOKEN}"}

    def test_no_api_key_leak_when_env_api_key_present(self, monkeypatch):
        """A stray ANTHROPIC_API_KEY must never become an x-api-key header."""
        monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-SHOULD-NOT-LEAK")
        llm = _build_llm(monkeypatch)
        headers = llm._client.auth_headers
        assert "X-Api-Key" not in headers
        assert "x-api-key" not in {k.lower(): v for k, v in headers.items()}
        assert headers == {"Authorization": f"Bearer {TOKEN}"}

    def test_async_client_also_bearer(self, monkeypatch):
        llm = _build_llm(monkeypatch)
        assert llm._async_client.auth_token == TOKEN
        assert llm._async_client.api_key is None

    def test_token_not_leaked_in_repr(self, monkeypatch):
        """The token is a SecretStr — it must not appear in repr/serialization."""
        llm = _build_llm(monkeypatch)
        assert TOKEN not in repr(llm)
        assert TOKEN not in str(llm.subscription_token)


@pytest.mark.unit
class TestOAuthContractHeaders:
    def test_beta_header_in_default_headers(self, monkeypatch):
        llm = _build_llm(monkeypatch)
        assert llm._client_params["default_headers"].get("anthropic-beta") == OAUTH_BETA_HEADER

    def test_beta_present_in_betas_list(self, monkeypatch):
        """oauth beta must ride along in the betas list so it survives the
        beta endpoint used when tools are bound."""
        llm = _build_llm(monkeypatch)
        assert OAUTH_BETA_HEADER in (llm.betas or [])


@pytest.mark.unit
class TestSystemIdentityInjection:
    def test_identity_prepended_when_system_present(self, monkeypatch):
        from langchain_core.messages import SystemMessage, HumanMessage

        llm = _build_llm(monkeypatch)
        payload = llm._get_request_payload(
            [SystemMessage("Original system prompt"), HumanMessage("hi")]
        )
        system = payload["system"]
        assert isinstance(system, list)
        assert system[0] == {"type": "text", "text": CLAUDE_CODE_IDENTITY}
        # original instructions preserved after the identity block
        assert any(
            isinstance(b, dict) and b.get("text") == "Original system prompt"
            for b in system
        )

    def test_identity_injected_when_no_system(self, monkeypatch):
        from langchain_core.messages import HumanMessage

        llm = _build_llm(monkeypatch)
        payload = llm._get_request_payload([HumanMessage("hi only")])
        assert payload["system"] == [{"type": "text", "text": CLAUDE_CODE_IDENTITY}]

    def test_identity_is_first_block_only_once(self, monkeypatch):
        from langchain_core.messages import SystemMessage, HumanMessage

        llm = _build_llm(monkeypatch)
        payload = llm._get_request_payload(
            [SystemMessage("foo"), HumanMessage("bar")]
        )
        identities = [
            b for b in payload["system"]
            if isinstance(b, dict) and b.get("text") == CLAUDE_CODE_IDENTITY
        ]
        assert len(identities) == 1


@pytest.mark.unit
class TestTokenResolution:
    def test_explicit_token_wins(self, monkeypatch):
        monkeypatch.setenv("CLAUDE_CODE_OAUTH_TOKEN", "env-token")
        assert resolve_subscription_token("explicit") == "explicit"

    def test_claude_code_oauth_token_used(self, monkeypatch):
        monkeypatch.setenv("CLAUDE_CODE_OAUTH_TOKEN", "cc-token")
        assert resolve_subscription_token() == "cc-token"

    def test_anthropic_auth_token_fallback(self, monkeypatch):
        monkeypatch.setenv("ANTHROPIC_AUTH_TOKEN", "fallback-token")
        assert resolve_subscription_token() == "fallback-token"

    def test_claude_code_token_preferred_over_fallback(self, monkeypatch):
        monkeypatch.setenv("CLAUDE_CODE_OAUTH_TOKEN", "primary")
        monkeypatch.setenv("ANTHROPIC_AUTH_TOKEN", "secondary")
        assert resolve_subscription_token() == "primary"

    def test_missing_token_raises_with_helpful_message(self, monkeypatch):
        # _clear_auth_env already removed every token var
        with pytest.raises(ValueError) as exc:
            ClaudeSubscriptionClient("claude-sonnet-4-6").get_llm()
        msg = str(exc.value).lower()
        assert "setup-token" in msg or "claude_code_oauth_token" in msg


@pytest.mark.unit
class TestEffortGate:
    def test_effort_forwarded_for_supported_model(self, monkeypatch):
        llm = _build_llm(monkeypatch, model="claude-opus-4-8", effort="high")
        assert llm.effort == "high"

    def test_effort_dropped_for_haiku(self, monkeypatch):
        llm = _build_llm(monkeypatch, model="claude-haiku-4-5", effort="medium")
        assert not llm.effort


@pytest.mark.unit
class TestModelValidation:
    def test_known_anthropic_model_validates(self):
        assert ClaudeSubscriptionClient("claude-opus-4-8").validate_model() is True

    def test_unknown_model_warns(self, monkeypatch):
        monkeypatch.setenv("CLAUDE_CODE_OAUTH_TOKEN", TOKEN)
        with pytest.warns(RuntimeWarning, match="not in the known model list"):
            ClaudeSubscriptionClient("claude-imaginary-9").get_llm()


@pytest.mark.unit
class TestCatalogAndKeyEnv:
    def test_token_env_var_registered(self):
        assert get_api_key_env(PROVIDER) == "CLAUDE_CODE_OAUTH_TOKEN"

    def test_model_catalog_exposes_claude_models(self):
        deep = dict((label, value) for label, value in get_model_options(PROVIDER, "deep"))
        quick = dict((label, value) for label, value in get_model_options(PROVIDER, "quick"))
        assert "claude-opus-4-8" in deep.values()
        assert "claude-sonnet-4-6" in quick.values()

    def test_catalog_matches_anthropic(self):
        assert get_model_options(PROVIDER, "deep") == get_model_options("anthropic", "deep")
        assert get_model_options(PROVIDER, "quick") == get_model_options("anthropic", "quick")


@pytest.mark.unit
class TestGraphProviderKwargs:
    def test_subscription_effort_mapped_like_anthropic(self):
        import types
        from tradingagents.graph.trading_graph import TradingAgentsGraph

        fake = types.SimpleNamespace(
            config={"llm_provider": PROVIDER, "anthropic_effort": "high"}
        )
        kwargs = TradingAgentsGraph._get_provider_kwargs(fake)
        assert kwargs["effort"] == "high"
