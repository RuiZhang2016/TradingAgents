"""Run the agent workflow on a Claude Pro/Max subscription.

Most providers in this package bill per token against an API key. This
client instead authenticates the ordinary Anthropic Messages API with a
**Claude Code OAuth token**, so calls draw down the user's Claude
subscription quota rather than a metered ``ANTHROPIC_API_KEY``.

The token is what ``claude setup-token`` (the Claude Code CLI) mints for
headless / automation use; it lives in the ``CLAUDE_CODE_OAUTH_TOKEN``
environment variable (``ANTHROPIC_AUTH_TOKEN`` is accepted as a fallback).
Using it is subject to Anthropic's usage policies for Claude subscriptions
and Claude Code.

Implementation strategy: subclass the package's ``NormalizedChatAnthropic``
so the entire LangChain stack — tool calling, debates, structured output —
keeps working unchanged. Only the transport is swapped:

* ``_client_params`` passes ``auth_token`` (not ``api_key``) to the
  ``anthropic`` SDK, which then emits a single ``Authorization: Bearer``
  header and no ``x-api-key``. Passing ``auth_token`` explicitly also
  stops the SDK from picking up a stray ``ANTHROPIC_API_KEY`` from the
  environment.
* the OAuth-scoped requests carry the ``anthropic-beta: oauth-2025-04-20``
  contract header (in both ``default_headers`` and the ``betas`` list so it
  survives the beta endpoint used once tools are bound), and
* ``_get_request_payload`` prepends the Claude Code identity system block
  that subscription tokens require.
"""

from functools import cached_property
from typing import Any, Optional
import os

from langchain_anthropic.chat_models import _USER_AGENT
from pydantic import SecretStr

from .anthropic_client import AnthropicClient, NormalizedChatAnthropic
from .validators import validate_model


# The beta header Anthropic requires on subscription/OAuth-scoped requests.
# Pinned as a constant so it is updated in exactly one place if the
# contract changes.
OAUTH_BETA_HEADER = "oauth-2025-04-20"

# Subscription (OAuth) tokens are validated against the Claude Code client
# identity. This is the same first system block Claude Code itself sends;
# without it the API rejects the request.
CLAUDE_CODE_IDENTITY = "You are Claude Code, Anthropic's official CLI for Claude."

# Token lookup order. ``CLAUDE_CODE_OAUTH_TOKEN`` is what ``claude
# setup-token`` exports and matches Claude Code's own variable name;
# ``ANTHROPIC_AUTH_TOKEN`` is the anthropic SDK's native bearer variable
# and is honored as a fallback.
_TOKEN_ENV_VARS = ("CLAUDE_CODE_OAUTH_TOKEN", "ANTHROPIC_AUTH_TOKEN")

# Display/provider label used in unknown-model warnings.
_PROVIDER_LABEL = "claude-subscription"


def resolve_subscription_token(explicit: Optional[str] = None) -> Optional[str]:
    """Resolve the subscription OAuth token.

    Precedence: an explicit value (passed programmatically) > the
    ``CLAUDE_CODE_OAUTH_TOKEN`` env var > the ``ANTHROPIC_AUTH_TOKEN``
    fallback. Returns ``None`` when no token is available.
    """
    if explicit:
        return explicit
    for var in _TOKEN_ENV_VARS:
        value = os.environ.get(var)
        if value:
            return value
    return None


class SubscriptionChatAnthropic(NormalizedChatAnthropic):
    """``ChatAnthropic`` that authenticates with a subscription OAuth token.

    Everything inherited from ``NormalizedChatAnthropic`` (content
    normalization, tool calling, structured output) is preserved; only the
    underlying client's auth and the system prompt are adjusted.
    """

    # Declared field (not an "extra" kwarg) so ChatAnthropic's build_extra
    # validator leaves it alone instead of folding it into model_kwargs.
    # SecretStr keeps the token out of reprs and LangChain trace payloads,
    # mirroring how anthropic_api_key is handled. A plain str is coerced.
    subscription_token: SecretStr = SecretStr("")

    @cached_property
    def _client_params(self) -> dict[str, Any]:  # type: ignore[override]
        # Mirror the parent's client-params shape but swap api_key -> auth_token
        # and attach the OAuth beta header. Built fresh (rather than calling
        # super) to avoid ever materializing an api_key into the params.
        default_headers: dict[str, str] = {
            "User-Agent": _USER_AGENT,
            "anthropic-beta": OAUTH_BETA_HEADER,
        }
        if self.default_headers:
            default_headers.update(self.default_headers)

        params: dict[str, Any] = {
            "auth_token": self.subscription_token.get_secret_value(),
            "base_url": self.anthropic_api_url,
            "max_retries": self.max_retries,
            "default_headers": default_headers,
        }
        # value <= 0 means "ignore"; None is a meaningful (no-timeout) value.
        if self.default_request_timeout is None or self.default_request_timeout > 0:
            params["timeout"] = self.default_request_timeout
        return params

    def _get_request_payload(self, input_, *, stop=None, **kwargs) -> dict:
        """Prepend the Claude Code identity block the OAuth contract requires."""
        payload = super()._get_request_payload(input_, stop=stop, **kwargs)
        identity = {"type": "text", "text": CLAUDE_CODE_IDENTITY}
        system = payload.get("system")
        if system is None:
            payload["system"] = [identity]
        elif isinstance(system, str):
            payload["system"] = [identity, {"type": "text", "text": system}]
        elif isinstance(system, list):
            payload["system"] = [identity, *system]
        else:  # pragma: no cover - defensive; anthropic only emits str/list
            payload["system"] = [identity]
        return payload


class ClaudeSubscriptionClient(AnthropicClient):
    """Client that builds a subscription-authenticated Claude model."""

    # Surfaces a clean name in unknown-model warnings instead of the
    # class-name-derived default.
    provider = _PROVIDER_LABEL

    def get_llm(self) -> Any:
        """Return a ``SubscriptionChatAnthropic`` wired to the OAuth token."""
        token = resolve_subscription_token(
            self.kwargs.get("subscription_token") or self.kwargs.get("auth_token")
        )
        if not token:
            raise ValueError(
                "No Claude subscription token found. Run `claude setup-token` "
                "(Claude Code CLI) to mint one, then set CLAUDE_CODE_OAUTH_TOKEN "
                "in your environment or .env. This runs the agents on your "
                "Claude Pro/Max subscription instead of a metered API key."
            )

        llm_kwargs = self._build_llm_kwargs()
        # Subscription auth is bearer-only; never forward an api_key.
        llm_kwargs.pop("api_key", None)
        # Keep the OAuth beta in the betas list too, so it rides along on the
        # beta endpoint LangChain switches to once tools/structured output are
        # bound (where a default header would otherwise be overwritten).
        betas = list(llm_kwargs.get("betas") or [])
        if OAUTH_BETA_HEADER not in betas:
            betas.append(OAUTH_BETA_HEADER)
        llm_kwargs["betas"] = betas

        return SubscriptionChatAnthropic(subscription_token=token, **llm_kwargs)

    def validate_model(self) -> bool:
        """Subscription models are the same Claude models as the API provider."""
        return validate_model("anthropic", self.model)
