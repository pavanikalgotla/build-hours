"""Provider abstraction. One interface: ``generate(prompt, system=...) -> str``.

The factory picks an implementation from ``llm_provider``; the model id always
comes from ``LLM_MODEL``. Switching providers is a config edit, not a code edit.
"""

from __future__ import annotations

from typing import Protocol

from config.settings import Settings

DEFAULT_SYSTEM = "You are a helpful, factual assistant."


class LLMError(RuntimeError):
    """A provider call failed (timeout, transport, or API error)."""


class ConfigurationError(RuntimeError):
    """The selected provider is missing a key or model id."""


class LLMClient(Protocol):
    def generate(self, prompt: str, system: str = "") -> str:
        ...


class _BaseClient:
    def __init__(self, settings: Settings, api_key: str) -> None:
        self.settings = settings
        self.api_key = api_key

    def generate(self, prompt: str, system: str = "") -> str:  # pragma: no cover - overridden
        raise NotImplementedError

    @staticmethod
    def _messages(prompt: str, system: str) -> list[dict[str, str]]:
        return [
            {"role": "system", "content": system or DEFAULT_SYSTEM},
            {"role": "user", "content": prompt},
        ]


class GroqClient(_BaseClient):
    def __init__(self, settings: Settings, api_key: str) -> None:
        super().__init__(settings, api_key)
        self._client = None

    def _get(self):  # pragma: no cover - network client
        if self._client is None:
            from groq import Groq

            self._client = Groq(api_key=self.api_key, timeout=self.settings.llm_timeout_s)
        return self._client

    def generate(self, prompt: str, system: str = "") -> str:  # pragma: no cover
        try:
            response = self._get().chat.completions.create(
                model=self.settings.llm_model,
                messages=self._messages(prompt, system),
                temperature=self.settings.llm_temperature,
                max_tokens=self.settings.llm_max_tokens,
            )
        except Exception as exc:  # noqa: BLE001
            raise LLMError(f"groq: {exc}") from exc
        return (response.choices[0].message.content or "").strip()


class OpenAIClient(_BaseClient):
    def __init__(self, settings: Settings, api_key: str) -> None:
        super().__init__(settings, api_key)
        self._client = None

    def _get(self):  # pragma: no cover - network client
        if self._client is None:
            from openai import OpenAI

            self._client = OpenAI(
                api_key=self.api_key, timeout=self.settings.llm_timeout_s
            )
        return self._client

    def generate(self, prompt: str, system: str = "") -> str:  # pragma: no cover
        try:
            response = self._get().chat.completions.create(
                model=self.settings.llm_model,
                messages=self._messages(prompt, system),
                temperature=self.settings.llm_temperature,
                max_tokens=self.settings.llm_max_tokens,
            )
        except Exception as exc:  # noqa: BLE001
            raise LLMError(f"openai: {exc}") from exc
        return (response.choices[0].message.content or "").strip()


class MistralClient(_BaseClient):
    def __init__(self, settings: Settings, api_key: str) -> None:
        super().__init__(settings, api_key)
        self._client = None

    def _get(self):  # pragma: no cover - network client
        if self._client is None:
            from mistralai import Mistral

            self._client = Mistral(api_key=self.api_key)
        return self._client

    def generate(self, prompt: str, system: str = "") -> str:  # pragma: no cover
        try:
            response = self._get().chat.complete(
                model=self.settings.llm_model,
                messages=self._messages(prompt, system),
                temperature=self.settings.llm_temperature,
                max_tokens=self.settings.llm_max_tokens,
            )
        except Exception as exc:  # noqa: BLE001
            raise LLMError(f"mistral: {exc}") from exc
        return (response.choices[0].message.content or "").strip()


class AnthropicClient(_BaseClient):
    def __init__(self, settings: Settings, api_key: str) -> None:
        super().__init__(settings, api_key)
        self._client = None

    def _get(self):  # pragma: no cover - network client
        if self._client is None:
            from anthropic import Anthropic

            self._client = Anthropic(
                api_key=self.api_key, timeout=self.settings.llm_timeout_s
            )
        return self._client

    def generate(self, prompt: str, system: str = "") -> str:  # pragma: no cover
        try:
            response = self._get().messages.create(
                model=self.settings.llm_model,
                system=system or DEFAULT_SYSTEM,
                max_tokens=self.settings.llm_max_tokens,
                temperature=self.settings.llm_temperature,
                messages=[{"role": "user", "content": prompt}],
            )
        except Exception as exc:  # noqa: BLE001
            raise LLMError(f"anthropic: {exc}") from exc
        return "".join(
            block.text for block in response.content if getattr(block, "type", "") == "text"
        ).strip()


class GeminiClient(_BaseClient):
    def __init__(self, settings: Settings, api_key: str) -> None:
        super().__init__(settings, api_key)
        self._client = None

    def _get(self):  # pragma: no cover - network client
        if self._client is None:
            from google import genai

            self._client = genai.Client(api_key=self.api_key)
        return self._client

    def generate(self, prompt: str, system: str = "") -> str:  # pragma: no cover
        try:
            response = self._get().models.generate_content(
                model=self.settings.llm_model,
                contents=prompt,
                config={
                    "system_instruction": system or DEFAULT_SYSTEM,
                    "temperature": self.settings.llm_temperature,
                    "max_output_tokens": self.settings.llm_max_tokens,
                },
            )
        except Exception as exc:  # noqa: BLE001
            raise LLMError(f"gemini: {exc}") from exc
        return (response.text or "").strip()


_PROVIDERS = {
    "groq": GroqClient,
    "gemini": GeminiClient,
    "openai": OpenAIClient,
    "anthropic": AnthropicClient,
    "mistral": MistralClient,
}


def build_client(settings: Settings) -> LLMClient:
    """Build the client for ``settings.llm_provider``. Fails fast if unconfigured."""
    try:
        api_key = settings.require_llm_key()
    except RuntimeError as exc:
        raise ConfigurationError(str(exc)) from exc

    provider = _PROVIDERS.get(settings.llm_provider)
    if provider is None:  # pragma: no cover - guarded by the Settings Literal
        raise ConfigurationError(f"unknown llm_provider: {settings.llm_provider}")
    return provider(settings, api_key)


__all__ = [
    "ConfigurationError",
    "LLMClient",
    "LLMError",
    "build_client",
]
