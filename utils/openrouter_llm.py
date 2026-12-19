"""Compatibility import. OpenRouter uses the standard OpenAI chat protocol."""

from langchain_openai import ChatOpenAI


class OpenRouterLLM(ChatOpenAI):
    """Only use the configured model. Never forward prompts to fallback providers."""

    def __init__(self, **kwargs):
        kwargs.setdefault("base_url", "https://openrouter.ai/api/v1")
        kwargs.setdefault("max_retries", 0)
        kwargs.setdefault("timeout", 20)
        super().__init__(**kwargs)
