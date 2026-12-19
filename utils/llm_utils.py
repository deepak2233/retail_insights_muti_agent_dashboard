"""Server-configured model clients with explicit timeouts and no provider hopping."""

from config import get_secret, settings


class ProviderConfigurationError(ValueError):
    """Only fixed, non-sensitive diagnostic codes may be shown to visitors."""


def configured_provider():
    explicit = get_secret("LLM_PROVIDER")
    if explicit:
        return str(explicit).strip().lower()
    if get_secret("OPENROUTER_API_KEY"):
        return "openrouter"
    return settings.llm_provider


def get_llm(temperature=None, model=None):
    provider = configured_provider()
    if provider not in {"google", "openrouter", "openai", "groq"}:
        raise ProviderConfigurationError("Unsupported model provider.")
    key = get_secret(f"{provider.upper()}_API_KEY")
    key = key.strip() if isinstance(key, str) else ""
    if not key or key.lower().startswith(("your_", "replace-with-")):
        raise ProviderConfigurationError("The selected model provider requires a server-side key.")
    options = {
        "temperature": settings.temperature if temperature is None else temperature,
        "max_tokens": settings.max_tokens,
        "timeout": settings.model_timeout_seconds,
        "max_retries": 0,
    }
    if provider == "google":
        from langchain_google_genai import ChatGoogleGenerativeAI

        return ChatGoogleGenerativeAI(
            model=model or get_secret("GEMINI_MODEL", settings.gemini_model),
            google_api_key=key,
            **options,
        )
    if provider == "openrouter":
        from langchain_openai import ChatOpenAI

        name = model or get_secret("OPENROUTER_MODEL")
        name = name.strip() if isinstance(name, str) else ""
        if not name or name in {"publisher/model-id", "YOUR_SELECTED_MODEL_ID"}:
            raise ProviderConfigurationError("Set OPENROUTER_MODEL to the approved model identifier.")
        return ChatOpenAI(
            model=name,
            api_key=key,
            base_url="https://openrouter.ai/api/v1",
            **options,
        )
    if provider in {"openai", "groq"}:
        from langchain_openai import ChatOpenAI

        base_url = (
            "https://api.groq.com/openai/v1"
            if provider == "groq"
            else get_secret("OPENAI_BASE_URL", settings.openai_base_url)
        )
        name = model or get_secret(f"{provider.upper()}_MODEL", getattr(settings, f"{provider}_model"))
        return ChatOpenAI(model=name, api_key=key, base_url=base_url, **options)
    raise ValueError("Unsupported model provider.")


def create_prompt_template(role: str, instructions: str) -> str:
    return f"You are a {role} for a Retail Insights Assistant.\n{instructions}"
