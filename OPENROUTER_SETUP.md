# OpenRouter on Streamlit

The dashboard works without a model. To enable the assistant, use the server's
Streamlit Secrets. From your [Community Cloud workspace](https://share.streamlit.io/),
open the app settings and choose Secrets. Preserve any unrelated existing settings.
Set the following top-level TOML entries using your own approved model identifier
and key directly in the settings editor.

```toml
LLM_PROVIDER = "openrouter"
OPENROUTER_API_KEY = "replace-with-your-key"
OPENROUTER_MODEL = "publisher/model-id"
```

Save the settings and reopen the app. For local development, these same entries can
go in an untracked `.streamlit/secrets.toml` file. Do not paste the key into chat,
commit it, or store it in browser/session state.

The dedicated provider uses a fixed HTTPS endpoint at
`https://openrouter.ai/api/v1`. Existing explicit OpenAI-compatible provider
configuration remains supported. There is no automatic retry to a different provider.
If no provider is explicitly selected, an existing OpenRouter key selects OpenRouter.

Select an approved model that supports chat completions and adequate output length.
The assistant displays its configuration state separately from actual query success.
Check the generated SQL and compare a small known result with the dashboard.
Before allowing public traffic to use a paid key, protect the app with OIDC or
Community Cloud private access and set key-level spend limits and quotas.

[Streamlit secrets guide](https://docs.streamlit.io/deploy/streamlit-community-cloud/deploy-your-app/secrets-management)
 · [Setup and operations](docs/SETUP_GUIDE.md)
