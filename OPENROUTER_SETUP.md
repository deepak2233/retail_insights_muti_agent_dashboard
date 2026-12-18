# OpenRouter configuration

The application uses an OpenAI-compatible client for OpenRouter. Store the following settings on the server. Replace both placeholders with a key and an approved model identifier available to your account.

```dotenv
LLM_PROVIDER=openai
OPENAI_BASE_URL=https://openrouter.ai/api/v1
OPENAI_API_KEY=replace-with-an-openrouter-key
OPENAI_MODEL=publisher/model-id
```

Use an OpenRouter key for this endpoint. Keep it outside version control. Restart Streamlit after changing provider settings.

1. Confirm that the routing, retention and data handling of the selected model meet your organization's policy.
2. Use a synthetic snapshot and ask for total revenue.
3. Check the generated SQL and compare the value with `python test_data_only.py`.

The client sends the request to the configured endpoint. OpenRouter may separately route requests to upstream providers. Confirm the [provider routing settings](https://openrouter.ai/docs/features/provider-routing) for the account. If planning fails, the app stops the question. If explanation fails after successful SQL execution, it displays the database result.

Return to [setup and operations](docs/SETUP_GUIDE.md).
